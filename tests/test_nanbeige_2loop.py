"""CPU-only unit tests for 2-loop Looped Transformer (Nanbeige 4.3-3B) support in RecGen."""

from __future__ import annotations

import argparse
from types import SimpleNamespace
import sys
import unittest
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts" / "colab") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts" / "colab"))

from recgen.config import LoRAConfig, RecGenConfig, TransformerBlockConfig
from recgen.convert import ConversionSpec, convert_from_hf_causal_lm, inspect_hf_model
from recgen.layers import CausalTransformerStack, LoRALinear, RMSNorm, RotaryEmbedding, TransformerBlock
import train_qwen3_colab as colab_train


class SyntheticNanbeigeBackbone(nn.Module):
    """Minimal HF-compatible 2-loop Looped Transformer backbone matching Nanbeige4.3-3B semantics."""

    def __init__(self, cfg: SimpleNamespace) -> None:
        super().__init__()
        self.cfg = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        blk_cfg = TransformerBlockConfig(
            hidden_size=cfg.hidden_size,
            intermediate_size=cfg.intermediate_size,
            num_layers=cfg.num_hidden_layers,
            num_attention_heads=cfg.num_attention_heads,
            num_key_value_heads=cfg.num_key_value_heads,
            head_dim=cfg.head_dim,
            rms_norm_eps=cfg.rms_norm_eps,
            rope_theta=cfg.rope_theta,
            partial_rotary_factor=cfg.partial_rotary_factor,
            max_position_embeddings=cfg.max_position_embeddings,
            attention_bias=False,
            o_proj_bias=False,
            qk_norm=False,
            mlp_bias=False,
        )
        self.layers = nn.ModuleList([TransformerBlock(blk_cfg) for _ in range(cfg.num_hidden_layers)])
        self.norm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.rope = RotaryEmbedding(
            rotary_dim=blk_cfg.rotary_dim,
            max_position_embeddings=cfg.max_position_embeddings,
            base=cfg.rope_theta,
        )

    def forward(self, input_ids: torch.Tensor, use_cache: bool = False) -> SimpleNamespace:
        h = self.embed_tokens(input_ids)
        for loop_idx in range(self.cfg.num_loops):
            for layer in self.layers:
                h = layer(h, self.rope, None, False)
            if not self.cfg.skip_loop_final_norm or loop_idx == self.cfg.num_loops - 1:
                h = self.norm(h)
        return SimpleNamespace(last_hidden_state=h)


class SyntheticNanbeigeForCausalLM(nn.Module):
    """Minimal HF-compatible NanbeigeForCausalLM with num_loops=2 and untied lm_head."""

    def __init__(self, *, skip_loop_final_norm: bool = False) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            model_type="nanbeige",
            architectures=["NanbeigeForCausalLM"],
            hidden_size=64,
            intermediate_size=192,
            num_hidden_layers=4,
            num_loops=2,
            skip_loop_final_norm=skip_loop_final_norm,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=32,  # 4 * 32 = 128 = 2 * hidden_size (mirrors Nanbeige 48*128 = 2*3072)
            rms_norm_eps=1e-5,
            vocab_size=256,
            tie_word_embeddings=False,
            rope_theta=120_000_000.0,
            rope_scaling=None,
            partial_rotary_factor=1.0,
            max_position_embeddings=512,
            hidden_act="silu",
            attention_bias=False,
            mlp_bias=False,
            attention_dropout=0.0,
            _name_or_path="synthetic/Nanbeige4.3-toy",
        )
        self.model = SyntheticNanbeigeBackbone(self.config)
        self.lm_head = nn.Linear(self.config.hidden_size, self.config.vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor, use_cache: bool = False) -> SimpleNamespace:
        out = self.model(input_ids=input_ids, use_cache=use_cache)
        return SimpleNamespace(logits=self.lm_head(out.last_hidden_state), last_hidden_state=out.last_hidden_state)


class TestNanbeige2Loop(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(2026)

    def test_weight_tied_stack_matches_2loop_reference_forward(self) -> None:
        teacher = SyntheticNanbeigeForCausalLM(skip_loop_final_norm=False).eval()
        cfg = teacher.config
        stack_cfg = TransformerBlockConfig(
            hidden_size=cfg.hidden_size,
            intermediate_size=cfg.intermediate_size,
            num_layers=8,
            physical_layers=4,
            loop_norm_every=4,
            num_attention_heads=cfg.num_attention_heads,
            num_key_value_heads=cfg.num_key_value_heads,
            head_dim=cfg.head_dim,
            rms_norm_eps=cfg.rms_norm_eps,
            rope_theta=cfg.rope_theta,
            max_position_embeddings=cfg.max_position_embeddings,
            qk_norm=False,
        )
        stack = CausalTransformerStack(stack_cfg, with_final_norm=True).eval()
        with torch.no_grad():
            for dst, src in zip(stack.layers, teacher.model.layers):
                dst.load_state_dict(src.state_dict())
            assert stack.loop_norm is not None
            stack.loop_norm.weight.copy_(teacher.model.norm.weight)
            stack.norm.weight.copy_(teacher.model.norm.weight)

        x = torch.randint(0, cfg.vocab_size, (2, 16))
        with torch.no_grad():
            ref = teacher.model(x).last_hidden_state
            emb = teacher.model.embed_tokens(x)
            got, _ = stack(emb)
            # Incremental streaming parity with 8 independent KV cache slots
            cache = stack.create_cache()
            self.assertEqual(len(cache.layers), 8)
            h_prefill, cache = stack(emb[:, :10], past_kv=cache, use_cache=True)
            h_tail, cache = stack(emb[:, 10:], past_kv=cache, use_cache=True)
            got_stream = torch.cat([h_prefill, h_tail], dim=1)

        self.assertLess((ref - got).abs().max().item(), 1e-5)
        self.assertLess((got - got_stream).abs().max().item(), 1e-5)

    def test_convert_2loop_zero_gap_split_hybrid_swa_and_streaming_parity(self) -> None:
        teacher = SyntheticNanbeigeForCausalLM(skip_loop_final_norm=False).eval()
        spec = ConversionSpec(
            chunk_sizes=(4,),
            converter_prefix_lengths=(4,),
            encoder_layers=(6,),
            decoder_layers=(3,),  # early_1 + deep_2 = 3; 6 + 2 = 8 exact logical layers (zero gap)
            early_token_layers=1,
            decoder_overlap_tokens=1,
            token_adapter_type="swiglu_residual",
            token_adapter_hidden_dim=32,
            encoder_tap_layers=(1, 2, 3, 5),
            encoder_sliding_window=4,
            encoder_global_layers=(1, 3, 5),
            mtp_draft_steps=3,
            grounded_l1_recgen=True,
        )
        model, report = convert_from_hf_causal_lm(teacher, spec)
        model.eval()

        enc = model.encoders[0]
        self.assertEqual(enc.cfg.num_layers, 6)
        self.assertEqual(enc.cfg.physical_layers, 4)
        self.assertEqual(enc.cfg.loop_norm_every, 4)
        self.assertEqual(len(enc.layers), 4)
        self.assertIsNotNone(enc.loop_norm)
        self.assertEqual(report.source_num_layers, 8)
        self.assertEqual(report.layer_mapping["enc_1"], [0, 1, 2, 3, 4, 5])
        self.assertEqual(report.layer_mapping["early_dec_1"], [0])
        self.assertEqual(report.layer_mapping["dec_1"], [6, 7])

        # Verify deep decoder got physical layers [2, 3] (logical 6, 7) and loop_norm copied teacher.model.norm
        self.assertTrue(torch.equal(model.decoders[0].layers[0].self_attn.q_proj.weight, teacher.model.layers[2].self_attn.q_proj.weight))
        self.assertTrue(torch.equal(model.decoders[0].layers[1].self_attn.q_proj.weight, teacher.model.layers[3].self_attn.q_proj.weight))
        self.assertTrue(torch.equal(enc.loop_norm.weight, teacher.model.norm.weight))

        # Verify JSON config round-trip preserves physical_layers and loop_norm_every
        cfg_rt = RecGenConfig.from_dict(model.config.to_dict())
        self.assertEqual(cfg_rt.encoders[0].physical_layers, 4)
        self.assertEqual(cfg_rt.encoders[0].loop_norm_every, 4)
        self.assertEqual(cfg_rt.encoders[0].global_layer_indices, (1, 3, 5))

        # Verify HierGen == RecGen parity across hybrid SWA windows (T=40 -> 10 latent blocks > W=4)
        x = torch.randint(0, teacher.config.vocab_size, (1, 40))
        with torch.no_grad():
            hier_logits = model(x, return_states=False).logits[:, 8:]
            rec_logits, state = model.score_stepwise(x, prefix_len=8, mode="recgen")
        self.assertLess((hier_logits - rec_logits).abs().max().item(), 1e-4)

        # Verify logical KV cache slots: 3 global (cached=10) + 3 windowed (cached=4)
        top_cache = state.kv_cache.encoder_caches[0]
        self.assertEqual(len(top_cache.layers), 6)
        self.assertEqual([lc.cached_len for lc in top_cache.layers], [4, 10, 4, 10, 4, 10])

        # Verify lossless MTP-3 greedy parity (boundary_mtp3 matches standard RecGen bit-for-bit)
        prompt = x[:, :16]
        with torch.no_grad():
            st_std = model.prefill(prompt, mode="recgen")
            st_mtp = model.prefill(prompt, mode="recgen")
            for _ in range(3):
                t_std, _, _ = model.decode_meta_block_recgen(st_std, temperature=0.0)
                t_mtp, _, _ = model.decode_meta_block_recgen_mtp(st_mtp, temperature=0.0, strategy="boundary_mtp3")
                self.assertTrue(torch.equal(t_std, t_mtp))
        self.assertGreater(st_mtp.mtp_drafted_tokens, 0)

    def test_teacher_targets_captures_loop1_not_loop0(self) -> None:
        teacher = SyntheticNanbeigeForCausalLM(skip_loop_final_norm=False).eval()
        x = torch.randint(0, teacher.config.vocab_size, (2, 16))
        with torch.no_grad():
            h_full, bnd_loop0 = colab_train.teacher_targets(teacher, x, layer=1)
            h_full_2, bnd_loop1 = colab_train.teacher_targets(teacher, x, layer=5)
        self.assertTrue(torch.equal(h_full, h_full_2))
        self.assertGreater((bnd_loop1 - bnd_loop0).abs().max().item(), 1e-3)

        # Manual check of Loop 1 layer 1 output
        with torch.no_grad():
            h = teacher.model.embed_tokens(x)
            for lyr in teacher.model.layers:
                h = lyr(h, teacher.model.rope, None, False)
            h = teacher.model.norm(h)
            h = teacher.model.layers[0](h, teacher.model.rope, None, False)
            h = teacher.model.layers[1](h, teacher.model.rope, None, False)
            expected = h[:, 3::4]
        self.assertLess((bnd_loop1 - expected).abs().max().item(), 1e-6)

    def test_alias_frozen_weights_zero_copy_and_backward_safety(self) -> None:
        teacher = SyntheticNanbeigeForCausalLM(skip_loop_final_norm=False).eval().requires_grad_(False)
        args = argparse.Namespace(
            num_coarse_layers=6,
            num_local_dec_layers=3,
            early_token_layers=1,
            decoder_overlap_tokens=1,
            converter_prefix_len=4,
            token_adapter_type="swiglu_residual",
            token_adapter_hidden_dim=32,
            chunker_init="boundary_biased",
            adapt_mode="lora",
            lora_rank=8,
            lora_alpha=16.0,
            encoder_tap_layers="1,2,3,5",
            encoder_sliding_window=4,
            encoder_global_layers="1,3,5",
            mtp_draft_steps=0,
            init_from_ckpt=None,
            alias_frozen_weights=True,
            grad_ckpt=True,
            optimizer="adamw",
            weight_decay=0.01,
            lr_bridges=1e-3,
            lr_decoder=5e-4,
            lr_encoder=1e-4,
            lr_lora=5e-4,
        )
        student, boundary_layer = colab_train.convert_student(teacher, args)
        self.assertEqual(boundary_layer, 5)
        self.assertEqual(student.enc_embed.weight.data_ptr(), teacher.model.embed_tokens.weight.data_ptr())
        self.assertEqual(student.dec_embed.weight.data_ptr(), teacher.model.embed_tokens.weight.data_ptr())
        self.assertEqual(student.lm_head.weight.data_ptr(), teacher.lm_head.weight.data_ptr())
        q_mod = student.encoders[0].layers[0].self_attn.q_proj
        self.assertIsInstance(q_mod, LoRALinear)
        self.assertEqual(q_mod.base.weight.data_ptr(), teacher.model.layers[0].self_attn.q_proj.weight.data_ptr())

        # Snapshot teacher weights before training step
        snap_emb = teacher.model.embed_tokens.weight.detach().clone()
        snap_q = teacher.model.layers[0].self_attn.q_proj.weight.detach().clone()

        opt, _ = colab_train.build_optimizer(student, args)
        x = torch.randint(0, teacher.config.vocab_size, (2, 16))
        student.train()
        opt.zero_grad(set_to_none=True)
        out = student(x, return_states=False)
        loss = torch.nn.functional.cross_entropy(
            out.logits[:, 4:].reshape(-1, teacher.config.vocab_size),
            x[:, 4:].reshape(-1),
        )
        loss.backward()
        opt.step()

        # Teacher weights must remain bit-for-bit untouched while LoRA B moved off zero
        self.assertTrue(torch.equal(teacher.model.embed_tokens.weight, snap_emb))
        self.assertTrue(torch.equal(teacher.model.layers[0].self_attn.q_proj.weight, snap_q))
        self.assertGreater(q_mod.lora_b.abs().max().item(), 0.0)

    def test_inspect_hf_model_nanbeige_43_3b_config(self) -> None:
        cfg_dict = {
            "architectures": ["NanbeigeForCausalLM"],
            "model_type": "nanbeige",
            "hidden_size": 3072,
            "intermediate_size": 10752,
            "num_hidden_layers": 22,
            "num_loops": 2,
            "skip_loop_final_norm": False,
            "num_attention_heads": 48,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "vocab_size": 166144,
        }
        info = inspect_hf_model(cfg_dict)
        self.assertEqual(info["num_hidden_layers"], 22)
        self.assertEqual(info["num_loops"], 2)
        self.assertEqual(info["logical_num_layers"], 44)
        self.assertEqual(info["stock_kv_bytes_per_token_bf16"], 44 * 2 * 8 * 128 * 2)

    def test_bf16_lora_fast_path_and_selective_grad_ckpt_mode(self) -> None:
        base = nn.Linear(32, 48, bias=False).to(torch.bfloat16)
        lora = LoRALinear(base, rank=8, alpha=16.0, freeze_base=True)
        lora.lora_a.data = lora.lora_a.data.float()
        lora.lora_b.data = torch.randn_like(lora.lora_b, dtype=torch.float32) * 0.05
        x = torch.randn(2, 6, 32, dtype=torch.bfloat16)
        y_bf16 = lora(x)
        self.assertEqual(y_bf16.dtype, torch.bfloat16)
        ref = base(x).float() + (x.float() @ lora.lora_a.float().T @ lora.lora_b.float().T) * lora.scaling
        self.assertLess((y_bf16.float() - ref).abs().max().item(), 2e-2)

        teacher = SyntheticNanbeigeForCausalLM(skip_loop_final_norm=False).eval()
        spec = ConversionSpec(
            chunk_sizes=(4,),
            converter_prefix_lengths=(4,),
            encoder_layers=(6,),
            decoder_layers=(3,),
            early_token_layers=1,
            grounded_l1_recgen=True,
        )
        m, _ = convert_from_hf_causal_lm(teacher, spec)
        m.set_gradient_checkpointing(mode="encoder_only")
        self.assertTrue(m.encoders[0].gradient_checkpointing)
        self.assertFalse(m.decoders[0].gradient_checkpointing)
        assert m.early_token_decoder is not None
        self.assertFalse(m.early_token_decoder.gradient_checkpointing)
        m.set_gradient_checkpointing(mode="off")
        self.assertFalse(m.encoders[0].gradient_checkpointing)


if __name__ == "__main__":
    unittest.main()
