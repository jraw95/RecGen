"""Unit tests for Astra-6 overlap/early-token upgrades, Astra-7 projection packing, and remaining Astra-8 fixes."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch

from recgen.config import LoRAConfig, RecGenConfig, TransformerBlockConfig
from recgen.convert import ConversionSpec, convert_from_toy_transformer
from recgen.distill import CachedTeacherBatch, DistillConfig, MemoryWatchdog, RecGenDistillationTrainer
from recgen.layers import LoRALinear, RotaryEmbedding
from recgen.model import RecGenModel, VanillaCausalLM


def _make_toy_teacher(num_layers: int = 8, vocab: int = 32, hidden: int = 32) -> VanillaCausalLM:
    torch.manual_seed(7)
    blk = TransformerBlockConfig(
        hidden_size=hidden,
        intermediate_size=hidden * 2,
        num_layers=num_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=hidden // 4,
        qk_norm=True,
    )
    return VanillaCausalLM(vocab_size=vocab, block_cfg=blk, tie_word_embeddings=True).eval()


class TestAstra6AndRemainingFixes(unittest.TestCase):
    def _assert_overlap_parity_and_causality(self, early_k: int) -> None:
        teacher = _make_toy_teacher(num_layers=8)
        spec = ConversionSpec(
            chunk_sizes=(4,),
            converter_prefix_lengths=(2,),
            encoder_layers=(4,),
            decoder_layers=(4,),
            grounded_l1_recgen=True,
            token_adapter_type="swiglu_residual",
            decoder_overlap_tokens=1,
            early_token_layers=early_k,
            freeze_coarse_backbone=False,
            lora=LoRAConfig(enabled=False, rank=0),
        )
        model, report = convert_from_toy_transformer(teacher, spec)
        model.eval()
        if early_k > 0:
            self.assertEqual(report.layer_mapping["early_dec_1"], list(range(early_k)))
            self.assertEqual(len(report.layer_mapping["dec_1"]), 4 - early_k)
            self.assertIsNotNone(model.early_token_decoder)
        else:
            self.assertIsNone(model.early_token_decoder)

        # 1. Exact parallel vs score_stepwise(hiergen) vs score_stepwise(recgen)
        x = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]], dtype=torch.long)
        with torch.no_grad():
            par_logits = model(x, return_states=False).logits
            hier_logits, _ = model.score_stepwise(x, prefix_len=0, mode="hiergen")
            rec_logits, _ = model.score_stepwise(x, prefix_len=0, mode="recgen")
            rec_mid, _ = model.score_stepwise(x, prefix_len=4, mode="recgen")
        self.assertLess((par_logits - hier_logits).abs().max().item(), 1e-4)
        self.assertLess((par_logits - rec_logits).abs().max().item(), 1e-4)
        self.assertLess((par_logits[:, 4:] - rec_mid).abs().max().item(), 1e-4)

        # 2. Strict causality: perturbing token k changes zero logits at <= k, and shifts k+1 across block boundary (3->4).
        x_pert = x.clone()
        x_pert[0, 3] = (x_pert[0, 3] + 5) % 32
        with torch.no_grad():
            p0 = model(x, return_states=False).logits
            p1 = model(x_pert, return_states=False).logits
        self.assertEqual((p1[:, :4] - p0[:, :4]).abs().max().item(), 0.0)
        self.assertGreater((p1[:, 4] - p0[:, 4]).abs().max().item(), 1e-4)

        # 3. Non-divisible prompt lengths (len % 4 in {0, 1, 2, 3}): chunked continuation == uninterrupted generate
        for plen in (4, 5, 6, 7):
            prompt = x[:, :plen]
            full_seq, _ = model.generate(prompt, max_new_tokens=9, mode="recgen", temperature=0.0)
            st = model.prefill(prompt, mode="recgen")
            parts = [prompt]
            for step_budget in (1, 2, 1, 5):
                chunk, st = model.continue_generate(st, max_new_tokens=step_budget, temperature=0.0)
                parts.append(chunk)
            split_seq = torch.cat(parts, dim=1)
            self.assertTrue(torch.equal(full_seq, split_seq), f"Mismatch for early_k={early_k}, plen={plen}")

    def test_overlap_w1_contiguous_parity_and_causality(self) -> None:
        self._assert_overlap_parity_and_causality(early_k=0)

    def test_overlap_w1_early_token_layers_parity_and_causality(self) -> None:
        self._assert_overlap_parity_and_causality(early_k=2)

    def test_pack_inference_projections_exact_match(self) -> None:
        teacher = _make_toy_teacher(num_layers=6)
        spec = ConversionSpec(
            chunk_sizes=(4,),
            converter_prefix_lengths=(2,),
            encoder_layers=(3,),
            decoder_layers=(3,),
            grounded_l1_recgen=True,
            decoder_overlap_tokens=1,
            early_token_layers=1,
            freeze_coarse_backbone=False,
            lora=LoRAConfig(enabled=False, rank=0),
        )
        model, _ = convert_from_toy_transformer(teacher, spec)
        model.eval()
        x = torch.tensor([[2, 5, 7, 1, 9, 3, 4, 8, 6, 11, 12, 13]], dtype=torch.long)
        with torch.no_grad():
            ref_logits = model(x, return_states=False).logits.clone()
            ref_gen, _ = model.generate(x[:, :6], max_new_tokens=8, mode="recgen", temperature=0.0)
        packed_count = model.pack_inference_projections()
        self.assertGreater(packed_count, 0)
        with torch.no_grad():
            new_logits = model(x, return_states=False).logits
            new_gen, _ = model.generate(x[:, :6], max_new_tokens=8, mode="recgen", temperature=0.0)
        self.assertLess((ref_logits - new_logits).abs().max().item(), 1e-5)
        self.assertTrue(torch.equal(ref_gen, new_gen))

    def test_lora_fp16_no_overflow_before_scaling(self) -> None:
        # Astra-8 P2 #6: A=B=300, rank=1, alpha=0.01, zero base, input=1 -> exact 900.0 (no FP16 inf).
        base = torch.nn.Linear(1, 1, bias=False).half()
        with torch.no_grad():
            base.weight.zero_()
        lora = LoRALinear(base, rank=1, alpha=0.01)
        with torch.no_grad():
            lora.lora_a.fill_(300.0)
            lora.lora_b.fill_(300.0)
        out = lora(torch.ones((1, 1), dtype=torch.float16))
        self.assertTrue(torch.isfinite(out).all())
        self.assertAlmostEqual(float(out.item()), 900.0, delta=1.0)

    def test_rope_keeps_fp32_after_bfloat16_cast_and_growth(self) -> None:
        # Astra-8 P2 #7: casting module to bfloat16 must not corrupt RoPE FP32 master tables.
        rope = RotaryEmbedding(rotary_dim=8, max_position_embeddings=64)
        rope.bfloat16()
        c_before, _ = rope.get_cos_sin(seq_len=32, offset=0, dtype=torch.float32, device=torch.device("cpu"))
        c_after, _ = rope.get_cos_sin(seq_len=128, offset=0, dtype=torch.float32, device=torch.device("cpu"))
        self.assertEqual(rope._cos_cached.dtype, torch.float32)
        self.assertLess((c_before - c_after[:, :, :32, :]).abs().max().item(), 1e-6)

    def test_distill_resume_rejects_mismatched_objective_and_config(self) -> None:
        # Astra-8 P1 #6
        teacher = _make_toy_teacher(num_layers=4, vocab=16, hidden=16)
        spec_a = ConversionSpec(
            chunk_sizes=(4,), converter_prefix_lengths=(2,), encoder_layers=(2,), decoder_layers=(2,),
            grounded_l1_recgen=True, freeze_coarse_backbone=False, lora=LoRAConfig(enabled=False, rank=0),
        )
        student_a, _ = convert_from_toy_transformer(teacher, spec_a)
        wd = MemoryWatchdog(min_start_ram_gib=0.1, min_runtime_ram_gib=0.1)
        cfg_a = DistillConfig(max_steps=1, kl_temperature=1.0, precision="fp32", use_tiled_loss=True)
        trainer_a = RecGenDistillationTrainer(student_a, teacher, cfg_a, device=torch.device("cpu"), watchdog=wd)
        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "ckpt.pt"
            trainer_a.save_checkpoint(ckpt)

            # Different temperature -> must fail
            student_b, _ = convert_from_toy_transformer(teacher, spec_a)
            cfg_b = DistillConfig(max_steps=2, kl_temperature=2.0, precision="fp32", use_tiled_loss=True)
            trainer_b = RecGenDistillationTrainer(student_b, teacher, cfg_b, device=torch.device("cpu"), watchdog=wd)
            with self.assertRaises(ValueError):
                trainer_b.load_checkpoint(ckpt)

            # Different grounded_l1_recgen -> must fail
            spec_c = ConversionSpec(
                chunk_sizes=(4,), converter_prefix_lengths=(2,), encoder_layers=(2,), decoder_layers=(2,),
                grounded_l1_recgen=False, freeze_coarse_backbone=False, lora=LoRAConfig(enabled=False, rank=0),
            )
            student_c, _ = convert_from_toy_transformer(teacher, spec_c)
            trainer_c = RecGenDistillationTrainer(student_c, teacher, cfg_a, device=torch.device("cpu"), watchdog=wd)
            with self.assertRaises(ValueError):
                trainer_c.load_checkpoint(ckpt)

    def test_distill_weighted_grad_accum_unequal_valid_tokens(self) -> None:
        # Astra-8 P1 #10: valid counts 1 and 3 across 2 microbatches must match 1 combined batch of 4 valid tokens.
        teacher = _make_toy_teacher(num_layers=2, vocab=8, hidden=16)
        spec = ConversionSpec(
            chunk_sizes=(4,), converter_prefix_lengths=(2,), encoder_layers=(1,), decoder_layers=(1,),
            grounded_l1_recgen=True, freeze_coarse_backbone=False, lora=LoRAConfig(enabled=False, rank=0),
            recursive_loss_weight=0.0,
        )
        s1, _ = convert_from_toy_transformer(teacher, spec)
        s2, _ = convert_from_toy_transformer(teacher, spec)
        s2.load_state_dict(s1.state_dict())

        # Create two 1x4 cached-style batches with 1 valid target vs 3 valid targets (shifted labels[:, 1:])
        ids_a = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
        lbl_a = torch.tensor([[1, 2, -100, -100]], dtype=torch.long)  # 1 valid
        ids_b = torch.tensor([[5, 6, 7, 0]], dtype=torch.long)
        lbl_b = torch.tensor([[5, 6, 7, 0]], dtype=torch.long)  # 3 valid
        ids_all = torch.cat([ids_a, ids_b], dim=0)
        lbl_all = torch.cat([lbl_a, lbl_b], dim=0)

        def make_cb(ids, lbl):
            b, t = ids.shape
            return CachedTeacherBatch(
                input_ids=ids,
                topk_ids=torch.zeros((b, t - 1, 1), dtype=torch.long),
                topk_logprobs=torch.zeros((b, t - 1, 1), dtype=torch.float32),
                log_tail=torch.full((b, t - 1), float("-inf"), dtype=torch.float32),
                labels=lbl,
            )

        cfg1 = DistillConfig(
            max_steps=1, grad_accum_steps=1, ce_weight=1.0, kl_weight=0.0, hidden_weight=0.0,
            boundary_weight=0.0, recursive_weight=0.0, precision="fp32", use_tiled_loss=True,
            lr=1e-3, max_grad_norm=0.0,
        )
        cfg2 = DistillConfig(
            max_steps=1, grad_accum_steps=2, ce_weight=1.0, kl_weight=0.0, hidden_weight=0.0,
            boundary_weight=0.0, recursive_weight=0.0, precision="fp32", use_tiled_loss=True,
            lr=1e-3, max_grad_norm=0.0,
        )
        wd = MemoryWatchdog(min_start_ram_gib=0.1, min_runtime_ram_gib=0.1)
        t1 = RecGenDistillationTrainer(s1, None, cfg1, device=torch.device("cpu"), watchdog=wd)
        t2 = RecGenDistillationTrainer(s2, None, cfg2, device=torch.device("cpu"), watchdog=wd)
        h1 = t1.train([make_cb(ids_all, lbl_all)])
        h2 = t2.train([make_cb(ids_a, lbl_a), make_cb(ids_b, lbl_b)])
        self.assertAlmostEqual(float(h1[0]["ce_loss"]), float(h2[0]["ce_loss"]), places=5)
        for (n1, p1), (_, p2) in zip(s1.named_parameters(), s2.named_parameters()):
            if p1.requires_grad:
                self.assertLess((p1 - p2).abs().max().item(), 1e-5, f"Param diverged under grad_accum: {n1}")


if __name__ == "__main__":
    unittest.main()
