"""End-to-end synthetic model conversion, 50-step CPU distillation, watchdog, and MoE hook tests."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn as nn

from photon.config import LoRAConfig, TransformerBlockConfig
from photon.convert import (
    ConversionSpec,
    MoEFreezePolicy,
    convert_from_toy_transformer,
    inspect_hf_model,
)
from photon.distill import (
    DistillConfig,
    MemoryGuardError,
    MemoryWatchdog,
    PhotonDistillationTrainer,
)
from photon.layers import LoRALinear
from photon.model import VanillaCausalLM


class TestConvertAndDistill(unittest.TestCase):
    def test_weight_transplant_and_lora_freezing(self) -> None:
        torch.manual_seed(60)
        stock_cfg = TransformerBlockConfig(
            hidden_size=48,
            intermediate_size=96,
            num_layers=8,
            num_attention_heads=4,
            num_key_value_heads=2,
            qk_norm=True,
            max_position_embeddings=1024,
        )
        teacher = VanillaCausalLM(vocab_size=64, block_cfg=stock_cfg)
        spec = ConversionSpec(
            chunk_sizes=(2, 2),
            encoder_layers=(1, 4),
            decoder_layers=(2, 1),
            lora=LoRAConfig(enabled=True, rank=4, alpha=8.0),
            freeze_coarse_backbone=True,
            freeze_embeddings=True,
            freeze_lm_head=True,
        )
        student, report = convert_from_toy_transformer(teacher, spec)

        # Verify exact weight transplant of top teacher layers into token decoder G^(1)
        # and middle layers into coarse encoder F^(2).
        self.assertTrue(torch.equal(student.dec_embed.weight, teacher.embed_tokens.weight))
        self.assertTrue(torch.equal(student.lm_head.weight, teacher.lm_head.weight))
        self.assertEqual(report.layer_mapping["dec_1"], [6, 7])
        self.assertTrue(
            torch.equal(
                student.decoders[0].layers[0].mlp.gate_proj.weight,  # type: ignore[union-attr]
                teacher.model.layers[6].mlp.gate_proj.weight,
            )
        )
        # Verify LoRA injection on F^(2): 4 layers * 4 projections = 16 wrapped modules.
        self.assertEqual(report.lora_wrapped_modules, 16)
        q_proj = student.encoders[-1].layers[0].self_attn.q_proj  # type: ignore[union-attr]
        self.assertIsInstance(q_proj, LoRALinear)
        self.assertFalse(q_proj.base.weight.requires_grad)
        self.assertTrue(q_proj.lora_a.requires_grad)
        self.assertTrue(q_proj.lora_b.requires_grad)
        self.assertGreater(report.frozen_params, 0)
        self.assertGreater(report.trainable_params, 0)

    def test_end_to_end_50_step_cpu_distillation_decreases_loss(self) -> None:
        """Convert toy Transformer -> PHOTON and run 50-step 3-stage distillation on CPU."""
        torch.manual_seed(61)
        vocab_size = 32
        stock_cfg = TransformerBlockConfig(
            hidden_size=48,
            intermediate_size=96,
            num_layers=6,
            num_attention_heads=4,
            num_key_value_heads=2,
            qk_norm=True,
            max_position_embeddings=512,
        )
        teacher = VanillaCausalLM(vocab_size=vocab_size, block_cfg=stock_cfg)
        spec = ConversionSpec(
            chunk_sizes=(2, 2),
            encoder_layers=(1, 3),
            decoder_layers=(1, 1),
            lora=LoRAConfig(enabled=True, rank=8, alpha=16.0),
            freeze_coarse_backbone=True,
            freeze_embeddings=False,
            freeze_lm_head=False,
        )
        student, _ = convert_from_toy_transformer(teacher, spec)

        # Structured repeating token patterns (length 16 = 4 meta-blocks of B=4) so loss decreases cleanly.
        base_patterns = torch.tensor(
            [
                [1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3, 4, 5, 6, 7, 8],
                [9, 10, 11, 12, 13, 14, 15, 16, 9, 10, 11, 12, 13, 14, 15, 16],
                [2, 4, 6, 8, 10, 12, 14, 16, 2, 4, 6, 8, 10, 12, 14, 16],
                [3, 6, 9, 12, 15, 18, 21, 24, 3, 6, 9, 12, 15, 18, 21, 24],
            ],
            dtype=torch.long,
        )

        def batch_stream():
            while True:
                yield base_patterns

        with tempfile.TemporaryDirectory() as tmpdir:
            dcfg = DistillConfig(
                max_steps=50,
                lr=3e-3,
                min_lr=3e-4,
                warmup_steps=5,
                grad_accum_steps=1,
                ce_weight=0.5,
                kl_weight=1.0,
                kl_temperature=2.0,
                hidden_weight=0.5,
                recursive_weight=0.3,
                stage1_fraction=0.2,
                stage2_fraction=0.6,
                precision="fp32",
                gradient_checkpointing=True,
                checkpoint_dir=tmpdir,
                save_every=25,
            )
            watchdog = MemoryWatchdog(min_start_ram_gib=0.1, min_runtime_ram_gib=0.1)
            trainer = PhotonDistillationTrainer(
                student=student, teacher=teacher, config=dcfg, device="cpu", watchdog=watchdog
            )
            history = trainer.train(batch_stream())

            self.assertEqual(len(history), 50)
            # Confirm all 3 stages executed!
            stages_seen = {int(h["stage"]) for h in history}
            self.assertEqual(stages_seen, {1, 2, 3})

            # Compare mean of first 5 steps vs last 5 steps.
            early_total = sum(float(h["total_loss"]) for h in history[:5]) / 5.0
            late_total = sum(float(h["total_loss"]) for h in history[-5:]) / 5.0
            early_ce = sum(float(h["ce_loss"]) for h in history[:5]) / 5.0
            late_ce = sum(float(h["ce_loss"]) for h in history[-5:]) / 5.0
            early_rec = sum(float(h["recursive_loss"]) for h in history[:5]) / 5.0
            late_rec = sum(float(h["recursive_loss"]) for h in history[-5:]) / 5.0

            self.assertLess(late_total, early_total * 0.65)
            self.assertLess(late_ce, early_ce * 0.65)
            self.assertLess(late_rec, early_rec)

            # Verify checkpoint resume loads cleanly and continues.
            ckpt = Path(tmpdir) / "latest.pt"
            self.assertTrue(ckpt.exists())
            trainer2 = PhotonDistillationTrainer(
                student=student, teacher=teacher, config=dcfg, device="cpu", watchdog=watchdog
            )
            loaded_step = trainer2.load_checkpoint(ckpt)
            self.assertEqual(loaded_step, 50)

    def test_memory_watchdog_guardrail(self) -> None:
        ok_wd = MemoryWatchdog(min_start_ram_gib=0.01, min_runtime_ram_gib=0.01)
        stats = ok_wd.check(phase="start")
        self.assertGreater(stats["available_gib"], 0.0)

        strict_wd = MemoryWatchdog(min_start_ram_gib=10_000.0, min_runtime_ram_gib=10_000.0)
        with self.assertRaises(MemoryGuardError):
            strict_wd.check(phase="start")

    def test_moe_freeze_policy_and_local_qwen35_inspect(self) -> None:
        policy = MoEFreezePolicy(enabled=True, train_router_gates=True)
        self.assertTrue(policy.should_freeze("encoders.1.backbone.layers.3.mlp.experts.12.up_proj.weight"))
        self.assertTrue(policy.should_freeze("encoders.1.backbone.layers.3.mlp.shared_expert.down_proj.weight"))
        self.assertFalse(policy.should_freeze("encoders.1.backbone.layers.3.mlp.gate.weight"))
        self.assertFalse(policy.should_freeze("encoders.1.backbone.layers.3.self_attn.q_proj.lora_a"))

        qwen35_dir = Path("models/Qwen3.5-4B")
        if qwen35_dir.exists():
            info = inspect_hf_model(qwen35_dir)
            self.assertEqual(info["num_hidden_layers"], 32)
            self.assertEqual(info["num_full_attention_layers"], 8)
            self.assertEqual(info["num_linear_attention_layers"], 24)
            self.assertTrue(info["is_hybrid"])
            self.assertEqual(info["recommended_backbone_mode"], "hf_hybrid")
            self.assertGreater(info["kv_reduction_ratio_4x4"], 15.0)

    def test_convert_from_real_hf_qwen3_config_cpu(self) -> None:
        """Verify end-to-end conversion from an actual transformers.Qwen3ForCausalLM on CPU."""
        from transformers import Qwen3Config, Qwen3ForCausalLM
        from photon.convert import convert_from_hf_causal_lm

        torch.manual_seed(62)
        qwen3_cfg = Qwen3Config(
            vocab_size=128,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=8,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            max_position_embeddings=512,
            tie_word_embeddings=True,
        )
        hf_model = Qwen3ForCausalLM(qwen3_cfg)
        hf_model.eval()

        spec = ConversionSpec(
            chunk_sizes=(4, 4),
            encoder_layers=(1, 4),
            decoder_layers=(2, 1),
            lora=LoRAConfig(enabled=True, rank=4, alpha=8.0),
        )
        photon, report = convert_from_hf_causal_lm(hf_model, spec)
        self.assertEqual(report.source_architecture, "qwen3")
        self.assertEqual(report.lora_wrapped_modules, 16)
        self.assertEqual(photon.config.backbone_mode, "native")

        # Verify forward + RecGen generate run cleanly on converted Qwen3 model!
        ids = torch.randint(0, 128, (1, 32))
        with torch.no_grad():
            out = photon(ids, labels=ids)
            self.assertEqual(out.logits.shape, (1, 32, 128))
            self.assertIsNotNone(out.total_loss)
            gen_ids, state = photon.generate(ids[:, :16], max_new_tokens=16, mode="recgen")
            self.assertEqual(gen_ids.shape, (1, 32))
            self.assertEqual(state.lower_encoder_calls, 0)
            self.assertEqual(state.kv_cache.encoder_level_bytes(0), 0)


if __name__ == "__main__":
    unittest.main()
