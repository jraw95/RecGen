"""CPU unit tests for post-hoc Lossless MTP-3 drafter trainer (`scripts/train_mtp_posthoc.py`)."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "scripts"
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from recgen.config import LoRAConfig, RecGenConfig, TransformerBlockConfig
from recgen.convert import ConversionSpec, convert_from_hf_causal_lm
from recgen.model import RecGenModel
import train_mtp_posthoc


def _cpu_env() -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "src")
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["ROCR_VISIBLE_DEVICES"] = ""
    env["HIP_VISIBLE_DEVICES"] = ""
    return env


class TestTrainMTPPosthoc(unittest.TestCase):
    def _run_cli(self, args: list[str]) -> subprocess.CompletedProcess[str]:
        proc = subprocess.run(
            [sys.executable, str(SCRIPTS_DIR / "train_mtp_posthoc.py"), *args],
            cwd=str(ROOT),
            env=_cpu_env(),
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            self.fail(
                f"train_mtp_posthoc.py failed ({proc.returncode}): {' '.join(args)}\n"
                f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            )
        return proc

    def test_dry_run_toy_zero_drift_loss_decrease_parity_and_reload(self) -> None:
        with tempfile.TemporaryDirectory(prefix="recgen_mtp_posthoc_toy_") as tmpdir:
            out_dir = Path(tmpdir) / "run_toy"
            self._run_cli(["--dry-run-toy", "--output-dir", str(out_dir)])

            cfg_path = out_dir / "recgen_config.json"
            full_path = out_dir / "model_bf16.pt"
            stripped_path = out_dir / "best_nonembed_bf16.pt"
            summary_path = out_dir / "mtp_summary.json"
            metrics_path = out_dir / "metrics.jsonl"
            for p in (cfg_path, full_path, stripped_path, summary_path, metrics_path):
                self.assertTrue(p.exists(), f"Missing expected artifact: {p}")

            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            self.assertTrue(summary["exact_parity_pass"])
            self.assertEqual(summary["hyperparams"]["mtp_draft_steps"], 3)
            self.assertGreater(len(summary["loss_curve"]), 0)
            self.assertIsNotNone(summary["initial_loss"])
            self.assertIsNotNone(summary["final_loss"])
            self.assertLess(
                summary["final_loss"],
                summary["initial_loss"] * 0.7,
                f"Expected clear MTP loss decrease: initial={summary['initial_loss']} final={summary['final_loss']}",
            )

            # Both h0_mtp2 and boundary_mtp3 evaluated with 100% exact greedy parity
            for eval_key in ("initial_eval", "best_eval", "final_eval"):
                ev = summary[eval_key]
                self.assertTrue(ev["exact_parity_pass"])
                for strat in ("h0_mtp2", "boundary_mtp3"):
                    self.assertIn(strat, ev)
                    s_ev = ev[strat]
                    self.assertTrue(s_ev["exact_greedy_parity"])
                    self.assertEqual(s_ev["mismatched_tokens"], 0)
                    self.assertGreater(s_ev["drafted_tokens"], 0)
                    self.assertGreater(s_ev["verify_passes"], 0)
                    self.assertGreaterEqual(s_ev["acceptance_rate"], 0.0)
                    self.assertLessEqual(s_ev["acceptance_rate"], 1.0)
                    self.assertGreaterEqual(s_ev["mean_tokens_per_verify_pass"], 1.0)

            # 100% bit-for-bit base weight invariance against original base checkpoint
            base_sd = torch.load(out_dir / "_toy_base_ckpt" / "model_bf16.pt", map_location="cpu", weights_only=True)
            exported_full = torch.load(full_path, map_location="cpu", weights_only=True)
            exported_stripped = torch.load(stripped_path, map_location="cpu", weights_only=True)

            self.assertTrue(any(k.startswith("mtp_drafter.") for k in exported_full))
            self.assertTrue(any(k.startswith("mtp_drafter.") for k in exported_stripped))
            for forbidden in ("enc_embed.weight", "dec_embed.weight", "lm_head.weight"):
                self.assertIn(forbidden, exported_full)
                self.assertNotIn(forbidden, exported_stripped)

            for k, v in exported_full.items():
                self.assertEqual(v.dtype, torch.bfloat16, f"Expected BF16 in model_bf16.pt for {k}")
            for k, v in exported_stripped.items():
                self.assertEqual(v.dtype, torch.bfloat16, f"Expected BF16 in best_nonembed_bf16.pt for {k}")

            for k, base_t in base_sd.items():
                self.assertIn(k, exported_full)
                self.assertTrue(
                    torch.equal(base_t, exported_full[k]),
                    f"Base weight drifted in exported model_bf16.pt: {k}",
                )
                if k not in train_mtp_posthoc.STRIPPED_EMBED_KEYS:
                    self.assertIn(k, exported_stripped)
                    self.assertTrue(
                        torch.equal(base_t, exported_stripped[k]),
                        f"Base weight drifted in exported best_nonembed_bf16.pt: {k}",
                    )

            # Reload exported checkpoint cleanly and verify exact base logits + MTP greedy exactness
            reloaded_cfg = RecGenConfig.load_json(cfg_path)
            self.assertEqual(reloaded_cfg.mtp_draft_steps, 3)
            reloaded = RecGenModel(reloaded_cfg).eval()
            reloaded.load_state_dict(exported_full, strict=True)
            reloaded.to(dtype=torch.float32)

            base_cfg = RecGenConfig.load_json(out_dir / "_toy_base_ckpt" / "recgen_config.json")
            self.assertEqual(base_cfg.mtp_draft_steps, 0)
            base_model = RecGenModel(base_cfg).eval()
            base_model.load_state_dict(base_sd, strict=True)
            base_model.to(dtype=torch.float32)

            test_ids = torch.randint(0, reloaded_cfg.vocab_size, (2, 16), dtype=torch.long)
            with torch.no_grad():
                base_logits = base_model(test_ids).logits
                reloaded_logits = reloaded(test_ids).logits
                assert base_logits is not None and reloaded_logits is not None
                self.assertTrue(
                    torch.equal(base_logits, reloaded_logits),
                    f"Reloaded base logits differ from original base model (max diff={(base_logits - reloaded_logits).abs().max().item()})",
                )

            ev_reloaded = train_mtp_posthoc.evaluate_mtp_acceptance_and_parity(
                reloaded,
                test_ids,
                gen_blocks=4,
                device=torch.device("cpu"),
                amp_dtype=torch.float32,
                assert_exact_parity=True,
            )
            self.assertTrue(ev_reloaded["exact_parity_pass"])
            self.assertTrue(ev_reloaded["h0_mtp2"]["exact_greedy_parity"])
            self.assertTrue(ev_reloaded["boundary_mtp3"]["exact_greedy_parity"])

    def test_in_memory_base_weights_unchanged_with_zero_overlap(self) -> None:
        """Verify in-memory base params are bit-for-bit unchanged when decoder_overlap_tokens=0 (exercises start_emb)."""
        torch.manual_seed(123)
        with tempfile.TemporaryDirectory(prefix="recgen_mtp_inmem_") as tmpdir:
            tmp = Path(tmpdir)
            enc_cfg = TransformerBlockConfig(
                hidden_size=32, intermediate_size=64, num_layers=2, num_attention_heads=4, num_key_value_heads=2
            )
            dec_cfg = TransformerBlockConfig(
                hidden_size=32, intermediate_size=64, num_layers=2, num_attention_heads=4, num_key_value_heads=2
            )
            cfg = RecGenConfig(
                vocab_size=24,
                chunk_sizes=(4,),
                converter_prefix_lengths=(2,),
                chunker_types=("linear",),
                encoder_embed_dim=32,
                decoder_embed_dim=32,
                encoders=(enc_cfg,),
                decoders=(dec_cfg,),
                tie_word_embeddings=False,
                tie_encoder_decoder_embeddings=True,
                use_token_adapter=True,
                decoder_overlap_tokens=0,
                grounded_l1_recgen=True,
                mtp_draft_steps=0,
            )
            base = RecGenModel(cfg).eval()
            base_dir = tmp / "base"
            base_dir.mkdir()
            cfg.save_json(base_dir / "recgen_config.json")
            torch.save(base.state_dict(), base_dir / "model.pt")

            corpus_path = tmp / "corpus.int32"
            rng = np.random.default_rng(123)
            rows = (np.arange(64)[None, :] + rng.integers(0, 24, size=(24, 1))) % 24
            rows.astype("<i4").tofile(corpus_path)

            model, load_meta = train_mtp_posthoc.load_base_and_attach_mtp(
                base_dir,
                mtp_draft_steps=3,
                mtp_hidden_dim=0,
                device=torch.device("cpu"),
                amp_dtype=torch.float32,
            )
            self.assertEqual(load_meta["base_had_mtp_steps"], 0)
            self.assertFalse(load_meta["warm_started_mtp"])
            self.assertGreater(load_meta["trainable_params"], 0)
            self.assertGreater(load_meta["frozen_base_params"], 0)

            base_before = {
                k: p.detach().clone()
                for k, p in model.named_parameters()
                if not k.startswith("mtp_drafter.")
            }
            mtp_before = {
                k: p.detach().clone()
                for k, p in model.named_parameters()
                if k.startswith("mtp_drafter.")
            }
            for k, p in model.named_parameters():
                if k.startswith("mtp_drafter."):
                    self.assertTrue(p.requires_grad)
                else:
                    self.assertFalse(p.requires_grad)

            stream, val_prompts = train_mtp_posthoc.build_train_stream_and_val_prompts(
                corpus_file=corpus_path,
                corpus_row_len=64,
                seq_len=32,
                seed=123,
                chunk_size=4,
                eval_prompts=2,
                eval_prompt_len=16,
            )
            args = argparse.Namespace(
                output_dir=tmp / "out",
                lr=2e-2,
                warmup_frac=0.05,
                weight_decay=0.01,
                max_grad_norm=1.0,
                batch_size=4,
                grad_accum=1,
                seq_len=32,
                total_steps=32,
                loss_tile_size=16,
                kl_weight=1.0,
                ce_weight=0.2,
                hid_weight=0.1,
                h0_weight=1.0,
                boundary_weight=1.0,
                compile_t1=False,
                max_minutes=0.0,
                eval_every_steps=16,
                eval_gen_blocks=4,
            )
            summary = train_mtp_posthoc.train_posthoc_mtp(
                model, load_meta, stream, val_prompts, args, torch.device("cpu"), torch.float32
            )

            # Every base parameter is 100% bit-for-bit unchanged
            for k, before_t in base_before.items():
                after_t = dict(model.named_parameters())[k].detach()
                self.assertTrue(torch.equal(before_t, after_t), f"Base parameter changed in-memory: {k}")

            # MTP parameters updated (including start_emb when overlap=0)
            changed_mtp = [
                k
                for k, before_t in mtp_before.items()
                if not torch.equal(before_t, dict(model.named_parameters())[k].detach())
            ]
            self.assertGreater(len(changed_mtp), 0)
            self.assertIn("mtp_drafter.start_emb", changed_mtp)
            self.assertLess(summary["final_loss"], summary["initial_loss"] * 0.75)
            self.assertLess(summary["loss_curve"][-1]["h0_kl"], summary["loss_curve"][0]["h0_kl"])
            self.assertLess(summary["loss_curve"][-1]["bnd_kl"], summary["loss_curve"][0]["bnd_kl"])
            self.assertTrue(summary["exact_parity_pass"])

    def test_stripped_checkpoint_restore_and_warmstart_from_mtp3(self) -> None:
        """Verify auto-restoring stripped embeddings from --model-dir and warm-starting an mtp_draft_steps=3 ckpt."""
        torch.manual_seed(77)
        with tempfile.TemporaryDirectory(prefix="recgen_mtp_stripped_") as tmpdir:
            tmp = Path(tmpdir)
            hf_dir = tmp / "tiny_qwen3"
            teacher = Qwen3ForCausalLM(
                Qwen3Config(
                    vocab_size=40,
                    hidden_size=32,
                    intermediate_size=64,
                    num_hidden_layers=4,
                    num_attention_heads=4,
                    num_key_value_heads=2,
                    head_dim=8,
                    tie_word_embeddings=True,
                )
            ).eval()
            with torch.no_grad():
                teacher.model.embed_tokens.weight.mul_(5.0)
            teacher.save_pretrained(hf_dir)

            spec = ConversionSpec(
                chunk_sizes=(4,),
                converter_prefix_lengths=(2,),
                encoder_layers=(2,),
                decoder_layers=(2,),
                grounded_l1_recgen=True,
                decoder_overlap_tokens=1,
                lora=LoRAConfig(enabled=False),
                freeze_coarse_backbone=False,
                mtp_draft_steps=0,
            )
            recgen_base, _ = convert_from_hf_causal_lm(teacher, spec)
            stripped_dir = tmp / "stripped_ckpt"
            stripped_dir.mkdir()
            recgen_base.config.save_json(stripped_dir / "recgen_config.json")
            torch.save(
                train_mtp_posthoc.export_bf16_state_dict(recgen_base, strip_embeddings=True),
                stripped_dir / "best_nonembed_bf16.pt",
            )

            corpus_path = tmp / "train_512.int32"
            rng = np.random.default_rng(77)
            rows = (np.arange(512)[None, :] * 3 + rng.integers(0, 40, size=(8, 1))) % 40
            rows.astype("<i4").tofile(corpus_path)

            # Pass 1: load stripped mtp_draft_steps=0 checkpoint with --model-dir
            out1 = tmp / "mtp_run1"
            self._run_cli(
                [
                    "--base-ckpt",
                    str(stripped_dir),
                    "--model-dir",
                    str(hf_dir),
                    "--corpus-file",
                    str(corpus_path),
                    "--output-dir",
                    str(out1),
                    "--device",
                    "cpu",
                    "--total-steps",
                    "24",
                    "--batch-size",
                    "4",
                    "--seq-len",
                    "32",
                    "--loss-tile-size",
                    "16",
                    "--eval-every-steps",
                    "12",
                    "--eval-prompts",
                    "2",
                    "--eval-prompt-len",
                    "16",
                    "--eval-gen-blocks",
                    "3",
                    "--lr",
                    "2e-2",
                ]
            )
            s1 = json.loads((out1 / "mtp_summary.json").read_text(encoding="utf-8"))
            self.assertTrue(s1["load_meta"]["restored_embeddings"])
            self.assertFalse(s1["load_meta"]["warm_started_mtp"])
            self.assertTrue(s1["exact_parity_pass"])
            self.assertLess(s1["final_loss"], s1["initial_loss"])

            # Pass 2: warm-start from exported out1 directory (full model_bf16.pt with mtp_draft_steps=3, no --model-dir needed)
            out2 = tmp / "mtp_run2"
            self._run_cli(
                [
                    "--base-ckpt",
                    str(out1),
                    "--corpus-file",
                    str(corpus_path),
                    "--output-dir",
                    str(out2),
                    "--device",
                    "cpu",
                    "--total-steps",
                    "4",
                    "--batch-size",
                    "2",
                    "--seq-len",
                    "32",
                    "--loss-tile-size",
                    "16",
                    "--eval-every-steps",
                    "4",
                    "--eval-prompts",
                    "2",
                    "--eval-prompt-len",
                    "16",
                    "--eval-gen-blocks",
                    "3",
                    "--lr",
                    "2e-3",
                ]
            )
            s2 = json.loads((out2 / "mtp_summary.json").read_text(encoding="utf-8"))
            self.assertFalse(s2["load_meta"]["restored_embeddings"])
            self.assertTrue(s2["load_meta"]["warm_started_mtp"])
            self.assertEqual(s2["load_meta"]["base_had_mtp_steps"], 3)
            self.assertTrue(s2["exact_parity_pass"])


if __name__ == "__main__":
    unittest.main()
