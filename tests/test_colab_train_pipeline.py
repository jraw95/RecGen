"""CPU smoke tests for Colab Qwen3 distillation trainer and Needle-in-a-Haystack evaluator."""
from __future__ import annotations

import hashlib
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
SCRIPTS_COLAB = ROOT / "scripts" / "colab"
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(SCRIPTS_COLAB) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_COLAB))

import eval_needle
import train_qwen3_colab


class TestColabTrainPipeline(unittest.TestCase):
    def _run_cmd(self, args: list[str]) -> subprocess.CompletedProcess[str]:
        env = os.environ.copy()
        env["PYTHONPATH"] = str(ROOT / "src")
        proc = subprocess.run(
            [sys.executable, *args],
            cwd=str(ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            self.fail(
                f"Command failed ({proc.returncode}): {' '.join(args)}\n"
                f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            )
        return proc

    def test_dry_run_toy_full_staged_unfreeze_onpolicy_and_stripped_reload(self) -> None:
        with tempfile.TemporaryDirectory(prefix="recgen_colab_toy_") as tmpdir:
            out_dir = Path(tmpdir) / "run1"
            self._run_cmd(
                [
                    str(SCRIPTS_COLAB / "train_qwen3_colab.py"),
                    "--dry-run-toy",
                    "--output-dir",
                    str(out_dir),
                ]
            )

            # Verify expected artifacts exist
            cfg_path = out_dir / "recgen_config.json"
            summary_path = out_dir / "summary.json"
            best_path = out_dir / "best_nonembed_bf16.pt"
            final_path = out_dir / "final_nonembed_bf16.pt"
            metrics_path = out_dir / "metrics.jsonl"
            for p in (cfg_path, summary_path, best_path, final_path, metrics_path):
                self.assertTrue(p.exists(), f"Missing expected artifact: {p}")

            # Verify 4 steps, staged unfreezing, linear ramp, cosine decay to 10%, on-policy rollouts, and val offsets
            records = [json.loads(line) for line in metrics_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            self.assertEqual(len(records), 4)

            # Step 1 (0-indexed step=0): backbone frozen, bridges active
            self.assertTrue(records[0]["backbone_frozen"])
            self.assertEqual(records[0]["lr_decoder"], 0.0)
            self.assertEqual(records[0]["lr_encoder"], 0.0)
            self.assertGreater(records[0]["lr_bridges"], 0.0)
            self.assertEqual(records[0]["onpolicy_tokens"], 0)

            # Step 2 (step=1): unfrozen, linear ramp at 50% of peak
            self.assertFalse(records[1]["backbone_frozen"])
            self.assertAlmostEqual(records[1]["lr_decoder"], 0.5 * 1e-4, places=10)
            self.assertAlmostEqual(records[1]["lr_encoder"], 0.5 * 4e-5, places=10)

            # Step 3 (step=2): peak backbone LR + on-policy rollout active
            self.assertFalse(records[2]["backbone_frozen"])
            self.assertAlmostEqual(records[2]["lr_decoder"], 1.0 * 1e-4, places=10)
            self.assertGreater(records[2]["onpolicy_tokens"], 0)
            self.assertIsNotNone(records[2]["onpolicy_kl"])

            # Step 4 (step=3): cosine decay reaches 10% floor + on-policy rollout active
            self.assertFalse(records[3]["backbone_frozen"])
            self.assertAlmostEqual(records[3]["lr_decoder"], 0.1 * 1e-4, places=10)
            self.assertAlmostEqual(records[3]["lr_encoder"], 0.1 * 4e-5, places=10)
            self.assertGreater(records[3]["onpolicy_tokens"], 0)

            # Validation metrics & per-offset perplexities (off0..off3) logged for wt2 and c4
            last = records[-1]
            for split in ("wt2", "c4"):
                self.assertIsNotNone(last[f"val_{split}_ppl"])
                self.assertGreater(last[f"val_{split}_ppl"], 1.0)
                for off in range(4):
                    key = f"val_{split}_off{off}_ppl"
                    self.assertIn(key, last)
                    self.assertIsNotNone(last[key])
                    self.assertGreater(last[key], 1.0)

            # Verify stripped BF16 checkpoint has zero frozen embed/lm_head tensors and all BF16 dtype
            stripped = torch.load(best_path, map_location="cpu", weights_only=True)
            for forbidden in ("enc_embed.weight", "dec_embed.weight", "lm_head.weight"):
                self.assertNotIn(forbidden, stripped)
            self.assertGreater(len(stripped), 0)
            for k, v in stripped.items():
                self.assertEqual(v.dtype, torch.bfloat16, f"Expected BF16 for {k}, got {v.dtype}")

            # Verify stripped checkpoint reloads cleanly into RecGenModel via teacher embedding restoration
            teacher = Qwen3ForCausalLM(
                Qwen3Config(
                    vocab_size=97,
                    hidden_size=32,
                    intermediate_size=64,
                    num_hidden_layers=4,
                    num_attention_heads=4,
                    num_key_value_heads=2,
                    head_dim=8,
                    tie_word_embeddings=True,
                )
            ).eval()
            reloaded = eval_needle.restore_and_load_recgen(best_path, cfg_path, teacher, dtype=torch.float32)
            x = torch.randint(3, 90, (1, 16), dtype=torch.long)
            out = reloaded(x)
            self.assertEqual(tuple(out.logits.shape), (1, 16, 97))
            self.assertTrue(torch.isfinite(out.logits).all())

            # Verify warm-starting from stripped BF16 checkpoint via --init-from-ckpt
            out_dir2 = Path(tmpdir) / "run2_warmstart"
            self._run_cmd(
                [
                    str(SCRIPTS_COLAB / "train_qwen3_colab.py"),
                    "--dry-run-toy",
                    "--init-from-ckpt",
                    str(best_path),
                    "--output-dir",
                    str(out_dir2),
                ]
            )
            self.assertTrue((out_dir2 / "best_nonembed_bf16.pt").exists())

    def test_dry_run_toy_lora_stage2_grad_accum_and_full_export(self) -> None:
        with tempfile.TemporaryDirectory(prefix="recgen_colab_lora_") as tmpdir:
            out_dir = Path(tmpdir) / "run_lora"
            self._run_cmd(
                [
                    str(SCRIPTS_COLAB / "train_qwen3_colab.py"),
                    "--dry-run-toy",
                    "--adapt-mode",
                    "lora",
                    "--lora-rank",
                    "8",
                    "--stage2-seq-len",
                    "64",
                    "--stage2-start-frac",
                    "0.5",
                    "--grad-accum",
                    "2",
                    "--early-token-layers",
                    "1",
                    "--decoder-overlap-tokens",
                    "1",
                    "--token-adapter-type",
                    "swiglu_residual",
                    "--save-full-weights",
                    "--output-dir",
                    str(out_dir),
                ]
            )

            records = [
                json.loads(line)
                for line in (out_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertEqual(len(records), 4)
            # Steps 1-2 in Stage 1 (seq_len=32), steps 3-4 in Stage 2 (seq_len=64) with constant tokens/step
            self.assertEqual([r["stage"] for r in records], [1, 1, 2, 2])
            self.assertEqual([r["seq_len"] for r in records], [32, 32, 64, 64])
            tok_deltas = [records[0]["tokens_seen"]] + [
                records[i]["tokens_seen"] - records[i - 1]["tokens_seen"] for i in range(1, 4)
            ]
            self.assertEqual(len(set(tok_deltas)), 1, f"Tokens/step should stay constant across Stage 2: {tok_deltas}")

            # Exported non-embed weights must have LoRA merged (no .lora_a/.lora_b) and embeddings stripped
            best_nonembed = torch.load(out_dir / "best_nonembed_bf16.pt", map_location="cpu", weights_only=True)
            self.assertFalse(any(".lora_a" in k or ".lora_b" in k for k in best_nonembed))
            self.assertNotIn("lm_head.weight", best_nonembed)

            # Full weights flag must also emit best_full_bf16.pt with embeddings intact
            best_full = torch.load(out_dir / "best_full_bf16.pt", map_location="cpu", weights_only=True)
            self.assertIn("enc_embed.weight", best_full)
            self.assertIn("dec_embed.weight", best_full)
            self.assertIn("lm_head.weight", best_full)

    def test_chatml_formatting_and_512_subwindow_disjointness(self) -> None:
        chat = train_qwen3_colab.format_qwen3_chat("What is 2+2?", "4", with_system=False)
        self.assertEqual(
            chat,
            "<|im_start|>user\nWhat is 2+2?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n4<|im_end|>",
        )
        self.assertEqual(train_qwen3_colab.CLEAN_MATH_TYPES, frozenset({"GSM_AnsAug", "MATH_AnsAug"}))

        # Verify pack_domain_rows strictly rejects a 2048-token row containing a held-out 512-token sub-window
        class _IdentityTok:
            eos_token_id = 999

            def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
                return [int(x) for x in text.split()]

        tok = _IdentityTok()
        heldout_win = np.arange(100, 612, dtype="<i4")
        heldout_hashes = {hashlib.sha256(heldout_win.tobytes()).digest()}

        # Doc 1 embeds the exact held-out 512-token window in sub-window [512:1024] -> MUST be rejected
        bad_row = list(range(1, 513)) + heldout_win.tolist() + list(range(2000, 3023))  # 2047 + eos = 2048
        good_row = list(range(5000, 7047))  # 2047 + eos = 2048

        docs = [
            ("bad", " ".join(map(str, bad_row))),
            ("good", " ".join(map(str, good_row))),
        ]
        with tempfile.TemporaryDirectory(prefix="recgen_disjoint_") as tmpdir:
            out_path = Path(tmpdir) / "packed.int32"
            stats = train_qwen3_colab.pack_domain_rows(
                iter(docs),
                tok=tok,
                eos_id=999,
                out_path=out_path,
                target_rows=1,
                row_len=2048,
                excluded_subwindows=heldout_hashes,
                seen_row_hashes=set(),
                sub_len=512,
            )
            self.assertEqual(stats["packed"], 1)
            self.assertEqual(stats["rejected_overlap"], 1)
            overlaps = train_qwen3_colab.check_corpus_disjointness(out_path, 2048, heldout_hashes, sub_len=512)
            self.assertEqual(overlaps, 0)

    def test_eval_needle_toy(self) -> None:
        with tempfile.TemporaryDirectory(prefix="recgen_needle_test_") as tmpdir:
            out_dir = Path(tmpdir) / "needle_out"
            self._run_cmd(
                [
                    str(SCRIPTS_COLAB / "eval_needle.py"),
                    "--toy",
                    "--out-dir",
                    str(out_dir),
                ]
            )

            json_path = out_dir / "needle_report.json"
            md_path = out_dir / "needle_report.md"
            self.assertTrue(json_path.exists())
            self.assertTrue(md_path.exists())

            report = json.loads(json_path.read_text(encoding="utf-8"))
            self.assertEqual(report["context_lens"], [512, 768])
            self.assertEqual(report["depths"], [0.2, 0.8])
            self.assertEqual(len(report["cells"]), 4)
            self.assertIn("stock", report["summary"])
            self.assertIn("recgen", report["summary"])
            for cell in report["cells"]:
                self.assertEqual(len(cell["passkey"]), 6)
                self.assertTrue(cell["passkey"].isdigit())
                self.assertEqual(cell["actual_prompt_len"], cell["context_len"])
                self.assertFalse(cell["stock"]["oom"])
                self.assertFalse(cell["recgen"]["oom"])
                self.assertGreater(cell["recgen"]["peak_global_kv_bytes"], 0)
            for L in (512, 768):
                pos_by_d = {c["depth"]: c["needle_token_pos"] for c in report["cells"] if c["context_len"] == L}
                self.assertGreater(pos_by_d[0.8], pos_by_d[0.2])

            md = md_path.read_text(encoding="utf-8")
            self.assertIn("## Stock HF Matrix", md)
            self.assertIn("## RecGen Matrix", md)
            self.assertIn("| 0.20 |", md)
            self.assertIn("| 0.80 |", md)


if __name__ == "__main__":
    unittest.main()
