"""CPU end-to-end coverage for the standalone Pareto benchmark."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from recgen.config import RecGenConfig, TransformerBlockConfig


ROOT = Path(__file__).resolve().parents[1]


class BenchParetoSmokeTest(unittest.TestCase):
    def test_toy_cpu_reports_timings_and_exact_kv_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_json = Path(tmp) / "reports" / "pareto.json"
            out_md = Path(tmp) / "reports" / "pareto.md"
            result = subprocess.run(
                [
                    sys.executable, str(ROOT / "scripts" / "bench_pareto.py"),
                    "--toy", "--device", "cpu", "--pack-projections",
                    "--suite", "longctx", "--workloads", "PF_12_8_B1,DE_9_6_B3",
                    "--out-json", str(out_json), "--out-md", str(out_md),
                ],
                cwd=ROOT, capture_output=True, text=True, timeout=60, check=True,
            )
            report = json.loads(out_json.read_text(encoding="utf-8"))
            md = out_md.read_text(encoding="utf-8")

        self.assertEqual(md, result.stdout)
        self.assertEqual(report["environment"]["device"], "cpu")
        self.assertIsNone(report["environment"]["gpu_name"])
        self.assertTrue(report["environment"]["pytorch_version"])
        self.assertIn("cuda_version", report["environment"])
        self.assertIn("hip_version", report["environment"])
        self.assertTrue(report["benchmark"]["custom_workloads"])
        self.assertFalse(report["benchmark"]["check_host_ram"])
        self.assertEqual(report["benchmark"]["prefill_chunk_size"], 512)
        self.assertEqual(report["benchmark"]["logits_to_keep"], 1)

        stock, recgen = report["models"]
        self.assertEqual(stock["dtype"], "torch.float32")
        self.assertEqual(recgen["dtype"], "torch.float32")
        self.assertGreater(recgen["packed_projections"], 0)
        stock_config = TransformerBlockConfig(**stock["config"]["block"])
        recgen_config = RecGenConfig.from_dict(recgen["config"])
        self.assertEqual(recgen_config.meta_block_size, 4)
        self.assertEqual(
            [(w["name"], w["prompt_len"], w["decode_len"], w["batch_size"]) for w in report["workloads"]],
            [("PF_12_8_B1", 12, 8, 1), ("DE_9_6_B3", 9, 6, 3)],
        )
        self.assertEqual(len(report["results"]), 4)
        rows = {(row["workload"], row["model"]): row for row in report["results"]}
        for w in report["workloads"]:
            workload = w["name"]
            batch, prompt, decode = w["batch_size"], w["prompt_len"], w["decode_len"]
            stock_row = rows[workload, stock["name"]]
            recgen_row = rows[workload, recgen["name"]]
            stock_bytes = batch * (prompt + decode) * stock_config.kv_bytes_per_position(dtype_bytes=4)
            block_size = recgen_config.meta_block_size
            rounded_tokens = ((prompt + decode + block_size - 1) // block_size) * block_size
            global_unit_bytes = batch * recgen_config.encoders[-1].kv_bytes_per_position(dtype_bytes=4)
            local_bytes = recgen_config.theoretical_peak_local_kv_bytes(batch_size=batch, dtype_bytes=4)
            final_global_bytes = (rounded_tokens // block_size) * global_unit_bytes
            # The last block's local cache is freed before the final top-level update.
            recgen_bytes = max(final_global_bytes, final_global_bytes - global_unit_bytes + local_bytes)
            for row, expected_bytes in ((stock_row, stock_bytes), (recgen_row, recgen_bytes)):
                with self.subTest(workload=workload, model=row["model"]):
                    self.assertEqual(row["status"], "OK")
                    self.assertGreater(row["ttft_ms"], 0)
                    self.assertGreater(row["decode_s"], 0)
                    self.assertAlmostEqual(row["decode_tok_s"], batch * decode / row["decode_s"])
                    self.assertAlmostEqual(row["decode_tok_s_per_stream"], row["decode_tok_s"] / batch)
                    self.assertEqual(row["peak_kv_bytes"], expected_bytes)
                    self.assertEqual(row["kv_bytes_per_sample"], expected_bytes / batch)
                    self.assertEqual(row["kv_mib_per_sample"], expected_bytes / (batch * 2**20))
                    self.assertAlmostEqual(row["kv_bytes_per_token"], expected_bytes / (batch * (prompt + decode)))
                    self.assertAlmostEqual(row["kv_tpm"], row["decode_tok_s"] / (expected_bytes / 2**30))
                    self.assertEqual(row["peak_vram_gib"], 0.0)
                    self.assertEqual(row["peak_vram_ktpm"], 0.0)
                    self.assertAlmostEqual(row["speedup_vs_stock"], row["decode_tok_s"] / stock_row["decode_tok_s"])
                    self.assertAlmostEqual(row["kv_compression_vs_stock"], stock_bytes / expected_bytes)
                    self.assertIn(f"| {workload} | {row['model']} | OK |", md)
        for label in ("Speedup", "KV compression", "Peak VRAM", "pytorch_version", "cuda_version", "chunk_sizes"):
            self.assertIn(label, md)


if __name__ == "__main__":
    unittest.main()
