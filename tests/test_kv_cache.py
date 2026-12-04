"""Measured KV-cache tensor byte reduction and O(1) bounded local cache tests."""

from __future__ import annotations

import unittest

import torch

from racgen.bench import (
    analytical_kv_scaling_table,
    benchmark_racgen,
    benchmark_vanilla,
    evaluate_perplexity,
)
from racgen.config import RacgenConfig, TransformerBlockConfig
from racgen.convert import ConversionSpec, convert_from_toy_transformer
from racgen.model import RacgenModel, VanillaCausalLM


class TestRacgenKVCache(unittest.TestCase):
    def test_measured_kv_bytes_match_theory_exact(self) -> None:
        """Measured Racgen/HierGen tensor bytes match theoretical formula to the single byte."""
        torch.manual_seed(50)
        stock_cfg = TransformerBlockConfig(
            hidden_size=64,
            intermediate_size=128,
            num_layers=8,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=8192,
        )
        vanilla = VanillaCausalLM(vocab_size=128, block_cfg=stock_cfg)
        racgen, _ = convert_from_toy_transformer(
            vanilla,
            ConversionSpec(
                chunk_sizes=(4, 4),
                encoder_layers=(1, 4),
                decoder_layers=(2, 1),
            ),
        )
        vanilla.eval()
        racgen.eval()

        dtype_bytes = 4  # FP32 on CPU
        peak_local_by_len: list[int] = []

        for seq_len in (64, 256, 1024, 4096):
            prompt = torch.randint(0, 128, (1, seq_len - 16))
            # Vanilla prefill + 16 decode steps -> total `seq_len`
            _, v_cache = vanilla.generate(prompt, max_new_tokens=16, temperature=0.0)
            v_bytes = v_cache.nbytes()
            expected_v_bytes = seq_len * stock_cfg.kv_bytes_per_position(dtype_bytes)
            self.assertEqual(v_bytes, expected_v_bytes)

            # Racgen recursive prefill + 1 meta-block (16 tokens) -> total `seq_len`
            _, p_state = racgen.generate(prompt, max_new_tokens=16, mode="racgen", temperature=0.0)
            p_global_bytes = p_state.kv_cache.global_kv_bytes()
            expected_p_global = racgen.config.theoretical_global_kv_bytes(
                seq_len, mode="racgen", batch_size=1, dtype_bytes=dtype_bytes
            )
            self.assertEqual(p_global_bytes, expected_p_global)
            # Zero-cache prefill on lower encoders: peak_global_bytes MUST equal steady-state top-level KV!
            self.assertEqual(p_state.kv_cache.peak_global_bytes, expected_p_global)
            self.assertEqual(p_state.kv_cache.encoder_level_bytes(0), 0)
            self.assertEqual(p_state.kv_cache.active_local_bytes, 0)
            peak_local_by_len.append(p_state.kv_cache.peak_local_bytes)

            # Theoretical global reduction: B=16 * (8L / 4L) = 32.0x exact!
            ratio = v_bytes / float(p_global_bytes)
            self.assertAlmostEqual(ratio, 32.0, places=6)

        # Local decoder KV cache high-water mark MUST be strictly O(1) constant across 64..4096!
        self.assertEqual(len(set(peak_local_by_len)), 1)
        expected_local = racgen.config.theoretical_peak_local_kv_bytes(
            batch_size=1, dtype_bytes=dtype_bytes
        )
        self.assertEqual(peak_local_by_len[0], expected_local)

    def test_bench_harness_cpu_smoke(self) -> None:
        """Benchmark runtime (TTFT, tok/s, TPM, PPL, analytical 2K-1M table) runs cleanly on CPU."""
        torch.manual_seed(51)
        stock_cfg = TransformerBlockConfig(
            hidden_size=32,
            intermediate_size=64,
            num_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=2048,
        )
        vanilla = VanillaCausalLM(vocab_size=64, block_cfg=stock_cfg)
        racgen, _ = convert_from_toy_transformer(vanilla, ConversionSpec(chunk_sizes=(2, 2)))

        prompt = torch.randint(0, 64, (1, 64))
        v_row = benchmark_vanilla(vanilla, prompt, decode_len=16)
        p_row = benchmark_racgen(racgen, prompt, decode_len=16, mode="racgen")

        self.assertGreater(v_row.peak_kv_bytes, p_row.peak_kv_bytes)
        self.assertGreater(p_row.decode_tok_per_s, 0.0)
        self.assertGreater(p_row.tpm_tok_s_per_gib, 0.0)

        ppl_v = evaluate_perplexity(vanilla, prompt, window_size=32)
        ppl_p = evaluate_perplexity(racgen, prompt, window_size=32)
        self.assertGreater(ppl_v, 1.0)
        self.assertGreater(ppl_p, 1.0)

        table = analytical_kv_scaling_table(stock_cfg, racgen.config)
        self.assertEqual(len(table), 6)
        self.assertEqual(table[-1]["context_len"], 1_048_576)
        self.assertGreater(table[-1]["racgen_compression_ratio"], 3.0)


if __name__ == "__main__":
    unittest.main()
