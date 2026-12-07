"""Comprehensive CPU unit tests for:
1. Multi-Tap Encoder Prefix (`encoder_tap_layers`, `MultiTapContextConverter`)
2. Hybrid Sliding-Window + Few Global Encoder Layers (`sliding_window`, `global_layer_indices`)
3. Lossless In-Block Speculative Decoding (`RecGenMTPDrafter`, `compute_mtp_losses`, `decode_meta_block_recgen_mtp`, KL = 0.0)
"""

from __future__ import annotations

import copy
import json
import unittest

import torch

from recgen.cache import LayerKVCache
from recgen.config import LoRAConfig, RecGenConfig, TransformerBlockConfig
from recgen.convert import ConversionSpec, convert_from_toy_transformer
from recgen.layers import CausalTransformerStack, MultiTapContextConverter, RecGenMTPDrafter
from recgen.model import RecGenModel, VanillaCausalLM, _logits_to_probs


def _make_l1_config(
    *,
    vocab_size: int = 48,
    hidden_size: int = 32,
    intermediate_size: int = 64,
    num_heads: int = 4,
    num_kv_heads: int = 2,
    chunk_size: int = 4,
    prefix_len: int = 2,
    enc_layers: int = 4,
    dec_layers: int = 2,
    encoder_tap_layers: tuple[int, ...] = (),
    sliding_window: int | None = None,
    global_layer_indices: tuple[int, ...] = (),
    decoder_overlap_tokens: int = 0,
    early_token_layers: int = 0,
    grounded_l1_recgen: bool = True,
    mtp_draft_steps: int = 0,
    mtp_hidden_dim: int | None = None,
) -> RecGenConfig:
    enc_cfg = TransformerBlockConfig(
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_layers=enc_layers,
        num_attention_heads=num_heads,
        num_key_value_heads=num_kv_heads,
        max_position_embeddings=512,
        sliding_window=sliding_window,
        global_layer_indices=global_layer_indices,
    )
    dec_cfg = TransformerBlockConfig(
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_layers=dec_layers,
        num_attention_heads=num_heads,
        num_key_value_heads=num_kv_heads,
        max_position_embeddings=128,
    )
    return RecGenConfig(
        vocab_size=vocab_size,
        chunk_sizes=(chunk_size,),
        converter_prefix_lengths=(prefix_len,),
        chunker_types=("linear",),
        encoder_embed_dim=hidden_size,
        decoder_embed_dim=hidden_size,
        encoders=(enc_cfg,),
        decoders=(dec_cfg,),
        tie_word_embeddings=False,
        tie_encoder_decoder_embeddings=True,
        use_token_adapter=True,
        decoder_overlap_tokens=decoder_overlap_tokens,
        early_token_layers=early_token_layers,
        grounded_l1_recgen=grounded_l1_recgen,
        encoder_tap_layers=encoder_tap_layers,
        mtp_draft_steps=mtp_draft_steps,
        mtp_hidden_dim=mtp_hidden_dim,
    )


class TestConfigAndSerialization(unittest.TestCase):
    def test_config_roundtrip_and_validation(self) -> None:
        cfg = _make_l1_config(
            prefix_len=4,
            enc_layers=4,
            encoder_tap_layers=(1, 3),
            sliding_window=4,
            global_layer_indices=(1, 3),
            mtp_draft_steps=3,
            mtp_hidden_dim=24,
        )
        raw = json.dumps(cfg.to_dict())
        reloaded = RecGenConfig.from_dict(json.loads(raw))
        self.assertEqual(reloaded.encoder_tap_layers, (1, 3))
        self.assertEqual(reloaded.encoders[-1].sliding_window, 4)
        self.assertEqual(reloaded.encoders[-1].global_layer_indices, (1, 3))
        self.assertEqual(reloaded.mtp_draft_steps, 3)
        self.assertEqual(reloaded.mtp_hidden_dim, 24)

        # Invalid tap / prefix divisibility
        with self.assertRaises(ValueError):
            _make_l1_config(prefix_len=3, enc_layers=4, encoder_tap_layers=(1, 3))
        # Out-of-bounds tap index
        with self.assertRaises(ValueError):
            _make_l1_config(prefix_len=2, enc_layers=4, encoder_tap_layers=(1, 4))
        # Duplicate tap index
        with self.assertRaises(ValueError):
            _make_l1_config(prefix_len=2, enc_layers=4, encoder_tap_layers=(1, 1))
        # Invalid sliding window
        with self.assertRaises(ValueError):
            _make_l1_config(sliding_window=0)
        # Invalid mtp_draft_steps >= chunk_size
        with self.assertRaises(ValueError):
            _make_l1_config(chunk_size=4, mtp_draft_steps=4)

    def test_conversion_spec_wires_all_three_features(self) -> None:
        torch.manual_seed(7)
        blk = TransformerBlockConfig(
            hidden_size=32,
            intermediate_size=64,
            num_layers=6,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=256,
        )
        teacher = VanillaCausalLM(vocab_size=48, block_cfg=blk)
        spec = ConversionSpec(
            chunk_sizes=(4,),
            converter_prefix_lengths=(4,),
            encoder_layers=(4,),
            decoder_layers=(2,),
            lora=LoRAConfig(enabled=False),
            freeze_coarse_backbone=False,
            grounded_l1_recgen=True,
            encoder_tap_layers=(1, 3),
            encoder_sliding_window=4,
            encoder_global_layers=(1, 3),
            mtp_draft_steps=3,
            mtp_hidden_dim=20,
        )
        model, _ = convert_from_toy_transformer(teacher, spec)
        self.assertIsInstance(model.converters[0], MultiTapContextConverter)
        self.assertIsInstance(model.mtp_drafter, RecGenMTPDrafter)
        self.assertEqual(model.config.encoder_tap_layers, (1, 3))
        self.assertEqual(model.config.encoders[-1].sliding_window, 4)
        self.assertEqual(model.config.encoders[-1].global_layer_indices, (1, 3))
        self.assertEqual(model.config.mtp_draft_steps, 3)

        ids = torch.randint(0, 48, (1, 24))
        model.eval()
        out = model(ids, labels=ids, return_states=True)
        assert out.top_cond is not None
        mtp_loss, metrics = model.compute_mtp_losses(out.token_hiddens, out.top_cond, ids, model.lm_head.weight)
        self.assertTrue(torch.isfinite(mtp_loss))
        self.assertIn("mtp_h0_loss", metrics)
        self.assertIn("mtp_boundary_loss", metrics)
        mtp_loss.backward()


class TestMultiTapEncoderPrefix(unittest.TestCase):
    def _run_multitap_checks(self, prefix_len: int, tap_layers: tuple[int, ...]) -> None:
        torch.manual_seed(101 + prefix_len)
        cfg = _make_l1_config(
            vocab_size=40,
            hidden_size=32,
            intermediate_size=64,
            chunk_size=4,
            prefix_len=prefix_len,
            enc_layers=4,
            dec_layers=2,
            encoder_tap_layers=tap_layers,
            grounded_l1_recgen=True,
        )
        model = RecGenModel(cfg).eval()
        self.assertIsInstance(model.converters[0], MultiTapContextConverter)
        self.assertEqual(model.converters[0].slots_per_tap, prefix_len // len(tap_layers))

        # Check calibrate_boundary_gains updates all tap norms
        cal = model.calibrate_boundary_gains(embed_rms=0.5, boundary_rms=2.5)
        self.assertAlmostEqual(cal["multitap_converter_norm_gain"], 2.5, places=6)
        for tn in model.converters[0].tap_norms:
            self.assertTrue(torch.allclose(tn.weight, torch.full_like(tn.weight, 2.5)))

        # 1. Strict causality check across all positions
        ids = torch.randint(0, cfg.vocab_size, (2, 16))
        with torch.no_grad():
            base_logits = model(ids).logits
            assert base_logits is not None
            for pos in range(1, ids.shape[1]):
                mod = ids.clone()
                mod[:, pos] = (mod[:, pos] + 1) % cfg.vocab_size
                mod_logits = model(mod).logits
                assert mod_logits is not None
                diff = (base_logits[:, :pos] - mod_logits[:, :pos]).abs().max().item()
                self.assertEqual(diff, 0.0, f"Future leak from pos={pos} into <{pos}: diff={diff}")

        # 2. Exact forward == score_stepwise parity (< 1e-5 FP32)
        with torch.no_grad():
            for prefix_toks in (0, 4, 6):
                step_logits_h, _ = model.score_stepwise(ids, prefix_len=prefix_toks, mode="hiergen")
                step_logits_r, _ = model.score_stepwise(ids, prefix_len=prefix_toks, mode="recgen")
                start = (prefix_toks // 4) * 4
                ref = base_logits[:, start:]
                err_h = (step_logits_h - ref).abs().max().item()
                err_r = (step_logits_r - ref).abs().max().item()
                self.assertLess(err_h, 1e-5, f"HierGen forward vs score_stepwise err={err_h}")
                self.assertLess(err_r, 1e-5, f"RecGen forward vs score_stepwise err={err_r}")

            # 3. Exact 0.0 HierGen <-> RecGen parity (grounded L=1)
            prompt = ids[:, :8]
            st_h = model.prefill(prompt, mode="hiergen")
            st_r = model.prefill(prompt, mode="recgen")
            assert st_h.last_top_taps is not None and st_r.last_top_taps is not None
            self.assertEqual(len(st_h.last_top_taps), len(tap_layers))
            for th, tr in zip(st_h.last_top_taps, st_r.last_top_taps):
                self.assertEqual((th - tr).abs().max().item(), 0.0)

            for _ in range(3):
                tok_h, log_h, _ = model.decode_meta_block_hiergen(st_h, temperature=0.0)
                tok_r, log_r, _ = model.decode_meta_block_recgen(st_r, temperature=0.0)
                self.assertTrue(torch.equal(tok_h, tok_r))
                assert log_h is not None and log_r is not None
                self.assertEqual((log_h - log_r).abs().max().item(), 0.0)

        # 4. Detached & full RecGen rollout forward+backward with multi-tap
        model.train()
        for detach_flag in (True, False):
            out = model(ids, labels=ids, use_recgen_rollout=True, detach_recgen_state=detach_flag)
            assert out.total_loss is not None
            self.assertTrue(torch.isfinite(out.total_loss))
            out.total_loss.backward()
            model.zero_grad()

    def test_multitap_k2_r2(self) -> None:
        self._run_multitap_checks(prefix_len=2, tap_layers=(1, 3))

    def test_multitap_k2_r4(self) -> None:
        self._run_multitap_checks(prefix_len=4, tap_layers=(1, 3))


class TestHybridSlidingWindowEncoder(unittest.TestCase):
    def test_hybrid_sw_parity_rope_and_exact_kv_bytes(self) -> None:
        torch.manual_seed(202)
        cfg = _make_l1_config(
            vocab_size=48,
            hidden_size=32,
            intermediate_size=64,
            num_heads=4,
            num_kv_heads=2,
            chunk_size=4,
            prefix_len=2,
            enc_layers=4,
            dec_layers=2,
            sliding_window=4,
            global_layer_indices=(1, 3),
            grounded_l1_recgen=True,
        )
        model = RecGenModel(cfg).eval()
        bsz = 2
        seq_len = 48  # 12 coarse blocks = 3x sliding window W=4
        ids = torch.randint(0, cfg.vocab_size, (bsz, seq_len))

        with torch.no_grad():
            full_logits = model(ids).logits
            assert full_logits is not None

            # 1. forward == score_stepwise from 0 (single-block steps across 3x window eviction)
            step0_logits, state0 = model.score_stepwise(ids, prefix_len=0, mode="recgen")
            self.assertLess((full_logits - step0_logits).abs().max().item(), 1e-5)

            # 2. forward == prefill (>W) + recgen stepwise
            prefill_len = 24  # 6 coarse blocks > W=4
            step_r_logits, state_r = model.score_stepwise(ids, prefix_len=prefill_len, mode="recgen")
            self.assertLess((full_logits[:, prefill_len:] - step_r_logits).abs().max().item(), 1e-5)

            # 3. forward == prefill (>W) + hiergen stepwise
            step_h_logits, state_h = model.score_stepwise(ids, prefix_len=prefill_len, mode="hiergen")
            self.assertLess((full_logits[:, prefill_len:] - step_h_logits).abs().max().item(), 1e-5)
            self.assertEqual((step_r_logits - step_h_logits).abs().max().item(), 0.0)

            # 4. Verify exact RoPE logical seq_len & bounded cached_len on every layer
            top_cache = state_r.kv_cache.encoder_caches[-1]
            assert top_cache is not None
            self.assertEqual(top_cache.seq_len, 12)
            for layer_idx, layer_kv in enumerate(top_cache.layers):
                self.assertEqual(layer_kv.seq_len, 12, f"Layer {layer_idx} lost logical RoPE offset")
                expected_cached = 12 if layer_idx in (1, 3) else 4
                self.assertEqual(layer_kv.cached_len, expected_cached)

            # 5. Exact KV bytes match theoretical_global_kv_bytes() to the byte!
            dtype_bytes = 4  # FP32
            expected_bytes = cfg.theoretical_global_kv_bytes(
                seq_len=seq_len, mode="recgen", batch_size=bsz, dtype_bytes=dtype_bytes
            )
            # Manual cross-check: 2 global layers * 12 + 2 sw layers * 4 = 32 positions total
            per_layer_pos = 2 * 2 * (32 // 4) * dtype_bytes  # 2(K,V) * 2 kv_heads * 8 head_dim * 4B
            self.assertEqual(expected_bytes, bsz * per_layer_pos * (2 * 12 + 2 * 4))
            self.assertEqual(state_r.kv_cache.global_kv_bytes(), expected_bytes)
            self.assertEqual(state0.kv_cache.global_kv_bytes(), expected_bytes)
            # Sliding-window layers must stay strictly O(W) allocated too!
            for sw_idx in (0, 2):
                self.assertEqual(
                    top_cache.layers[sw_idx].allocated_nbytes(),
                    bsz * per_layer_pos * 4,
                )

    def test_multitoken_continuation_and_inference_mode_eviction(self) -> None:
        torch.manual_seed(203)
        blk_cfg = TransformerBlockConfig(
            hidden_size=32,
            intermediate_size=64,
            num_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=256,
            sliding_window=4,
            global_layer_indices=(1, 3),
        )
        stack = CausalTransformerStack(blk_cfg).eval()
        x = torch.randn(2, 14, 32)

        with torch.inference_mode():
            full_out, _ = stack(x, use_cache=False)

            # Multi-token chunks across window boundaries: 6 -> +3 -> +1 -> +4 = 14
            cache = stack.create_cache()
            o1, cache = stack(x[:, :6], past_kv=cache, use_cache=True)
            o2, cache = stack(x[:, 6:9], past_kv=cache, use_cache=True)
            o3, cache = stack(x[:, 9:10], past_kv=cache, use_cache=True)
            o4, cache = stack(x[:, 10:14], past_kv=cache, use_cache=True)
            cat_out = torch.cat([o1, o2, o3, o4], dim=1)

            self.assertLess((full_out - cat_out).abs().max().item(), 1e-5)
            self.assertEqual(cache.seq_len, 14)
            self.assertEqual(cache.layers[0].cached_len, 4)
            self.assertEqual(cache.layers[1].cached_len, 14)

        # Truncation checks on LayerKVCache
        kv = LayerKVCache(window_size=4)
        k = torch.randn(1, 2, 3, 8)
        v = torch.randn(1, 2, 3, 8)
        with torch.no_grad():
            kv.update(k, v)
            kv.truncate(2)
            self.assertEqual(kv.seq_len, 2)
            self.assertEqual(kv.cached_len, 2)
            kv.update(torch.randn(1, 2, 4, 8), torch.randn(1, 2, 4, 8))
            self.assertEqual(kv.seq_len, 6)
            self.assertEqual(kv.cached_len, 4)
            with self.assertRaises(ValueError):
                kv.truncate(3)
            kv.truncate(0)
            self.assertEqual(kv.seq_len, 0)
            self.assertEqual(kv.cached_len, 0)


class _OracleMTPDrafter(RecGenMTPDrafter):
    """Test helper drafter that injects exact oracle target hidden states for 100% acceptance checks."""

    def __init__(self, base: RecGenMTPDrafter, target_hiddens_by_call: list[torch.Tensor]) -> None:
        super().__init__(
            dec_dim=base.dec_dim,
            top_dim=base.top_dim,
            chunk_size=base.chunk_size,
            draft_steps=base.draft_steps,
            hidden_dim=base.hidden_dim,
        )
        self._targets = target_hiddens_by_call
        self._idx = 0

    def draft_from_h0(self, h0: torch.Tensor, tok0_emb: torch.Tensor) -> torch.Tensor:
        tgt = self._targets[self._idx]
        self._idx += 1
        return tgt[:, 1 : 1 + self.num_h0_steps, :]

    def draft_from_boundary(
        self, z_top: torch.Tensor, overlap_emb: torch.Tensor | None = None
    ) -> torch.Tensor:
        tgt = self._targets[self._idx]
        self._idx += 1
        return tgt[:, : self.num_boundary_steps, :]


class TestLosslessMTPSpeculativeDecoding(unittest.TestCase):
    def _assert_greedy_exactness(
        self,
        *,
        w: int,
        early_token_layers: int,
        bsz: int,
        grounded: bool = True,
    ) -> None:
        torch.manual_seed(300 + w * 10 + early_token_layers + bsz)
        cfg = _make_l1_config(
            vocab_size=32,
            hidden_size=32,
            intermediate_size=64,
            chunk_size=4,
            prefix_len=2,
            enc_layers=2,
            dec_layers=2,
            decoder_overlap_tokens=w,
            early_token_layers=early_token_layers,
            grounded_l1_recgen=grounded,
            mtp_draft_steps=3,
            mtp_hidden_dim=24,
        )
        model = RecGenModel(cfg).eval()
        # Randomize MTP down_proj weights so drafts are non-trivial and exercise rejections/rollbacks
        assert model.mtp_drafter is not None
        with torch.no_grad():
            for head in list(model.mtp_drafter.h0_heads) + list(model.mtp_drafter.boundary_heads):
                head.down_proj.weight.normal_(mean=0.0, std=0.5)

        prompt = torch.randint(0, cfg.vocab_size, (bsz, 8))
        num_decode_blocks = 4

        # Reference baseline: standard decode_meta_block_recgen
        st_ref = model.prefill(prompt, mode="recgen")
        ref_tokens_list = []
        ref_logits_list = []
        ref_normed_hiddens_list = []
        with torch.no_grad():
            for _ in range(num_decode_blocks):
                tok, log, recon = model.decode_meta_block_recgen(st_ref, temperature=0.0)
                assert log is not None
                ref_tokens_list.append(tok)
                ref_logits_list.append(log)
                # Compute post-final_norm hidden states for oracle test below
                if recon is not None:
                    ref_normed_hiddens_list.append(model.final_norm(recon))
        ref_tokens = torch.cat(ref_tokens_list, dim=1)
        ref_logits = torch.cat(ref_logits_list, dim=1)

        # Test 1: Random untrained MTP weights for BOTH strategies
        for strategy in ("h0_mtp2", "boundary_mtp3"):
            st_mtp = model.prefill(prompt, mode="recgen")
            mtp_tokens_list = []
            mtp_logits_list = []
            with torch.no_grad():
                for _ in range(num_decode_blocks):
                    tok, log, _ = model.decode_meta_block_recgen_mtp(
                        st_mtp, temperature=0.0, strategy=strategy
                    )
                    assert log is not None
                    mtp_tokens_list.append(tok)
                    mtp_logits_list.append(log)
            mtp_tokens = torch.cat(mtp_tokens_list, dim=1)
            mtp_logits = torch.cat(mtp_logits_list, dim=1)
            self.assertTrue(
                torch.equal(mtp_tokens, ref_tokens),
                f"Greedy mismatch (random weights, strategy={strategy}, w={w}, early={early_token_layers}, bsz={bsz})",
            )
            self.assertLess((mtp_logits - ref_logits).abs().max().item(), 1e-5)
            self.assertGreater(st_mtp.mtp_drafted_tokens, 0)
            self.assertGreaterEqual(st_mtp.mtp_verify_passes, num_decode_blocks)

        # Test 2: Oracle-like weights -> 100% exactness AND 100% acceptance!
        # Use exact target normed hidden states captured from the reference RecGen rollout
        # (works identically for both grounded and ungrounded L=1 RecGen).
        oracle_blocks = ref_normed_hiddens_list
        self.assertEqual(len(oracle_blocks), num_decode_blocks)

        orig_drafter = model.mtp_drafter
        try:
            for strategy in ("h0_mtp2", "boundary_mtp3"):
                model.mtp_drafter = _OracleMTPDrafter(orig_drafter, oracle_blocks)
                st_oracle = model.prefill(prompt, mode="recgen")
                o_tokens_list = []
                o_logits_list = []
                with torch.no_grad():
                    for _ in range(num_decode_blocks):
                        tok, log, _ = model.decode_meta_block_recgen_mtp(
                            st_oracle, temperature=0.0, strategy=strategy
                        )
                        assert log is not None
                        o_tokens_list.append(tok)
                        o_logits_list.append(log)
                o_tokens = torch.cat(o_tokens_list, dim=1)
                o_logits = torch.cat(o_logits_list, dim=1)
                self.assertTrue(
                    torch.equal(o_tokens, ref_tokens),
                    f"Greedy mismatch (oracle weights, strategy={strategy}, w={w}, early={early_token_layers})",
                )
                self.assertLess((o_logits - ref_logits).abs().max().item(), 1e-5)
                expected_k = 2 if strategy == "h0_mtp2" else 3
                self.assertEqual(st_oracle.mtp_drafted_tokens, bsz * num_decode_blocks * expected_k)
                self.assertEqual(st_oracle.mtp_accepted_tokens, bsz * num_decode_blocks * expected_k)
                self.assertEqual(st_oracle.mtp_verify_passes, num_decode_blocks)
        finally:
            model.mtp_drafter = orig_drafter

        # Test 3: RecGenModel.generate(..., mtp_strategy=...) with non-divisible prompt
        nd_prompt = torch.randint(0, cfg.vocab_size, (bsz, 6))
        with torch.no_grad():
            gen_base, _ = model.generate(nd_prompt, max_new_tokens=14, mode="recgen", temperature=0.0)
            for strategy in ("h0_mtp2", "boundary_mtp3"):
                gen_mtp, st_g = model.generate(
                    nd_prompt, max_new_tokens=14, mode="recgen", temperature=0.0, mtp_strategy=strategy
                )
                self.assertTrue(torch.equal(gen_base, gen_mtp))
                self.assertGreater(st_g.mtp_drafted_tokens, 0)

    def test_greedy_exactness_w0_b1(self) -> None:
        self._assert_greedy_exactness(w=0, early_token_layers=0, bsz=1)

    def test_greedy_exactness_w1_early2_b1(self) -> None:
        self._assert_greedy_exactness(w=1, early_token_layers=2, bsz=1)

    def test_greedy_exactness_w1_early2_b2_ungrounded(self) -> None:
        self._assert_greedy_exactness(w=1, early_token_layers=2, bsz=2, grounded=False)

    def test_compute_mtp_losses_trains_high_acceptance(self) -> None:
        torch.manual_seed(404)
        cfg = _make_l1_config(
            vocab_size=16,
            hidden_size=32,
            intermediate_size=64,
            chunk_size=4,
            prefix_len=2,
            enc_layers=2,
            dec_layers=2,
            decoder_overlap_tokens=1,
            grounded_l1_recgen=True,
            mtp_draft_steps=3,
            mtp_hidden_dim=32,
        )
        model = RecGenModel(cfg)
        assert model.mtp_drafter is not None
        ids = torch.randint(0, cfg.vocab_size, (2, 16))

        opt = torch.optim.Adam(model.mtp_drafter.parameters(), lr=3e-2)
        model.eval()
        with torch.no_grad():
            out = model(ids, return_states=True)
        assert out.top_cond is not None

        initial_loss = None
        final_metrics: dict[str, float] = {}
        for _ in range(60):
            opt.zero_grad()
            loss, metrics = model.compute_mtp_losses(
                out.token_hiddens, out.top_cond, ids, model.lm_head.weight
            )
            if initial_loss is None:
                initial_loss = metrics["mtp_loss"]
            loss.backward()
            opt.step()
            final_metrics = metrics

        assert initial_loss is not None
        self.assertLess(final_metrics["mtp_loss"], initial_loss * 0.2)
        self.assertGreater(final_metrics["mtp_h0_acc"], 0.85)
        self.assertGreater(final_metrics["mtp_boundary_acc"], 0.85)

    def test_stochastic_exactness_kl_zero(self) -> None:
        """Verify Leviathan et al. (2023) speculative rejection sampling has exact KL = 0.0.

        Draws 4000 samples at temperature=1.0 on toy vocab=8 for BOTH `boundary_mtp3` and `h0_mtp2`
        with intentionally mismatched draft probabilities q != p, and verifies empirical distribution
        matches exact analytical target p within sampling noise (TV < 0.02, KL < 0.005).
        """
        torch.manual_seed(505)
        vocab_size = 8
        cfg = _make_l1_config(
            vocab_size=vocab_size,
            hidden_size=32,
            intermediate_size=64,
            num_heads=4,
            num_kv_heads=2,
            chunk_size=4,
            prefix_len=2,
            enc_layers=2,
            dec_layers=1,
            decoder_overlap_tokens=1,
            early_token_layers=1,
            grounded_l1_recgen=True,
            mtp_draft_steps=3,
            mtp_hidden_dim=24,
        )
        model = RecGenModel(cfg).eval()
        assert model.mtp_drafter is not None
        # Give lm_head non-trivial logit spread and drafter distinct weights so q != p (heavy rejection!)
        with torch.no_grad():
            model.lm_head.weight.mul_(2.0)
            for head in list(model.mtp_drafter.h0_heads) + list(model.mtp_drafter.boundary_heads):
                head.down_proj.weight.normal_(mean=0.0, std=1.2)

        prompt_1 = torch.tensor([[1, 3, 5, 7]], dtype=torch.long)

        # Compute exact analytical target distributions for positions 0 and 1:
        # p0(y0) and marginal p1(y1) = sum_{y0} p0(y0) * p1(y1 | y0)
        with torch.no_grad():
            all_y0_blocks = torch.zeros((vocab_size, 4), dtype=torch.long)
            all_y0_blocks[:, 0] = torch.arange(vocab_size)
            # Replicate state for all V possible y0 values to read exact p0 and p1(.|y0)
            st_rep = model.prefill(prompt_1.expand(vocab_size, -1), mode="recgen")
            _, exact_logits, _ = model.decode_meta_block_recgen(st_rep, forced_tokens=all_y0_blocks)
            assert exact_logits is not None
            p0_exact = _logits_to_probs(exact_logits[0, 0], temperature=1.0)  # (V,)
            p1_given_y0 = _logits_to_probs(exact_logits[:, 1], temperature=1.0)  # (V, V)
            p1_marginal_exact = (p0_exact.unsqueeze(1) * p1_given_y0).sum(dim=0)  # (V,)

        total_draws = 8000
        batch_draw = 400
        num_iters = total_draws // batch_draw
        prompt_batch = prompt_1.expand(batch_draw, -1)

        for strategy in ("h0_mtp2", "boundary_mtp3"):
            torch.manual_seed(12345 if strategy == "h0_mtp2" else 54321)
            counts_y0 = torch.zeros(vocab_size, dtype=torch.float64)
            counts_y1 = torch.zeros(vocab_size, dtype=torch.float64)
            with torch.no_grad():
                base_state = model.prefill(prompt_batch, mode="recgen")
                for _ in range(num_iters):
                    # Shallow-reset a fresh view of prefilled state so each batch draws from exact same block
                    st = copy.deepcopy(base_state)
                    toks, _, _ = model.decode_meta_block_recgen_mtp(
                        st, temperature=1.0, top_k=0, top_p=1.0, strategy=strategy
                    )
                    counts_y0 += torch.bincount(toks[:, 0], minlength=vocab_size).double()
                    counts_y1 += torch.bincount(toks[:, 1], minlength=vocab_size).double()

            for pos_name, emp_counts, p_true in (
                ("y0", counts_y0, p0_exact.double()),
                ("y1", counts_y1, p1_marginal_exact.double()),
            ):
                p_emp = emp_counts / emp_counts.sum()
                tv = 0.5 * (p_emp - p_true).abs().sum().item()
                # KL(p_emp || p_true)
                mask = p_emp > 0
                kl = (p_emp[mask] * torch.log(p_emp[mask] / p_true[mask].clamp(min=1e-12))).sum().item()
                self.assertLess(
                    tv, 0.02, f"{strategy} {pos_name}: TV={tv:.5f} >= 0.02 (p_emp={p_emp.tolist()}, p_true={p_true.tolist()})"
                )
                self.assertLess(
                    kl, 0.005, f"{strategy} {pos_name}: KL={kl:.6f} >= 0.005"
                )


if __name__ == "__main__":
    unittest.main()
