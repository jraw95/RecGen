"""Regression tests for Astra-8 P1 fixes, SwiGLU TokenEmbeddingAdapter, compiled T=1 joint-head loss, and compact GQA."""

from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from recgen.config import LoRAConfig, RecGenConfig, TransformerBlockConfig
from recgen.convert import ConversionSpec, convert_from_toy_transformer
from recgen.distill import (
    DistillConfig,
    MemoryWatchdog,
    RecGenDistillationTrainer,
    compute_boundary_matching_loss,
)
from recgen.eval_harness import bootstrap_paired_excess_nll, evaluate_paired_perplexity
from recgen.layers import CausalSelfAttention, RotaryEmbedding, TokenEmbeddingAdapter
from recgen.model import RecGenModel, VanillaCausalLM
from recgen.teacher_cache import (
    CachedTeacherBatchIterator,
    build_memmap_corpus,
    build_teacher_cache,
    compute_teacher_topk_and_tail,
)
from recgen.tiled_loss import tiled_linear_ce_bucket_kd, tiled_linear_dense_ce_kd


class _TinyTok:
    eos_token_id = 1
    name_or_path = "tiny"

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [2 + (ord(c) % 10) for c in text]


class TestAstra8P1AndUpgrades(unittest.TestCase):
    # ------------------------------------------------------------------
    # tiled_loss.py P1 #7, #8, #9 + P2 #2 + T=1 joint-head
    # ------------------------------------------------------------------
    def test_p1_7_large_logit_offset_ce_and_grad(self) -> None:
        h = torch.tensor([[1.0, 1.0]], dtype=torch.float32, requires_grad=True)
        w = torch.tensor([[1e8, 0.0], [0.0, 1e8]], dtype=torch.float32)
        targets = torch.tensor([0], dtype=torch.long)

        # Bucket kernel (CE only)
        h_b = h.detach().clone().requires_grad_(True)
        comb_b, ce_b, _ = tiled_linear_ce_bucket_kd(
            h_b, w, targets, ce_weight=1.0, kl_weight=0.0, temperature=1.0, tile_size=1
        )
        comb_b.backward()
        self.assertAlmostEqual(ce_b.item(), math.log(2.0), places=5)
        assert h_b.grad is not None
        # dL/dz = [-0.5, +0.5] => dL/dh = [-0.5e8, +0.5e8]
        self.assertAlmostEqual(h_b.grad[0, 0].item() / 1e8, -0.5, places=4)
        self.assertAlmostEqual(h_b.grad[0, 1].item() / 1e8, 0.5, places=4)

        # Dense kernel (CE only & CE+KL at T=1)
        h_d = h.detach().clone().requires_grad_(True)
        comb_d, ce_d, _ = tiled_linear_dense_ce_kd(
            h_d, w, targets, ce_weight=1.0, kl_weight=0.0, temperature=1.0, tile_size=1
        )
        comb_d.backward()
        self.assertAlmostEqual(ce_d.item(), math.log(2.0), places=5)
        assert h_d.grad is not None
        self.assertAlmostEqual(h_d.grad[0, 0].item() / 1e8, -0.5, places=4)
        self.assertAlmostEqual(h_d.grad[0, 1].item() / 1e8, 0.5, places=4)

        # teacher_cache topk + tail with [1e8, 1e8], K=1
        _, tk_lp, l_tail, _ = compute_teacher_topk_and_tail(
            torch.tensor([[1e8, 1e8]], dtype=torch.float32), top_k=1, temperature=1.0
        )
        self.assertAlmostEqual(float(tk_lp[0, 0].item()), -math.log(2.0), places=2)
        self.assertAlmostEqual(float(l_tail[0].item()), -math.log(2.0), places=5)

    def test_p1_8_zero_teacher_prob_no_nan_kl(self) -> None:
        w = torch.eye(2, dtype=torch.float32)
        targets = torch.tensor([0], dtype=torch.long)

        # Bucket KD with FP16 [0, -inf] teacher head logprobs
        tk_ids, tk_lp, l_tail, _ = compute_teacher_topk_and_tail(
            torch.tensor([[0.0, -70000.0]], dtype=torch.float32), top_k=2, temperature=1.0
        )
        h_b = torch.tensor([[1.0, 0.0]], dtype=torch.float32, requires_grad=True)
        comb_b, ce_b, kl_b = tiled_linear_ce_bucket_kd(
            h_b, w, targets, topk_ids=tk_ids, topk_logprobs=tk_lp, log_tail=l_tail,
            ce_weight=1.0, kl_weight=1.0, temperature=1.0, tile_size=1,
        )
        comb_b.backward()
        self.assertTrue(torch.isfinite(ce_b).item())
        self.assertTrue(torch.isfinite(kl_b).item())
        self.assertTrue(torch.isfinite(h_b.grad).all().item())

        # Dense KD with teacher-masked class [0, -inf]
        h_d = torch.tensor([[1.0, 0.0]], dtype=torch.float32, requires_grad=True)
        comb_d, ce_d, kl_d = tiled_linear_dense_ce_kd(
            h_d, w, targets, teacher_logits=torch.tensor([[0.0, float("-inf")]]),
            ce_weight=1.0, kl_weight=1.0, temperature=1.0, tile_size=1, compile_t1=False,
        )
        comb_d.backward()
        self.assertTrue(torch.isfinite(ce_d).item())
        self.assertTrue(torch.isfinite(kl_d).item())
        self.assertAlmostEqual(kl_d.item(), ce_d.item(), places=5)
        self.assertTrue(torch.isfinite(h_d.grad).all().item())

        # All -inf teacher row must raise ValueError
        with self.assertRaises(ValueError):
            tiled_linear_dense_ce_kd(
                h_d.detach(), w, targets,
                teacher_logits=torch.tensor([[float("-inf"), float("-inf")]]),
                ce_weight=0.0, kl_weight=1.0, temperature=1.0, tile_size=1,
            )

    def test_p1_9_mixed_zero_tail_and_positive_tail_no_nan_backward(self) -> None:
        w = torch.tensor([[102.0, 1.0], [100.0, 0.0]], dtype=torch.float32)
        tk_ids = torch.tensor([[0], [0]], dtype=torch.int32)
        tk_lp = torch.tensor([[0.0], [-math.log(2.0)]], dtype=torch.float32)
        l_tail = torch.tensor([float("-inf"), -math.log(2.0)], dtype=torch.float32)
        targets = torch.tensor([0, 0], dtype=torch.long)

        h1 = torch.eye(2, dtype=torch.float32, requires_grad=True)
        c1, _, _ = tiled_linear_ce_bucket_kd(
            h1, w, targets, topk_ids=tk_ids, topk_logprobs=tk_lp, log_tail=l_tail,
            ce_weight=0.0, kl_weight=1.0, temperature=1.0, tile_size=1,
        )
        c1.backward()

        h2 = torch.eye(2, dtype=torch.float32, requires_grad=True)
        c2, _, _ = tiled_linear_ce_bucket_kd(
            h2, w, targets, topk_ids=tk_ids, topk_logprobs=tk_lp, log_tail=l_tail,
            ce_weight=0.0, kl_weight=1.0, temperature=1.0, tile_size=2,
        )
        c2.backward()

        assert h1.grad is not None and h2.grad is not None
        self.assertTrue(torch.isfinite(h2.grad).all().item())
        self.assertLess((h1.grad - h2.grad).abs().max().item(), 1e-6)
        self.assertAlmostEqual(c1.item(), c2.item(), places=6)

    def test_p2_2_empty_batch_preserves_requires_grad(self) -> None:
        h = torch.empty((0, 8), dtype=torch.float32, requires_grad=True)
        w = torch.randn((16, 8), dtype=torch.float32)
        t = torch.empty((0,), dtype=torch.long)
        for fn in (tiled_linear_ce_bucket_kd, tiled_linear_dense_ce_kd):
            comb, ce, kl = fn(h, w, t)
            self.assertTrue(comb.requires_grad)
            self.assertFalse(ce.requires_grad)
            self.assertFalse(kl.requires_grad)
            comb.backward()
            self.assertIsNotNone(h.grad)

    def test_dense_t1_joint_head_and_kl_only_parity(self) -> None:
        torch.manual_seed(123)
        N, D, V = 11, 16, 43
        h = torch.randn(N, D)
        th = torch.randn(N, D)
        w = torch.randn(V, D) * 0.25
        targets = torch.randint(0, V, (N,))

        for ce_w, kl_w in ((1.0, 1.0), (0.0, 1.0)):
            h_ref = h.clone().requires_grad_(True)
            z_ref = F.linear(h_ref, w).float()
            tz_ref = F.linear(th, w).float()
            log_q = F.log_softmax(z_ref, dim=-1)
            log_p = F.log_softmax(tz_ref, dim=-1)
            p = log_p.exp()
            ce_ref = F.cross_entropy(z_ref, targets) if ce_w > 0 else torch.zeros(())
            kl_ref = (p * (log_p - log_q)).sum(dim=-1).mean()
            comb_ref = ce_w * ce_ref + kl_w * kl_ref
            comb_ref.backward()

            h_t = h.clone().requires_grad_(True)
            comb_t, ce_t, kl_t = tiled_linear_dense_ce_kd(
                h_t, w, targets, teacher_hiddens=th, teacher_lm_head_weight=w.clone(),
                ce_weight=ce_w, kl_weight=kl_w, temperature=1.0, tile_size=4,
                shared_head=True, compile_t1=False,
            )
            comb_t.backward()
            self.assertAlmostEqual(ce_t.item(), ce_ref.item(), places=5)
            self.assertAlmostEqual(kl_t.item(), kl_ref.item(), places=5)
            self.assertAlmostEqual(comb_t.item(), comb_ref.item(), places=5)
            assert h_ref.grad is not None and h_t.grad is not None
            self.assertLess((h_ref.grad - h_t.grad).abs().max().item(), 1e-5)

    # ------------------------------------------------------------------
    # teacher_cache.py P1 #1, #2, #3, #4, #5, #15
    # ------------------------------------------------------------------
    def test_p1_teacher_cache_safety_validation_seed_resume_and_vanilla_no_full_head(self) -> None:
        torch.manual_seed(404)
        tok = _TinyTok()
        vcfg = TransformerBlockConfig(
            hidden_size=16, intermediate_size=32, num_layers=2, num_attention_heads=2, num_key_value_heads=2
        )
        teacher = VanillaCausalLM(vocab_size=20, block_cfg=vcfg)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            wt = tmp_p / "wt.raw"
            wt.write_text((" = A =\n" + ("hello recgen world " * 20) + "\n") * 4, encoding="utf-8")
            cdir = tmp_p / "corpus"
            build_memmap_corpus(cdir, tok, seq_len=8, max_tokens=8 * 6, wikitext_path=wt, min_chars=10, deduplicate=False)
            src_before = (cdir / "input_ids.int32").read_bytes()

            # P1 #1: cache_dir == corpus_dir must fail and leave source untouched
            with self.assertRaises(ValueError):
                build_teacher_cache(cdir, cdir, teacher, top_k=4, batch_size=2, logit_tile_size=4, device="cpu", log_every=0)
            self.assertEqual((cdir / "input_ids.int32").read_bytes(), src_before)

            # P1 #3: negative batch_size or logit_tile_size must fail
            with self.assertRaises(ValueError):
                build_teacher_cache(cdir, tmp_p / "bad_b", teacher, top_k=4, batch_size=-1, logit_tile_size=4, device="cpu", log_every=0)
            with self.assertRaises(ValueError):
                build_teacher_cache(cdir, tmp_p / "bad_t", teacher, top_k=4, batch_size=2, logit_tile_size=-2, device="cpu", log_every=0)

            # P1 #15: VanillaCausalLM lm_head must NOT be called during tiled teacher cache build!
            head_calls: list[tuple[int, ...]] = []
            h_handle = teacher.lm_head.register_forward_hook(lambda _m, inp, _o: head_calls.append(tuple(inp[0].shape)))
            try:
                good_dir = tmp_p / "cache_ok"
                build_teacher_cache(
                    cdir, good_dir, teacher, top_k=4, temperature=1.0, batch_size=2,
                    logit_tile_size=4, boundary_layer_idx=1, meta_block_size=4, device="cpu", log_every=0,
                )
            finally:
                h_handle.remove()
            self.assertEqual(head_calls, [])

            # P1 #2: rebuilding into non-empty cache_dir must fail & preserve existing cache intact
            old_topk = (good_dir / "topk_ids.int32").read_bytes()
            with self.assertRaises(FileExistsError):
                build_teacher_cache(
                    cdir, good_dir, teacher, top_k=4, temperature=1.0, batch_size=2,
                    logit_tile_size=4, boundary_layer_idx=77, meta_block_size=4, device="cpu", log_every=0,
                )
            self.assertEqual((good_dir / "topk_ids.int32").read_bytes(), old_topk)

            # P1 #5: iterator state_dict restores seed even when constructed with a different seed
            it1 = CachedTeacherBatchIterator(good_dir, batch_size=2, shuffle=True, seed=1)
            _ = next(it1)
            saved_st = it1.state_dict()
            expected_next = next(it1).input_ids
            it2 = CachedTeacherBatchIterator(good_dir, batch_size=2, shuffle=True, seed=99)
            it2.load_state_dict(saved_st)
            resumed_next = next(it2).input_ids
            self.assertTrue(torch.equal(expected_next, resumed_next))
            with self.assertRaises(ValueError):
                it2.load_state_dict({"cursor": -1})

            # P1 #4: cached KD temperature mismatch rejected by RecGenDistillationTrainer
            student, _ = convert_from_toy_transformer(
                teacher, ConversionSpec(chunk_sizes=(4,), encoder_layers=(1,), decoder_layers=(1,), grounded_l1_recgen=True)
            )
            bad_dcfg = DistillConfig(max_steps=1, kl_temperature=2.0, ce_weight=1.0, kl_weight=1.0, boundary_weight=0.0)
            wd = MemoryWatchdog(min_start_ram_gib=0.05, min_runtime_ram_gib=0.05)
            trainer = RecGenDistillationTrainer(student, teacher=None, config=bad_dcfg, device="cpu", watchdog=wd)
            with self.assertRaises(ValueError):
                trainer.train(CachedTeacherBatchIterator(good_dir, batch_size=2, shuffle=False))

            # P1 #4: boundary shape mismatch rejected
            with self.assertRaises(ValueError):
                compute_boundary_matching_loss(torch.randn(1, 2, 16), torch.randn(1, 1, 16))

            # P1 #3: reader rejects schema_version=999 and trailing byte
            bad_ver = tmp_p / "bad_ver"
            bad_ver.mkdir()
            for f in good_dir.iterdir():
                (bad_ver / f.name).write_bytes(f.read_bytes())
            meta = json.loads((bad_ver / "cache_meta.json").read_text())
            meta["schema_version"] = 999
            (bad_ver / "cache_meta.json").write_text(json.dumps(meta))
            with self.assertRaises(ValueError):
                CachedTeacherBatchIterator(bad_ver, batch_size=2)

            bad_len = tmp_p / "bad_len"
            bad_len.mkdir()
            for f in good_dir.iterdir():
                (bad_len / f.name).write_bytes(f.read_bytes())
            with (bad_len / "input_ids.int32").open("ab") as fh:
                fh.write(b"\x00")
            with self.assertRaises(ValueError):
                CachedTeacherBatchIterator(bad_len, batch_size=2)

    # ------------------------------------------------------------------
    # model.py P1 #11, #12
    # ------------------------------------------------------------------
    def test_p1_11_fp16_ce_no_overflow(self) -> None:
        torch.manual_seed(11)
        cfg = RecGenConfig.toy(vocab_size=16, hidden_size=16, intermediate_size=32, chunk_sizes=(4,))
        model = RecGenModel(cfg).half().eval()
        with torch.no_grad():
            model.lm_head.weight.zero_()
        ids = torch.zeros((3500, 8), dtype=torch.long)
        with torch.no_grad():
            out = model(ids, labels=ids, return_states=False)
        assert out.ce_loss is not None
        self.assertTrue(torch.isfinite(out.ce_loss).item())
        self.assertAlmostEqual(out.ce_loss.item(), math.log(16.0), places=3)

    def test_p1_12_continue_generate_preserves_mixed_eos_finished_rows(self) -> None:
        torch.manual_seed(18)
        cfg = RecGenConfig.toy(vocab_size=16, hidden_size=24, intermediate_size=48, chunk_sizes=(4,))
        cfg.grounded_l1_recgen = True
        model = RecGenModel(cfg).eval()
        prompts = torch.tensor([[0, 1, 2, 3], [7, 6, 5, 4]], dtype=torch.long)

        # Force deterministic EOS=0 on row 0 step 1 and non-EOS on row 1
        full_ids, _ = model.generate(prompts, max_new_tokens=5, mode="recgen", temperature=0.0, eos_token_id=0)
        part1, st = model.generate(prompts, max_new_tokens=1, mode="recgen", temperature=0.0, eos_token_id=0)
        part2, st = model.continue_generate(st, max_new_tokens=4, temperature=0.0, eos_token_id=0)
        resumed = torch.cat([part1, part2], dim=1)
        self.assertTrue(torch.equal(full_ids, resumed))
        # Once all rows finished, continuing again emits 0 tokens
        if st.finished_mask is not None and st.finished_mask.all():
            extra, _ = model.continue_generate(st, max_new_tokens=4, temperature=0.0, eos_token_id=0)
            self.assertEqual(extra.shape[1], 0)

    # ------------------------------------------------------------------
    # eval_harness.py P1 #13
    # ------------------------------------------------------------------
    def test_p1_13_bootstrap_rejects_mismatched_target_positions(self) -> None:
        torch.manual_seed(13)
        vcfg = TransformerBlockConfig(
            hidden_size=16, intermediate_size=32, num_layers=1, num_attention_heads=2, num_key_value_heads=2
        )
        model = VanillaCausalLM(vocab_size=32, block_cfg=vcfg).eval()
        ids = torch.randint(0, 32, (1, 8))
        e1 = evaluate_paired_perplexity(model, ids, mode="vanilla", window_size=8, prefix_tokens=4)
        e2 = evaluate_paired_perplexity(model, ids, mode="vanilla", window_size=7, prefix_tokens=3)
        self.assertEqual(e1["window_counts"], [4])
        self.assertEqual(e2["window_counts"], [4])
        with self.assertRaises(ValueError):
            bootstrap_paired_excess_nll(e1, e2)

    # ------------------------------------------------------------------
    # SwiGLU residual TokenEmbeddingAdapter + compact GQA
    # ------------------------------------------------------------------
    def test_swiglu_residual_token_adapter_nests_linear_and_trains(self) -> None:
        torch.manual_seed(99)
        dim = 64
        lin = TokenEmbeddingAdapter(dim, adapter_type="linear")
        swi = TokenEmbeddingAdapter(dim, adapter_type="swiglu_residual")
        # Exact +3*D*(D/2) parameter count
        lin_params = sum(p.numel() for p in lin.parameters())
        swi_params = sum(p.numel() for p in swi.parameters())
        self.assertEqual(swi_params - lin_params, 3 * dim * (dim // 2))

        # Calibrated boundary gain = 35.0: step-0 outputs must match linear identically!
        with torch.no_grad():
            lin.norm.weight.fill_(35.0)
            swi.norm.weight.fill_(35.0)
        x = torch.randn(2, 5, dim) * 0.03
        self.assertLess((lin(x) - swi(x)).abs().max().item(), 1e-6)

        # Backward flows non-zero gradients into down_proj, and after one step into gate_proj & up_proj
        y = swi(x)
        y.pow(2).mean().backward()
        assert swi.down_proj is not None and swi.down_proj.weight.grad is not None
        self.assertGreater(swi.down_proj.weight.grad.abs().sum().item(), 0.0)
        with torch.no_grad():
            swi.down_proj.weight.add_(0.01)
        swi.zero_grad(set_to_none=True)
        swi(x).pow(2).mean().backward()
        assert swi.gate_proj is not None and swi.gate_proj.weight.grad is not None
        assert swi.up_proj is not None and swi.up_proj.weight.grad is not None
        self.assertGreater(swi.gate_proj.weight.grad.abs().sum().item(), 0.0)
        self.assertGreater(swi.up_proj.weight.grad.abs().sum().item(), 0.0)

        # Config round-trip through RecGenModel
        cfg = RecGenConfig.toy(vocab_size=32, hidden_size=32, intermediate_size=64, chunk_sizes=(4,))
        cfg.use_token_adapter = True
        cfg.token_adapter_type = "swiglu_residual"
        cfg2 = RecGenConfig.from_dict(cfg.to_dict())
        self.assertEqual(cfg2.token_adapter_type, "swiglu_residual")
        m = RecGenModel(cfg2)
        self.assertIsInstance(m.dec_token_adapter, TokenEmbeddingAdapter)
        self.assertEqual(m.dec_token_adapter.adapter_type, "swiglu_residual")

    def test_compact_gqa_matches_repeat_kv_exact(self) -> None:
        torch.manual_seed(55)
        bcfg = TransformerBlockConfig(
            hidden_size=32, intermediate_size=64, num_layers=1, num_attention_heads=8, num_key_value_heads=2, qk_norm=True
        )
        attn = CausalSelfAttention(bcfg).eval()
        rope = RotaryEmbedding(bcfg.rotary_dim, max_position_embeddings=128)
        x_pre = torch.randn(2, 6, 32)
        x_cont = torch.randn(2, 3, 32)
        x_dec = torch.randn(2, 1, 32)

        from recgen.cache import LayerKVCache
        kv = LayerKVCache()
        with torch.no_grad():
            y1 = attn(x_pre, rope=rope, layer_cache=kv, use_cache=True)
            y2 = attn(x_cont, rope=rope, layer_cache=kv, use_cache=True)
            y3 = attn(x_dec, rope=rope, layer_cache=kv, use_cache=True)
            y_full = attn(torch.cat([x_pre, x_cont, x_dec], dim=1), rope=rope, use_cache=False)

        self.assertLess((torch.cat([y1, y2, y3], dim=1) - y_full).abs().max().item(), 1e-5)


if __name__ == "__main__":
    unittest.main()
