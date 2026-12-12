"""CPU unit tests for Round-1 silent quality fixes and P0 training/eval turbo upgrades."""
from __future__ import annotations

import contextlib
import io
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from transformers import Qwen3Config, Qwen3ForCausalLM

from recgen.layers import (
    FrozenFP8Linear,
    LoRALinear,
    PackedLoRA,
    _band_mask,
    _continuation_attention,
    _frozen_mm_bwd,
    _frozen_mm_fwd,
    freeze_fp8_linears,
)
from recgen.muon import HybridMuon, muon_update_scale, orthogonalize
from recgen.teacher_cache import TeacherCacheReader, build_teacher_cache
from recgen.tiled_loss import (
    _IndexedLogits,
    _cce_bucket_kd,
    _cce_tail_ratio,
    _divergence,
    tiled_linear_ce_bucket_kd,
    tiled_linear_dense_ce_kd,
)
from scripts.colab import train_qwen3_colab as train


def _tiny_teacher() -> Qwen3ForCausalLM:
    return (
        Qwen3ForCausalLM(
            Qwen3Config(
                vocab_size=97,
                hidden_size=32,
                intermediate_size=48,
                num_hidden_layers=8,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=8,
            )
        )
        .eval()
        .requires_grad_(False)
    )


def _wsd_args(*extra: str):
    return train.parse_args(
        [
            "--device", "cpu",
            "--curriculum-mode", "wsd_12_48_40",
            "--lora-rank", "4",
            "--lora-alpha", "8",
            "--p1b-mid-lora-rank", "4",
            "--p1b-mid-lora-alpha", "8",
            "--num-local-dec-layers", "4",
            "--early-token-layers", "1",
            "--encoder-tap-layers", "0,1,2,3",
            "--converter-prefix-len", "4",
            "--tap-loss-weights", "0.15,0.2,0.25,0.4",
            "--tap-jl-dim", "13",
            "--pack-projections",
            "--optimizer-mode", "hybrid_muon",
            "--total-steps", "8",
            "--grad-accum", "1",
            "--batch-size", "2",
            "--seq-len", "16",
            "--stage2-seq-len", "0",
            "--onpolicy-frac", "0",
            "--loss-tile-size", "11",
            "--no-log-samples",
            "--kd-divergence", "skew_jsd",
            "--kl-difficulty-weight",
            *extra,
        ]
    )


class TestFrozenFP8LosslessAndRowwise(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(101)

    def test_lossless_cpu_bf16_master_across_merge_and_export(self):
        # Standalone BF16 linear wrapped in LoRALinear -> freeze_fp8 -> merge_to_linear == exact BF16!
        base = nn.Linear(32, 48, bias=True, dtype=torch.bfloat16)
        orig_w = base.weight.detach().clone()
        orig_b = base.bias.detach().clone()

        lora = LoRALinear(base, rank=4, alpha=8.0, freeze_base=True)
        lora.base = FrozenFP8Linear(lora.base, rowwise=True)

        # Master copy stays on CPU in BF16 and NEVER enters state_dict().
        self.assertIsNotNone(lora.base._master_weight_cpu)
        self.assertEqual(lora.base._master_weight_cpu.device.type, "cpu")
        self.assertEqual(lora.base._master_weight_cpu.dtype, torch.bfloat16)
        sd_keys = set(lora.base.state_dict().keys())
        self.assertEqual(sd_keys, {"weight_fp8", "scale", "bias"})
        self.assertNotIn("weight_fp8_t", sd_keys)

        # With zero lora_b, merge_to_linear must recover the original BF16 weight with max_diff == 0.0!
        merged_zero = lora.merge_to_linear()
        self.assertEqual((merged_zero.weight.detach() - orig_w).abs().max().item(), 0.0)
        self.assertEqual((merged_zero.bias.detach() - orig_b).abs().max().item(), 0.0)

        # With non-zero LoRA delta, merge_to_linear must match exact BF16 base + delta (max_diff == 0.0).
        with torch.no_grad():
            lora.lora_b.normal_(std=0.05)
        expected_merged = (orig_w.float() + (lora.lora_b.float() @ lora.lora_a.float()) * lora.scaling).bfloat16()
        merged_nz = lora.merge_to_linear()
        self.assertEqual((merged_nz.weight.detach() - expected_merged).abs().max().item(), 0.0)

        # Full student model (with PackedLoRA + standalone FrozenFP8Linear) in BF16:
        # export_merged_bf16_state_dict before vs after freeze_fp8_linears must have max_diff == 0.0!
        t = _tiny_teacher().bfloat16()
        model, _ = train.convert_student(t, _wsd_args("--no-pack-projections"))
        model.bfloat16()
        with torch.no_grad():
            for name, p in model.named_parameters():
                if name.endswith("lora_b"):
                    p.normal_(std=0.02)
        before = train.export_merged_bf16_state_dict(model, strip_embeddings=False)
        model.enable_packed_projections()
        n_frozen = freeze_fp8_linears(model, rowwise=True)
        self.assertGreater(n_frozen, 0)
        attn = model.encoders[0].layers[0].self_attn
        self.assertIsInstance(attn.qkv_proj, PackedLoRA)
        self.assertIsInstance(attn.qkv_proj.base, FrozenFP8Linear)
        self.assertEqual(attn.qkv_proj.base.row_scale.shape, (attn.qkv_proj.out_features, 1))

        after = train.export_merged_bf16_state_dict(model, strip_embeddings=False)
        self.assertEqual(before.keys(), after.keys())
        self.assertFalse(any(k.endswith(("weight_fp8", "weight_fp8_t", ".scale", "_master_weight_cpu")) for k in after))
        for k in before:
            max_diff = (before[k].float() - after[k].float()).abs().max().item()
            self.assertEqual(max_diff, 0.0, f"BF16 export drift on {k}: {max_diff}")

        # PackedLoRA.merge_to_linear() must also match the exact BF16 packed master + adapters.
        merged_qkv = attn.qkv_proj.merge_to_linear()
        expected_qkv = torch.cat(
            [
                before["encoders.0.layers.0.self_attn.q_proj.weight"],
                before["encoders.0.layers.0.self_attn.k_proj.weight"],
                before["encoders.0.layers.0.self_attn.v_proj.weight"],
            ],
            dim=0,
        )
        self.assertEqual((merged_qkv.weight.detach() - expected_qkv).abs().max().item(), 0.0)

    def test_rowwise_fp8_accuracy_beats_tensorwise_and_zero_copy_backward(self):
        # Construct heterogeneous row scales (mimicking real LLM MLP/attention channel outliers).
        lin = nn.Linear(64, 48, bias=False, dtype=torch.bfloat16)
        with torch.no_grad():
            lin.weight.normal_(std=0.02)
            lin.weight[0] *= 50000.0  # Outlier channel pushes rows 1..47 into E4M3 subnormal/underflow under tensorwise!
        fp8_row = FrozenFP8Linear(lin, rowwise=True)
        fp8_ten = FrozenFP8Linear(lin, rowwise=False)
        self.assertEqual(fp8_row.scale.shape, (48, 1))
        self.assertEqual(fp8_ten.scale.shape, ())
        self.assertTrue(fp8_row.weight_fp8_t.is_contiguous())
        self.assertTrue(torch.equal(fp8_row.weight_fp8_t, fp8_row.weight_fp8.t()))

        x = torch.randn(4, 16, 64, dtype=torch.bfloat16, requires_grad=True)
        ref = F.linear(x, lin.weight)
        y_row = fp8_row(x)
        y_ten = fp8_ten(x)
        # On the 47 non-outlier output channels, rowwise FP8 avoids underflow/mantissa wipeout completely!
        err_row_nonoutlier = (y_row[..., 1:].float() - ref[..., 1:].float()).pow(2).mean().item()
        err_ten_nonoutlier = (y_ten[..., 1:].float() - ref[..., 1:].float()).pow(2).mean().item()
        self.assertLess(err_row_nonoutlier, err_ten_nonoutlier * 0.05)
        cos_row = F.cosine_similarity(fp8_row.weight[1:].float(), lin.weight[1:].float(), dim=-1).mean().item()
        cos_ten = F.cosine_similarity(fp8_ten.weight[1:].float(), lin.weight[1:].float(), dim=-1).mean().item()
        self.assertGreater(cos_row, 0.999)
        self.assertLess(1.0 - cos_row, (1.0 - cos_ten) * 0.05)

        # Forward/backward exact parity against dequantized weight for BOTH rowwise and tensorwise.
        lin_f32 = nn.Linear(64, 48, bias=False, dtype=torch.float32)
        for mod in (FrozenFP8Linear(lin_f32, rowwise=True), FrozenFP8Linear(lin_f32, rowwise=False)):
            x_t = x.detach().float().requires_grad_(True)
            out = mod(x_t)
            ref_deq = F.linear(x_t, mod.weight)
            torch.testing.assert_close(out, ref_deq, atol=1e-5, rtol=1e-5)
            g = torch.randn_like(out)
            dx_actual = torch.autograd.grad(out, x_t, g)[0]
            dx_ref = torch.autograd.grad(ref_deq, x_t, g)[0]
            torch.testing.assert_close(dx_actual, dx_ref, atol=1e-5, rtol=1e-5)
        for mod in (fp8_row, fp8_ten):
            x_b = x.detach().requires_grad_(True)
            out = mod(x_b)
            ref_deq = F.linear(x_b, mod.weight)
            torch.testing.assert_close(out, ref_deq, atol=0.0, rtol=0.0)

        # Legacy tensorwise FP8 state_dict reloads cleanly into a rowwise FrozenFP8Linear.
        reloaded = FrozenFP8Linear(nn.Linear(64, 48, bias=False, dtype=torch.bfloat16), rowwise=True)
        reloaded.load_state_dict(fp8_ten.state_dict(), strict=True)
        self.assertFalse(reloaded.rowwise)
        self.assertIsNone(reloaded._master_weight_cpu)
        torch.testing.assert_close(reloaded(x.detach()), fp8_ten(x.detach()))

    def test_scaled_mm_hopper_dispatch_uses_fast_accum_and_col_major_view(self):
        lin = nn.Linear(32, 48, bias=False, dtype=torch.bfloat16)
        fp8 = FrozenFP8Linear(lin, rowwise=True)
        calls = []

        def fake_scaled_mm(a, b, scale_a, scale_b, out_dtype=None, use_fast_accum=False):
            calls.append(
                dict(
                    a_shape=tuple(a.shape),
                    b_shape=tuple(b.shape),
                    b_stride=b.stride(),
                    b_ptr=b.data_ptr(),
                    sa_shape=tuple(scale_a.shape),
                    sb_shape=tuple(scale_b.shape),
                    use_fast_accum=use_fast_accum,
                )
            )
            return torch.zeros((a.size(0), b.size(1)), dtype=out_dtype)

        x = torch.randn(16, 32, dtype=torch.bfloat16)
        g = torch.randn(16, 48, dtype=torch.bfloat16)
        with (
            patch("recgen.layers._can_use_scaled_mm", return_value=True),
            patch("recgen.layers._scaled_mm_supports_fast_accum", return_value=True),
            patch("torch._scaled_mm", side_effect=fake_scaled_mm),
        ):
            _frozen_mm_fwd(x, fp8.weight_fp8, fp8.scale)
            _frozen_mm_bwd(g, fp8.weight_fp8_t, fp8.scale)

        self.assertEqual(len(calls), 2)
        fwd_call, bwd_call = calls
        self.assertTrue(fwd_call["use_fast_accum"])
        self.assertEqual(fwd_call["sa_shape"], (16, 1))
        self.assertEqual(fwd_call["sb_shape"], (1, 48))
        self.assertEqual(fwd_call["b_ptr"], fp8.weight_fp8.data_ptr())
        self.assertEqual(fwd_call["b_stride"], (1, 32))

        self.assertTrue(bwd_call["use_fast_accum"])
        self.assertEqual(bwd_call["sa_shape"], (16, 1))
        self.assertEqual(bwd_call["sb_shape"], (1, 32))
        # Backward must alias pre-stored weight_fp8_t with ZERO copy!
        self.assertEqual(bwd_call["b_ptr"], fp8.weight_fp8_t.data_ptr())
        self.assertEqual(bwd_call["b_stride"], (1, 48))


class TestSkewJSDFisherNormalization(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(202)

    def test_fisher_curvature_parity_across_betas(self):
        # Near q = p + eps, Fisher-normalized skew_jsd value and gradient norm must match forward_kl
        # across beta = 0.25, 0.5, 0.75 (no 4x-30x collapse!).
        logits_p = torch.randn(16, 32)
        eps = torch.randn_like(logits_p) * 0.02
        logits_q_kl = (logits_p + eps).detach().requires_grad_(True)
        log_p = F.log_softmax(logits_p, dim=-1)
        log_q_kl = F.log_softmax(logits_q_kl, dim=-1)
        kl_val, _, _ = _divergence(log_p, log_q_kl, "forward_kl", 0.5)
        kl_grad = torch.autograd.grad(kl_val.mean(), logits_q_kl)[0]

        for beta in (0.25, 0.5, 0.75):
            logits_q = (logits_p + eps).detach().requires_grad_(True)
            log_q = F.log_softmax(logits_q, dim=-1)
            jsd_val, _, _ = _divergence(log_p, log_q, "skew_jsd", beta)
            jsd_grad = torch.autograd.grad(jsd_val.mean(), logits_q)[0]
            val_ratio = (jsd_val.mean() / kl_val.mean()).item()
            grad_ratio = (jsd_grad.norm() / kl_grad.norm()).item()
            self.assertAlmostEqual(val_ratio, 1.0, delta=0.05, msg=f"beta={beta} val_ratio={val_ratio}")
            self.assertAlmostEqual(grad_ratio, 1.0, delta=0.05, msg=f"beta={beta} grad_ratio={grad_ratio}")

    def test_normalized_skew_jsd_exact_match_dense_bucket_and_small_tail_cce(self):
        h = torch.randn(10, 8, requires_grad=True)
        w = (torch.randn(24, 8) * 0.3).requires_grad_()
        labels = torch.randint(24, (10,))
        t_logits = torch.randn(10, 24)

        def dense_ref(h_in, w_in, p_b, q_b, temp, beta):
            z = h_in @ w_in.T
            mix = beta * p_b + (1.0 - beta) * q_b
            jsd = (
                beta * torch.where(p_b > 0, p_b * (p_b / mix).log(), 0.0)
                + (1.0 - beta) * torch.where(q_b > 0, q_b * (q_b / mix).log(), 0.0)
            ).sum(-1) / (beta * (1.0 - beta))
            return (F.cross_entropy(z, labels, reduction="none") + 0.5 * (temp ** 2) * jsd).mean()

        def linear_ce(x, weight, y, *, return_lse, **kwargs):
            logits = x @ weight.T
            return F.cross_entropy(logits, y, reduction="none"), logits.logsumexp(-1)

        for beta in (0.25, 0.5, 0.75):
            # Dense & bucket exact match
            for temp in (1.0, 1.5):
                z = h @ w.T
                p_dense = (t_logits / temp).softmax(-1)
                q_dense = (z / temp).softmax(-1)
                ref_dense = dense_ref(h, w, p_dense, q_dense, temp, beta)
                act_dense = tiled_linear_dense_ce_kd(
                    h, w, labels, teacher_logits=t_logits,
                    ce_weight=1.0, kl_weight=0.5, temperature=temp, tile_size=4,
                    kd_divergence="skew_jsd", jsd_beta=beta,
                )
                torch.testing.assert_close(act_dense[0], ref_dense, atol=1e-5, rtol=1e-5)
                for g_a, g_e in zip(torch.autograd.grad(act_dense[0], (h, w)), torch.autograd.grad(ref_dense, (h, w))):
                    torch.testing.assert_close(g_a, g_e, atol=1e-5, rtol=1e-5)

            # Small-tail CCE test: force q_tail ~ 2e-5 (< 1e-4!) and verify analytical ratio matches dense < 1e-4!
            h_peaked = torch.zeros(4, 8)
            h_peaked[:, 0] = 1.0
            h_peaked.requires_grad_(True)
            w_peaked = torch.zeros(24, 8)
            w_peaked[:5, 0] = 10.5  # puts ~99.996% probability mass in top-5, leaving q_tail ~ 4e-5 in (1e-5, 1e-4)!
            w_peaked[5:, 0] = -1.0
            w_peaked += torch.randn_like(w_peaked) * 0.05
            w_peaked.requires_grad_(True)
            ids = torch.arange(5).unsqueeze(0).expand(4, 5)
            t_small = torch.randn(4, 24)
            t_small[:, :5] += 8.0
            p_full = t_small.softmax(-1)
            p_head = p_full.gather(1, ids)
            p_tail = (1.0 - p_head.sum(-1, keepdim=True)).clamp_min(1e-12)
            p_b = torch.cat((p_head, p_tail), dim=-1)

            z_p = h_peaked @ w_peaked.T
            q_full = z_p.softmax(-1)
            q_head = q_full.gather(1, ids)
            q_tail = (1.0 - q_head.sum(-1, keepdim=True)).clamp_min(1e-12)
            self.assertLess(q_tail.max().item(), 1e-4)
            q_b = torch.cat((q_head, q_tail), dim=-1)
            mix = beta * p_b + (1.0 - beta) * q_b
            jsd_ref = (
                beta * p_b * (p_b / mix).log() + (1.0 - beta) * q_b * (q_b / mix).log()
            ).sum(-1) / (beta * (1.0 - beta))
            ref_loss = (F.cross_entropy(z_p, labels[:4], reduction="none") + 0.5 * jsd_ref).mean()
            ref_grads = torch.autograd.grad(ref_loss, (h_peaked, w_peaked))

            # Verify analytical _cce_tail_ratio directly against exact score_tail / q_tail.
            log_p_t = p_tail.squeeze(-1).log()
            log_q_t = q_tail.squeeze(-1).log()
            _, _, sc = _divergence(p_b.log(), q_b.log(), "skew_jsd", beta)
            exact_ratio = sc[:, -1] / q_tail.squeeze(-1)
            analytic_ratio = _cce_tail_ratio(log_p_t, log_q_t, sc[:, -1], "skew_jsd", beta)
            torch.testing.assert_close(analytic_ratio, exact_ratio, atol=1e-5, rtol=1e-5)
            # Also verify zero-teacher-tail (log_p_tail = -inf) produces exact finite -log(1-beta)/beta!
            zero_p_ratio = _cce_tail_ratio(torch.full_like(log_q_t, -torch.inf), log_q_t, sc[:, -1], "skew_jsd", beta)
            torch.testing.assert_close(zero_p_ratio, torch.full_like(log_q_t, -math.log1p(-beta) / beta))

            # Run _cce_bucket_kd through the analytical CCE path (NOT tiled fallback!) on q_tail ~ 2e-5 < 1e-4.
            with patch("recgen.tiled_loss.tiled_linear_ce_bucket_kd", side_effect=AssertionError("must use analytical CCE path")):
                cce_res = _cce_bucket_kd(
                    h_peaked, w_peaked, labels[:4], ids, p_head.log(), p_tail.squeeze(-1).log(),
                    1.0, 0.5, 4, linear_ce, "skew_jsd", beta, None, False, None,
                )
            torch.testing.assert_close(cce_res[0], ref_loss, atol=1e-4, rtol=1e-4)
            for g_a, g_e in zip(torch.autograd.grad(cce_res[0], (h_peaked, w_peaked)), ref_grads):
                torch.testing.assert_close(g_a, g_e, atol=1e-4, rtol=1e-4)


class TestMuonSpectralMuPAndTelemetry(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(303)

    def test_spectral_mup_chunker_scale_and_batched_ns_equivalence(self):
        # Exact analytical scale on 3072 x 12288 chunker shape:
        # Spectral-uP = sqrt(3072 / 12288) = 0.5 vs Moonlight = 0.2 * sqrt(12288) = 22.17 (44.3x fix!).
        chunker_group = {"name": "bridges_enc", "muon": True, "scaling_mode": "spectral_mup"}
        moon_group = {"name": "bridges_enc", "muon": True, "scaling_mode": "moonlight"}
        s_mup = muon_update_scale((3072, 12288), chunker_group)
        s_moon = muon_update_scale((3072, 12288), moon_group)
        self.assertAlmostEqual(s_mup, 0.5, places=6)
        self.assertGreater(s_moon / s_mup, 44.0)

        # Actual step spectral norm on 1:4 rectangular chunker (128 x 512) matches lr * 0.5!
        p_mup = nn.Parameter(torch.randn(128, 512) * 0.02)
        p_moon = nn.Parameter(p_mup.detach().clone())
        grad = torch.randn_like(p_mup)
        p_mup.grad = grad.clone()
        p_moon.grad = grad.clone()

        lr = 0.015
        dummy1 = nn.Parameter(torch.zeros(1))
        dummy2 = nn.Parameter(torch.zeros(1))
        opt_mup = HybridMuon(
            torch.optim.AdamW([dummy1], lr=1e-4),
            [dict(name="bridges_enc", params=[p_mup], lr=lr, weight_decay=0.0, muon=True)],
            scaling_mode="spectral_mup",
        )
        opt_moon = HybridMuon(
            torch.optim.AdamW([dummy2], lr=1e-4),
            [dict(name="bridges_enc", params=[p_moon], lr=lr, weight_decay=0.0, muon=True)],
            scaling_mode="moonlight",
        )
        w0 = p_mup.detach().clone()
        opt_mup.step()
        opt_moon.step()
        spec_mup = torch.linalg.matrix_norm(p_mup.detach() - w0, ord=2).item()
        spec_moon = torch.linalg.matrix_norm(p_moon.detach() - w0, ord=2).item()
        # NS_5 singular values lie near ~0.85..1.15, so spectral norm ~ lr * 0.5 ~= 0.0075 (vs ~0.068 moonlight).
        self.assertAlmostEqual(spec_mup, lr * 0.5, delta=lr * 0.15)
        self.assertLess(spec_mup, spec_moon * 0.15)

        # Batched 3D orthogonalize exact equivalence vs serial 2D orthogonalize.
        mats = [torch.randn(16, 48) for _ in range(5)]
        batched_out = orthogonalize(torch.stack(mats, dim=0), steps=5)
        serial_out = torch.stack([orthogonalize(m, steps=5) for m in mats], dim=0)
        torch.testing.assert_close(batched_out, serial_out, atol=1e-5, rtol=1e-5)

        # Batched HybridMuon.step exact equivalence vs unbatched HybridMuon.step across multiple shape buckets!
        params_b = [nn.Parameter(torch.randn(16, 48)) for _ in range(4)] + [nn.Parameter(torch.randn(32, 8)) for _ in range(3)]
        params_s = [nn.Parameter(p.detach().clone()) for p in params_b]
        dummy_b = nn.Parameter(torch.zeros(1))
        dummy_s = nn.Parameter(torch.zeros(1))
        opt_b = HybridMuon(
            torch.optim.AdamW([dummy_b], lr=1e-4),
            [dict(name="grp", params=params_b, lr=0.01, weight_decay=0.01, muon=True, lora_scale_inv=0.5, loraplus_mult=4.0)],
            batched=True,
        )
        opt_s = HybridMuon(
            torch.optim.AdamW([dummy_s], lr=1e-4),
            [dict(name="grp", params=params_s, lr=0.01, weight_decay=0.01, muon=True, lora_scale_inv=0.5, loraplus_mult=4.0)],
            batched=False,
        )
        for _ in range(3):
            for pb, ps in zip(params_b, params_s):
                g = torch.randn_like(pb)
                pb.grad = g.clone()
                ps.grad = g.clone()
            opt_b.step()
            opt_s.step()
        for pb, ps in zip(params_b, params_s):
            torch.testing.assert_close(pb.detach(), ps.detach(), atol=1e-5, rtol=1e-5)

    def test_distinct_muon_group_lr_telemetry_in_metrics_jsonl(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            t = _tiny_teacher()
            a = _wsd_args("--output-dir", str(root), "--total-steps", "4")
            m, layer = train.convert_student(t, a)
            corpus = root / "train.int32"
            np.random.default_rng(7).integers(3, 90, size=(8, 16), dtype="<i4").tofile(corpus)
            stream = train.FlexStream(corpus, row_len=16, seq_len=16, seed=7)
            with contextlib.redirect_stdout(io.StringIO()):
                train.run_training(
                    m, t, layer, stream, None, train._ToyTokenizer(),
                    {"wt2": np.arange(16, dtype=np.int32)[None]}, a, torch.device("cpu"),
                )
            records = [json.loads(line) for line in (root / "metrics.jsonl").read_text().splitlines()]
            self.assertEqual(len(records), 4)
            p1a_lrs = records[0]["group_lrs"]
            # Distinct Muon and AdamW LR keys must both exist and NOT overwrite each other!
            self.assertIn("bridges_enc_muon", p1a_lrs)
            self.assertIn("bridges_enc", p1a_lrs)
            self.assertIn("lora_enc_muon", p1a_lrs)
            self.assertGreater(p1a_lrs["bridges_enc_muon"], p1a_lrs["bridges_enc"] * 10.0)
            p1b_lrs = records[1]["group_lrs"]
            self.assertIn("bridges_dec_muon", p1b_lrs)
            self.assertIn("bridges_dec", p1b_lrs)
            self.assertGreater(p1b_lrs["bridges_dec_muon"], p1b_lrs["bridges_dec"] * 10.0)


class TestThinkingDualModeKDAndCompositeLoopGate(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(404)

    def test_enable_thinking_configurable_and_preserves_think_blocks(self):
        self.assertTrue(train.resolve_enable_thinking("auto", "Nanbeige/Nanbeige4.3-3B"))
        self.assertTrue(train.resolve_enable_thinking("auto", "Qwen/Qwen3-0.6B"))
        self.assertFalse(train.resolve_enable_thinking("auto", "meta-llama/Llama-3-8B"))
        self.assertFalse(train.resolve_enable_thinking("false", "Nanbeige/Nanbeige4.3-3B"))
        self.assertTrue(train.resolve_enable_thinking("true", "meta-llama/Llama-3-8B"))

        # Mock tokenizer verifying enable_thinking=True is passed (no hardcoded False!).
        seen_kwargs = []

        class _MockTok:
            chat_template = "dummy"

            def apply_chat_template(self, msgs, **kwargs):
                seen_kwargs.append((msgs, kwargs))
                return f"TEMPLATE(thinking={kwargs.get('enable_thinking')}):{msgs[-1]['content']}"

        out = train.format_chat_turn(
            _MockTok(), "Solve 3x+7=22", "x = 5", enable_thinking=True, thinking_text="3x = 15, so x = 5"
        )
        self.assertTrue(seen_kwargs[0][1]["enable_thinking"])
        self.assertIn("<think>\n3x = 15, so x = 5\n</think>", out)

        # Fallback ChatML preserves <think> content when enabled and keeps no-think default intact.
        with_think = train.format_qwen3_chat("Q", "A", enable_thinking=True, thinking_text="step 1")
        self.assertIn("<think>\nstep 1\n</think>\n\nA<|im_end|>", with_think)
        default_no_think = train.format_qwen3_chat("Q", "A")
        self.assertIn("<think>\n\n</think>\n\nA<|im_end|>", default_no_think)

    def test_dual_mode_kd_flags_cache_mask_and_weighted_step(self):
        a = _wsd_args(
            "--enable-thinking", "true",
            "--web-kd-temp", "1.5",
            "--web-ce-weight", "1.0",
            "--web-kl-weight", "0.45",
            "--selfgen-kd-temp", "1.0",
            "--selfgen-ce-weight", "0.1",
            "--selfgen-kl-weight", "1.0",
        )
        self.assertEqual(a.web_kd_temp, 1.5)
        self.assertEqual(a.web_kl_weight, 0.45)
        self.assertEqual(a.selfgen_ce_weight, 0.1)
        self.assertEqual(a.selfgen_kl_weight, 1.0)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            t = _tiny_teacher()
            np.full((8, 16), 5, dtype="<i4").tofile(root / "input_ids.int32")
            (root / "corpus_meta.json").write_text(json.dumps(dict(num_sequences=8, seq_len=16)))
            sg_file = root / "selfgen.int32"
            np.full((4, 16), 9, dtype="<i4").tofile(sg_file)
            build_teacher_cache(
                root, root / "cache", t, top_k=5, batch_size=4, device="cpu",
                self_gen_file=sg_file, self_gen_fraction=0.5, self_gen_seed=19,
                prepend_bos=True, bos_token_id=1, log_every=0,
            )
            reader = TeacherCacheReader(root / "cache", batch_size=8, shuffle=False)
            batch = next(reader)
            self.assertIsNotNone(batch.is_selfgen)
            self.assertEqual(int(batch.is_selfgen.sum().item()), 4)
            # Reconstructed is_selfgen mask must match exact self-gen token rows!
            self.assertTrue((batch.input_ids[batch.is_selfgen, 1:] == 9).all())
            self.assertTrue((batch.input_ids[~batch.is_selfgen, 1:] == 5).all())

            # Verify dual-mode cached split weights produce exact weighted combination of web + selfgen.
            m, layer = train.convert_student(t, _wsd_args())
            hidden, _, _ = train.student_forward_packed(m, batch.input_ids)
            comb, ce, kl = train._split_dual_mode_kd_cached(
                hidden, m.lm_head.weight, batch.input_ids, batch,
                use_cce=False, tile_size=16,
                loss_opts=dict(kd_divergence="forward_kl", jsd_beta=0.25, chunk_offset_weights=None,
                               kl_difficulty_weight=False, sequence_length=16),
                web_ce_weight=1.0, web_kl_weight=0.45, web_kd_temp=1.0,
                selfgen_ce_weight=0.1, selfgen_kl_weight=1.0, selfgen_kd_temp=1.0,
            )
            # Expected: 0.5 * (1.0*ce_web + 0.45*kl_web) + 0.5 * (0.1*ce_sg + 1.0*kl_sg)
            web_m = ~batch.is_selfgen
            sg_m = batch.is_selfgen
            c_web, _, _ = tiled_linear_ce_bucket_kd(
                hidden[web_m, 1:].flatten(0, 1), m.lm_head.weight, batch.input_ids[web_m, 1:].reshape(-1),
                topk_ids=batch.topk_ids[web_m].flatten(0, 1),
                topk_logprobs=batch.topk_logprobs[web_m].flatten(0, 1),
                log_tail=batch.log_tail[web_m].flatten(0, 1),
                ce_weight=1.0, kl_weight=0.45, temperature=1.0, tile_size=16,
            )
            c_sg, _, _ = tiled_linear_ce_bucket_kd(
                hidden[sg_m, 1:].flatten(0, 1), m.lm_head.weight, batch.input_ids[sg_m, 1:].reshape(-1),
                topk_ids=batch.topk_ids[sg_m].flatten(0, 1),
                topk_logprobs=batch.topk_logprobs[sg_m].flatten(0, 1),
                log_tail=batch.log_tail[sg_m].flatten(0, 1),
                ce_weight=0.1, kl_weight=1.0, temperature=1.0, tile_size=16,
            )
            torch.testing.assert_close(comb, 0.5 * c_web + 0.5 * c_sg, atol=1e-5, rtol=1e-5)

            # Online dual-mode KD with distinct web_kd_temp=1.5 vs selfgen_kd_temp=1.0 also runs cleanly.
            opt, _ = train.build_optimizer(m, _wsd_args())
            res = train.train_step(
                m, t, opt, [batch.input_ids], layer, 16, False, False, 1.0,
                web_kd_temp=1.5, web_ce_weight=1.0, web_kl_weight=0.5,
                selfgen_kd_temp=1.0, selfgen_ce_weight=0.1, selfgen_kl_weight=1.0,
                gold_is_selfgen=[batch.is_selfgen],
            )
            self.assertFalse(res["skipped"])

    def test_composite_loop_detector_catches_tier1_loops_without_false_positives(self):
        # 1. Real Tier-1 alternating short-phrase loop that strict adjacent 6-gram 3x missed!
        postmaster_loop = (
            "the letter was read by the postmaster. The postmaster was very busy and the postman was busy. "
            "The postmaster was busy. The postman was busy. The postmaster was busy. The postman was busy. "
            "The postmaster was busy. The postman was busy. The postmaster was busy. The postman was busy."
        )
        r1 = train.detect_repetition_loop(postmaster_loop)
        self.assertFalse(r1["looped_adjacent_6gram_3x"])
        self.assertTrue(r1["looped"])
        self.assertTrue(r1["low_unique_4gram"])
        self.assertTrue(r1["low_zlib_ratio"])

        # 2. Subtle incrementing template loop where even global 6-gram 3x is False, caught by zlib!
        template_loop = " ".join(f"Step {i}: the answer is {i}." for i in range(1, 14))
        r2 = train.detect_repetition_loop(template_loop)
        self.assertFalse(r2["looped_6gram_3x"])
        self.assertTrue(r2["low_zlib_ratio"])
        self.assertTrue(r2["looped"])

        # 3. Tier-1 equation loop ("The solution to the equation is x = 7/3." repeated).
        eq_loop = (
            "isolate the variable by subtracting 3 from both sides:\n\n3x = 7 - 2\n"
            "x = 7/3\n\nSo the solution to the equation is x = 7/3.\n\n"
            "The solution to the equation is x = 7/3.\n\nThe solution to the equation is x = 7/3.\n\n"
            "The solution to the equation is"
        )
        r3 = train.detect_repetition_loop(eq_loop)
        self.assertTrue(r3["looped"])
        self.assertTrue(r3["low_unique_4gram"])

        # 4. Clean Fibonacci code & clean prose must NOT be flagged!
        clean_code = (
            "   if n <= 0:\n        return 0\n    elif n == 1:\n        return 1\n    else:\n"
            "        return fibonacci(n-1) + fibonacci(n-2)\n\n# Test cases\n"
            "print(fibonacci(0))  # Output: 0\nprint(fibonacci(1))  # Output: 1\nprint(fibonacci(2))  # Output: 2"
        )
        clean_prose = (
            "the capital of France is Paris, which sits along the Seine river and is renowned for its "
            "historic museums, universities, bridges, and culinary traditions across twenty distinct arrondissements."
        )
        self.assertFalse(train.detect_repetition_loop(clean_code)["looped"])
        self.assertFalse(train.detect_repetition_loop(clean_prose)["looped"])


class TestP0TurboEvalSWAIndexedDotAndFlexAttention(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(505)

    def test_batched_evaluate_windows_matches_bsz1_and_logs_loop_metrics(self):
        t = _tiny_teacher()
        m, _ = train.convert_student(t, _wsd_args())
        m.eval()
        rng = np.random.default_rng(123)
        data = rng.integers(3, 90, size=(7, 32), dtype=np.int32)
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            for prepend_bos in (False, True):
                s1, score1 = train.evaluate_windows(
                    m, train._ToyTokenizer(), {"wt2": data}, out_dir,
                    tile_size=13, step=1, device=torch.device("cpu"),
                    log_samples=False, prepend_bos=prepend_bos, eval_batch_size=1,
                )
                s4, score4 = train.evaluate_windows(
                    m, train._ToyTokenizer(), {"wt2": data}, out_dir,
                    tile_size=13, step=1, device=torch.device("cpu"),
                    log_samples=False, prepend_bos=prepend_bos, eval_batch_size=4,
                )
                self.assertAlmostEqual(score1, score4, delta=1e-5)
                self.assertAlmostEqual(s1["val_wt2_ppl"], s4["val_wt2_ppl"], delta=1e-5)
                for off in range(4):
                    self.assertAlmostEqual(
                        s1[f"val_wt2_off{off}_ppl"], s4[f"val_wt2_off{off}_ppl"], delta=1e-5
                    )

            # Verify sample logging emits composite loop detector stats into eval metrics & samples.jsonl.
            s_log, _ = train.evaluate_windows(
                m, train._ToyTokenizer(), {"wt2": data[:2]}, out_dir,
                tile_size=16, step=2, device=torch.device("cpu"),
                log_samples=True, eval_batch_size=2,
            )
            self.assertIn("sample_loop_count", s_log)
            self.assertIn("sample_loop_rate", s_log)
            self.assertIn("sample_mean_rep4_ratio", s_log)
            self.assertIn("sample_mean_zlib_ratio", s_log)
            sample_rows = [json.loads(line) for line in (out_dir / "samples.jsonl").read_text().splitlines()]
            self.assertEqual(len(sample_rows), len(train.PROMPTS))
            self.assertIn("looped", sample_rows[0])
            self.assertIn("zlib_compression_ratio", sample_rows[0])

    def test_swa_device_gpu_parity_and_reversible_swap(self):
        m_cpu = nn.Sequential(nn.Linear(8, 12), nn.Linear(12, 4))
        m_gpu = nn.Sequential(nn.Linear(8, 12), nn.Linear(12, 4))
        m_gpu.load_state_dict(m_cpu.state_dict())
        m_cpu[0].bias.requires_grad_(False)
        m_gpu[0].bias.requires_grad_(False)

        swa_cpu = train.CooldownAverage(device="cpu")
        swa_gpu = train.CooldownAverage(device="gpu")
        snapshots = [1.0, 4.0, 7.0, 10.0]
        for val in snapshots:
            with torch.no_grad():
                for p in m_cpu.parameters():
                    if p.requires_grad:
                        p.fill_(val)
                for p in m_gpu.parameters():
                    if p.requires_grad:
                        p.fill_(val)
            swa_cpu.update(m_cpu)
            swa_gpu.update(m_gpu)

        self.assertEqual(set(swa_cpu.mean.keys()), set(swa_gpu.mean.keys()))
        for k in swa_cpu.mean:
            torch.testing.assert_close(swa_gpu.mean[k], swa_cpu.mean[k], atol=1e-6, rtol=1e-6)

        # Reversible swap check for gpu mode
        swa_gpu.swap(m_gpu)
        self.assertTrue(torch.allclose(m_gpu[0].weight, torch.full_like(m_gpu[0].weight, 5.5)))
        swa_gpu.swap(m_gpu)
        self.assertTrue(torch.allclose(m_gpu[0].weight, torch.full_like(m_gpu[0].weight, 10.0)))

    def test_indexed_dot_int32_ids_and_1cta_per_row_kernel_contract(self):
        # CPU fallback with int32 ids matches exact reference in forward & backward.
        h = torch.randn(19, 12, requires_grad=True)
        w = torch.randn(37, 12, requires_grad=True)
        ids = torch.randint(37, (19, 6), dtype=torch.int32)
        y = _IndexedLogits.apply(h, w, ids)
        ref = (h @ w.T).gather(1, ids.long())
        torch.testing.assert_close(y, ref, atol=1e-5, rtol=1e-5)
        dy = torch.randn_like(y)
        for g_a, g_e in zip(torch.autograd.grad(y, (h, w), dy), torch.autograd.grad(ref, (h, w), dy)):
            torch.testing.assert_close(g_a, g_e, atol=1e-5, rtol=1e-5)

        # Verify src/recgen/indexed_dot.py uses 1-CTA-per-row BLOCK_K / BLOCK_D signature with int64 indexing.
        src = (Path(__file__).resolve().parents[1] / "src" / "recgen" / "indexed_dot.py").read_text(encoding="utf-8")
        self.assertIn("BLOCK_K: tl.constexpr", src)
        self.assertIn("BLOCK_D: tl.constexpr", src)
        self.assertIn("tl.program_id(0).to(tl.int64)", src)
        self.assertIn("tok_ids[:, None] * D", src)

    def test_flex_attention_training_block_mask_and_dispatch(self):
        # Verify _band_mask(..., for_backward=True) constructs valid q_num_blocks/q_indices for stage-2 sizes.
        bm = _band_mask(512, 512, 32, torch.device("cpu"), for_backward=True)
        self.assertIsNotNone(bm.q_num_blocks)
        self.assertIsNotNone(bm.q_indices)
        self.assertEqual(bm.kv_indices.shape, (1, 1, 4, 4))
        self.assertEqual(bm.q_indices.shape, (1, 1, 4, 4))
        self.assertEqual(bm.kv_num_blocks.tolist(), [[[1, 2, 2, 2]]])
        self.assertEqual(bm.q_num_blocks.tolist(), [[[2, 2, 2, 1]]])

        # Verify _continuation_attention dispatches to _compiled_flex during training on CUDA when sliding_window != None.
        q = torch.randn(1, 4, 16, 8, requires_grad=True)
        k = torch.randn(1, 2, 16, 8, requires_grad=True)
        v = torch.randn(1, 2, 16, 8, requires_grad=True)
        captured = {}

        def fake_flex(qq, kk, vv, *, block_mask, enable_gqa):
            captured["has_q_blocks"] = block_mask.q_num_blocks is not None
            captured["enable_gqa"] = enable_gqa
            return qq

        with (
            patch.object(torch.Tensor, "is_cuda", True),
            patch("torch.compiler.is_compiling", return_value=False),
            patch("recgen.layers._compiled_flex", return_value=fake_flex),
        ):
            out = _continuation_attention(q, k, v, window=8, dropout=0.0, enable_gqa=True)
        self.assertTrue(torch.equal(out, q))
        self.assertTrue(captured["has_q_blocks"])
        self.assertTrue(captured["enable_gqa"])

        # When compiling, _continuation_attention must NOT invoke _compiled_flex!
        with (
            patch.object(torch.Tensor, "is_cuda", True),
            patch("torch.compiler.is_compiling", return_value=True),
            patch("recgen.layers._compiled_flex", side_effect=AssertionError("must not call flex while compiling")),
        ):
            out_fb = _continuation_attention(q, k, v, window=8, dropout=0.0, enable_gqa=True)
        self.assertEqual(out_fb.shape, q.shape)


if __name__ == "__main__":
    unittest.main()
