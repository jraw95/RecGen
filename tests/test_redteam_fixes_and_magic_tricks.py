"""CPU contracts for optional training kernels and the four-stage curriculum."""
import contextlib
import gc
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

from recgen.config import TransformerBlockConfig
from recgen.layers import (
    CausalTransformerStack, FrozenFP8Linear, LoRALinear, PackedLoRA, RMSNorm,
    _window_attention, freeze_fp8_linears,
)
from recgen.muon import HybridMuon, orthogonalize
from recgen.teacher_cache import (
    AsyncTeacherCachePrefetcher, TeacherCacheReader, _decode_fp8, _pack_ids,
    build_teacher_cache, compute_teacher_topk_and_tail, prepend_bos_tokens,
    tap_projection, unpack_v3_batch_on_device,
)
from recgen.tiled_loss import (
    _IndexedLogits, _cce_bucket_kd, tiled_linear_ce_bucket_kd, tiled_linear_dense_ce_kd,
)
from scripts.colab import train_qwen3_colab as train


def teacher():
    return Qwen3ForCausalLM(Qwen3Config(
        vocab_size=97, hidden_size=32, intermediate_size=48, num_hidden_layers=8,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8,
    )).eval().requires_grad_(False)


def options(*extra):
    return train.parse_args([
        "--device", "cpu", "--curriculum-mode", "wsd_12_48_40", "--lora-rank", "4",
        "--lora-alpha", "8", "--p1b-mid-lora-rank", "4", "--p1b-mid-lora-alpha", "8",
        "--num-local-dec-layers", "4", "--early-token-layers", "1",
        "--encoder-tap-layers", "0,1,2,3", "--converter-prefix-len", "4",
        "--tap-loss-weights", "0.15,0.2,0.25,0.4", "--tap-jl-dim", "13",
        "--pack-projections", "--optimizer-mode", "hybrid_muon", "--total-steps", "8",
        "--grad-accum", "1", "--batch-size", "2", "--seq-len", "16", "--stage2-seq-len", "0",
        "--onpolicy-frac", "0", "--loss-tile-size", "11", "--no-log-samples",
        "--chunk-offset-weights", "1.5,.85,.85,.8", "--chunk-offset-weights-final", "1.15,.95,.95,.95",
        "--kd-divergence", "skew_jsd", "--kl-difficulty-weight", "--p2b-swa-snapshots", "2",
        *extra,
    ])


class LayerTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(12)

    def test_checkpoint_and_decode_cache_guards(self):
        stack = CausalTransformerStack(TransformerBlockConfig(32, 48, 2, 4, 2))
        stack.gradient_checkpointing = True
        x = torch.randn(2, 4, 32)
        with torch.no_grad(), patch("recgen.layers.checkpoint", side_effect=AssertionError):
            stack(x)
            cache = stack.create_cache()
            stack(x, past_kv=cache, use_cache=True)
            saved = {}
            with patch("torch.compiler.is_compiling", return_value=True):
                stack.layers[0].self_attn(x, stack.rope, cache.layers[0], True, rope_cache=saved)
            self.assertEqual(saved, {})
        stack(x)[0].sum().backward()
        self.assertIsNotNone(stack.layers[0].self_attn.q_proj.weight.grad)

    def test_eval_does_not_mutate_training_flags_or_drop_bos(self):
        m, _ = train.convert_student(teacher(), options())
        m.train()
        data = np.arange(16, dtype=np.int32)[None]
        captured = []
        handle = m.enc_embed.register_forward_pre_hook(lambda _, args: captured.append(args[0].clone()))
        with patch.object(m, "train", side_effect=AssertionError):
            _, score = train.evaluate_windows(m, train._ToyTokenizer(), {"wt2": data}, Path("."),
                                              8, 1, torch.device("cpu"), False, prepend_bos=True)
        handle.remove()
        self.assertTrue(math.isfinite(score))
        self.assertTrue(m.training)
        self.assertEqual(captured[0][0].tolist(), [1, *range(15)])
        self.assertFalse(train._has_eval_mode_effect(nn.Dropout(0)))
        self.assertTrue(train._has_eval_mode_effect(nn.Dropout(.2)))
        self.assertTrue(train._has_eval_mode_effect(nn.BatchNorm1d(4)))
        limit = torch._dynamo.config
        key = "accumulated_recompile_limit" if hasattr(limit, "accumulated_recompile_limit") else "accumulated_cache_size_limit"
        per_fn_key = "recompile_limit" if hasattr(limit, "recompile_limit") else "cache_size_limit"
        with patch.object(limit, key, 256), patch.object(limit, per_fn_key, 8), patch.object(nn.Module, "compile") as compile_block:
            count = train.compile_transformer_backbones(m, nn.Module())
            self.assertGreaterEqual(getattr(limit, key), 1024)
            self.assertGreaterEqual(getattr(limit, per_fn_key), 64)
            self.assertEqual(compile_block.call_count, count)

    def test_window_attention_contract_and_cpu_norm(self):
        q = torch.randn(2, 4, 64, 8)
        k = torch.randn(2, 2, 64, 8)
        with patch("recgen.layers._window_flash") as loader:
            loader.return_value.return_value = q.transpose(1, 2)
            torch.testing.assert_close(_window_attention(q, k, k, 32), q)
            self.assertEqual(loader.return_value.call_args.kwargs, dict(causal=True, window_size=(31, 0)))
            loader.return_value.side_effect = RuntimeError("unsupported")
            self.assertIsNone(_window_attention(q, k, k, 32))
        self.assertEqual(RMSNorm(8)(q.bfloat16()).dtype, torch.bfloat16)

    def test_adapter_guard_and_master_selection(self):
        layer = LoRALinear(nn.Linear(32, 48, dtype=torch.bfloat16), 4)
        with patch.object(layer, "merged_weight", side_effect=AssertionError):
            layer(torch.randn(8, 32).bfloat16()).float().sum().backward()
        self.assertIsNotNone(layer.lora_b.grad)
        self.assertTrue(train._bf16_master("decoders.0.layers.1.qkv_proj.weight", layer.base.weight))
        for key in ("chunkers.0.weight", "encoders.0.q_proj.lora_a", "dec_token_adapter.proj.weight",
                    "converters.0.weight", "decoders.0.adapter.weight"):
            self.assertFalse(train._bf16_master(key, layer.base.weight))

    def test_fp8_dequantized_forward_backward_and_teacher(self):
        layer = FrozenFP8Linear(nn.Linear(32, 48).requires_grad_(False))
        x = torch.randn(2, 3, 32, requires_grad=True)
        y = layer(x)
        ref = F.linear(x, layer.weight, layer.bias)
        torch.testing.assert_close(y, ref)
        g = torch.randn_like(y)
        torch.testing.assert_close(torch.autograd.grad(y, x, g)[0], torch.autograd.grad(ref, x, g)[0])
        t = teacher()
        head = t.lm_head
        self.assertGreater(freeze_fp8_linears(t), 0)
        self.assertIs(t.lm_head, head)
        source = nn.Linear(32, 48)
        layer.load_state_dict(source.state_dict(), strict=True)
        other = FrozenFP8Linear(nn.Linear(32, 48))
        other.load_state_dict(layer.state_dict(), strict=True)
        torch.testing.assert_close(other(x), layer(x))
        self.assertIsInstance(t.model.layers[0].mlp.up_proj, FrozenFP8Linear)
        self.assertTrue(t(torch.arange(12)[None]).logits.isfinite().all())

    def test_physical_packing_lora_export_and_reload(self):
        t = teacher()
        args = options("--no-pack-projections")
        model, _ = train.convert_student(t, args)
        x = torch.randint(0, 97, (2, 16))
        with torch.no_grad():
            for name, p in model.named_parameters():
                if name.endswith("lora_b"):
                    p.normal_(std=0.01)
        expected = train.student_forward_packed(model, x)[0]
        before = train.export_merged_bf16_state_dict(model, False)
        model.enable_packed_projections()
        attn = model.encoders[0].layers[0].self_attn
        self.assertIsInstance(attn.qkv_proj, PackedLoRA)
        self.assertIsInstance(model.decoders[0].layers[0].mlp.gate_up_proj, nn.Linear)
        actual = train.student_forward_packed(model, x)[0]
        torch.testing.assert_close(expected, actual, atol=1e-5, rtol=1e-5)
        actual.sum().backward()
        self.assertTrue(all(a.lora_b.grad is not None for a in attn.qkv_proj.adapters))
        exported = train.export_merged_bf16_state_dict(model, False)
        self.assertEqual(before.keys(), exported.keys())
        for key in before:
            torch.testing.assert_close(before[key], exported[key], rtol=0, atol=0)
        freeze_fp8_linears(model)
        self.assertIsInstance(attn.qkv_proj.base, FrozenFP8Linear)
        exported = train.export_merged_bf16_state_dict(model, False)
        plain, _ = train.convert_student(t, options("--no-pack-projections", "--adapt-mode", "full",
                                                    "--curriculum-mode", "cosine_standard"))
        plain.load_state_dict(exported, strict=True)
        torch.testing.assert_close(train.student_forward_packed(model, x)[0],
                                   train.student_forward_packed(plain, x)[0], atol=.05, rtol=.05)

    def test_metadata_filter_and_recipe_handoff(self):
        model = nn.Sequential(nn.Linear(4, 8))
        model.register_buffer("metadata", torch.ones(3, dtype=torch.uint8))
        state = model.state_dict()
        state["0._extra_state"] = io.BytesIO(b"scales")
        state["other"] = io.BytesIO()
        with patch.object(model, "state_dict", return_value=state):
            self.assertEqual(set(train.export_merged_bf16_state_dict(model)), {"0.weight", "0.bias"})
        a = options("--fp8-training", "--fp8-recipe", "te")
        m, _ = train.convert_student(teacher(), a)
        opt, _ = train.build_optimizer(m, a)
        recipe = object()
        def convert(scope, *_):
            scope._te_recipe = recipe
            return 1
        with patch.object(train, "apply_fp8_training_to_backbones", side_effect=convert):
            train._merge_mid_adapters(m, opt, a)
        self.assertIs(m._te_recipe, recipe)


class LossTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(811)

    def test_indexed_dot_duplicate_ids_and_chunk_boundary(self):
        h = torch.randn(263, 9, requires_grad=True)
        w = torch.randn(17, 9, requires_grad=True)
        ids = torch.randint(17, (263, 8))
        y = _IndexedLogits.apply(h, w, ids)
        ref = (h @ w.T).gather(1, ids)
        dy = torch.randn_like(y)
        torch.testing.assert_close(y, ref)
        for actual, expected in zip(torch.autograd.grad(y, (h, w), dy), torch.autograd.grad(ref, (h, w), dy)):
            torch.testing.assert_close(actual, expected, atol=2e-5, rtol=1e-5)

    def test_dense_and_bucket_skew_jsd_shifted_offsets_and_difficulty(self):
        h = torch.randn(14, 6, requires_grad=True)
        w = (torch.randn(19, 6) * .2).requires_grad_()
        labels = torch.randint(19, (14,))
        t = torch.randn(14, 19)
        offsets = (1.5, .85, .85, .8)
        for dense in (True, False):
            for temp in (1., 1.7):
                opts = dict(temperature=temp, tile_size=3, sequence_length=8, kd_divergence="skew_jsd",
                            jsd_beta=.25, chunk_offset_weights=offsets, kl_difficulty_weight=True)
                z = h @ w.T
                p, q = (t / temp).softmax(-1), (z / temp).softmax(-1)
                if dense:
                    actual = tiled_linear_dense_ce_kd(h, w, labels, teacher_logits=t, **opts)
                else:
                    ids = t.topk(5).indices
                    def bucket(probs):
                        head = probs.gather(1, ids)
                        return torch.cat((head, 1 - head.sum(-1, keepdim=True)), -1)
                    p, q = bucket(p), bucket(q)
                    inputs = (h, w, labels, ids, p[:, :-1].log(), p[:, -1].log())
                    actual = tiled_linear_ce_bucket_kd(*inputs, **opts)
                mix = .25 * p + .75 * q
                jsd = (.25 * p * (p / mix).log() + .75 * q * (q / mix).log()).sum(-1) / (.25 * .75)
                kl = (p * (p / q).log()).sum(-1).detach()
                factor = (.5 + .5 * (kl / kl.mean()).sqrt()).clamp(.4, 2.)
                factor *= torch.tensor(offsets)[(torch.arange(14) % 7 + 1) % 4]
                ref = ((F.cross_entropy(z, labels, reduction="none") + .5 * temp**2 * jsd) * factor).sum() / factor.sum()
                torch.testing.assert_close(actual[0], ref)
                expected = torch.autograd.grad(ref, (h, w))
                for grad, target in zip(torch.autograd.grad(actual[0], (h, w)), expected):
                    torch.testing.assert_close(grad, target, atol=1e-6, rtol=1e-5)
                if not dense and temp == 1:
                    def linear_ce(x, weight, y, *, return_lse, **kwargs):
                        logits = x @ weight.T
                        return F.cross_entropy(logits, y, reduction="none"), logits.logsumexp(-1)
                    cce = _cce_bucket_kd(*inputs, 1., .5, 3, linear_ce, "skew_jsd", .25, offsets, True, 8)
                    torch.testing.assert_close(cce[0], ref)
                    for grad, target in zip(torch.autograd.grad(cce[0], (h, w)), expected):
                        torch.testing.assert_close(grad, target)

    def test_native_dtype_topk_and_extreme_tail(self):
        z = torch.tensor([[500., 499., -100., -200.], [1., 3., 2., 4.]], dtype=torch.bfloat16)
        ids, lp, tail, _ = compute_teacher_topk_and_tail(z, 2, 1.5)
        ref = (z.float() / 1.5).log_softmax(-1)
        torch.testing.assert_close(lp, ref.gather(1, ids.long()).half())
        torch.testing.assert_close(tail, ref.scatter(1, ids.long(), -torch.inf).logsumexp(-1))
        self.assertTrue(tail.isfinite().all())


class TrainingTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.teacher = teacher()

    def build(self):
        rows = np.arange(96, dtype="<i4").reshape(6, 16)
        rows.tofile(self.root / "input_ids.int32")
        (self.root / "corpus_meta.json").write_text(json.dumps(dict(num_sequences=6, seq_len=16)))
        build_teacher_cache(
            self.root, self.root / "cache", self.teacher, top_k=7, batch_size=4, logit_tile_size=11,
            device="cpu", cache_all_taps=True, tap_layers=(0, 1, 2, 3), tap_jl_dim=11, tap_jl_seed=29,
            topk_logprobs_dtype="fp8_e4m3fn", prepend_bos=True, bos_token_id=1, log_every=0,
        )
        return TeacherCacheReader(self.root / "cache", batch_size=2, shuffle=False)

    def test_optional_continuations_are_mixed_before_bos_and_teacher_forward(self):
        rows = np.full((20, 16), 5, dtype="<i4")
        rows.tofile(self.root / "input_ids.int32")
        (self.root / "corpus_meta.json").write_text(json.dumps(dict(num_sequences=20, seq_len=16)))
        generated = self.root / "continuations.int32"
        np.full((3, 16), 7, dtype="<i4").tofile(generated)
        meta = build_teacher_cache(self.root, self.root / "mixed", self.teacher, device="cpu",
                                   batch_size=10, top_k=5, self_gen_file=generated, log_every=0,
                                   prepend_bos=True, bos_token_id=1)
        self.assertEqual(meta["self_gen_rows"], 3)
        batch = next(TeacherCacheReader(self.root / "mixed", batch_size=20))
        self.assertTrue((batch.input_ids[:, 0] == 1).all())
        self.assertEqual((batch.input_ids[:, 1:] == 7).sum(), 45)
        with torch.no_grad():
            logits = self.teacher(batch.input_ids).logits[:, :-1]
        torch.testing.assert_close(batch.topk_ids, logits.topk(5).indices.int())
        self.assertTrue(np.all(np.fromfile(self.root / "input_ids.int32", dtype="<i4") == 5))

    def test_compact_device_unpack_and_fp8_fallback(self):
        ids = torch.tensor([[[0, 65535, 65536, 166143, 262143]]], dtype=torch.int32)
        low, hi = _pack_ids(ids)
        lp = torch.tensor([-1., -2., -4., -8., -16.]).to(torch.float8_e4m3fn).view(torch.uint8)
        raw = dict(ids=torch.ones(1, 2, dtype=torch.int32), low=low, hi=hi, lp=lp, tail=torch.zeros(1, 1).half())
        batch = unpack_v3_batch_on_device((raw, dict(temperature=1., hidden_size=4, vocab_size=262144)))
        self.assertTrue(torch.equal(ids, batch.topk_ids))
        bits = torch.arange(256, dtype=torch.uint8)
        expected = _decode_fp8(bits)
        with patch.object(torch, "float8_e4m3fn", None):
            torch.testing.assert_close(_decode_fp8(bits), expected, equal_nan=True)

    def test_lazy_prefetch_rewind_error_and_projected_boundaries(self):
        reader = self.build()
        lazy = TeacherCacheReader(reader.cache_dir, batch_size=2, shuffle=False, need_topk=False)
        self.assertIsNone(next(lazy).topk_ids)
        self.assertIsNone(lazy._topk_ids_lo)
        self.assertIsNone(lazy._topk_lp)
        self.assertIsNotNone(lazy.next_batch(need_topk=True).topk_ids)
        with patch.object(reader, "_topk_lp") as forbidden:
            forbidden.__getitem__.side_effect = AssertionError
            with AsyncTeacherCachePrefetcher(reader, "cpu", need_topk=False) as pref:
                batch = next(pref).to("cpu")
                self.assertIsNone(batch.topk_ids)
                self.assertIsNone(batch.topk_logprobs)
                self.assertIsNone(batch.log_tail)
            self.assertEqual(reader.cursor, 2)
        self.assertEqual(batch.input_ids[0].tolist(), [1, *range(15)])
        self.assertTrue(reader.meta["prepend_bos"])
        _, expected = train.teacher_targets(self.teacher, batch.input_ids, 3, reader.tap_layers)
        projection = tap_projection(32, 11, 29)
        torch.testing.assert_close(projection.T @ projection, torch.eye(11))
        for i, t in expected.items():
            value = t if i == 3 else t @ projection
            self.assertGreater(F.cosine_similarity(value, batch.tap_hiddens[i].float()).min(), .999)
        with AsyncTeacherCachePrefetcher(reader, "cpu") as pref:
            full = next(pref)
            self.assertEqual(full.input_ids[0, 1], 32)
            self.assertEqual(full.topk_logprobs.shape, (2, 15, 7))
        self.assertEqual(reader.cursor, 4)
        with patch.object(reader, "raw_batch", side_effect=ValueError("bad shard")):
            with AsyncTeacherCachePrefetcher(reader, "cpu") as pref, self.assertRaisesRegex(ValueError, "bad shard"):
                next(pref)
        self.assertEqual(reader.cursor, 4)

    def test_four_phases_cached_bos_swa_and_gc_restoration(self):
        reader = self.build()
        a = options("--prepend-bos", "--eval-only-gc", "--output-dir", str(self.root),
                    "--teacher-cache-dir", str(self.root / "cache"))
        m, layer = train.convert_student(self.teacher, a)
        was_enabled = gc.isenabled()
        real_eval = train.evaluate_windows
        def tied_eval(*args, **kwargs):
            self.assertFalse(gc.isenabled())
            measured, _ = real_eval(*args, **kwargs)
            return measured, 1.
        with patch.object(train, "evaluate_windows", side_effect=tied_eval), contextlib.redirect_stdout(io.StringIO()):
            summary = train.run_training(m, None, layer, None, None, train._ToyTokenizer(),
                                         {"wt2": np.arange(16)[None]}, a, torch.device("cpu"), reader)
        self.assertEqual(gc.isenabled(), was_enabled)
        self.assertEqual(reader.cursor, a.total_steps * a.batch_size)
        self.assertTrue(summary["prepend_bos"])
        self.assertTrue(summary["p2b_swa_selected"])
        self.assertEqual(summary["p2b_swa_snapshots"], 2)
        records = [json.loads(line) for line in (self.root / "metrics.jsonl").read_text().splitlines()]
        self.assertEqual({row["phase"] for row in records}, {"p1a", "p1b", "p2a", "p2b"})
        self.assertFalse(any(row["skipped"] for row in records))
        best = torch.load(self.root / "best_nonembed_bf16.pt", weights_only=True, map_location="cpu")
        self.assertFalse(any("qkv_proj" in k or "gate_up_proj" in k or ".base." in k for k in best))
        with self.assertRaisesRegex(RuntimeError, "abort"), train._TrainingResources(reader, torch.device("cpu"), True):
            raise RuntimeError("abort")
        self.assertEqual(gc.isenabled(), was_enabled)

    def test_hybrid_muon_online_alignment_and_mid_merge(self):
        a = options()
        m, layer = train.convert_student(self.teacher, a)
        opt, _ = train.build_optimizer(m, a)
        self.assertIsInstance(opt, HybridMuon)
        schedule = train.WSDCurriculum(a)
        align = train.TapAlignment(m, a.tap_loss_weights, layer, 13, 42)
        matrices = {id(p) for g in opt.param_groups if g.get("muon") for p in g["params"]}
        for name, p in m.named_parameters():
            if p.requires_grad:
                is_dec_mid_lora = name.startswith("decoders.") and name.endswith((".lora_a", ".lora_b"))
                expected = (
                    p.ndim == 2
                    and not is_dec_mid_lora
                    and (name.startswith(("converters.", "chunkers.", "dec_token_adapter."))
                         or name.endswith((".lora_a", ".lora_b")))
                )
                self.assertEqual(id(p) in matrices, expected, name)
        lora_enc_groups = [g for g in opt.param_groups if g["name"] == "lora_enc" and g.get("muon")]
        self.assertTrue(lora_enc_groups and all(g["peak"] == a.muon_lora_lr for g in lora_enc_groups))
        retired = [p for g in opt.param_groups if g["name"] == "lora_dec_mid" for p in g["params"]]
        self.assertTrue(retired)
        x = prepend_bos_tokens(torch.randint(97, (2, 16)), 1)
        for step in (0, schedule.p1b, schedule.p2, a.total_steps - 1):
            schedule.apply(m, opt, step)
            result = train.train_step(m, self.teacher, opt, [x], layer, 9, False, False, 1.,
                                      phase=schedule.phase, alignment=align, loss_mode="topk_bucket_kl",
                                      topk_kl=7)
            self.assertFalse(result["skipped"])
            if step == schedule.p1b:
                self.assertTrue(all("exp_avg" in opt.state[p] for p in retired))
            if step == schedule.p2:
                self.assertTrue(all(p not in opt.state for p in retired))
                self.assertTrue(any(g["name"] == "decoder_mid" for g in opt.adam.param_groups))
                self.assertAlmostEqual(train._loss_schedule(a, schedule, step)[2], .5)
        offsets, kind, beta = train._loss_schedule(a, schedule, step)
        self.assertEqual(kind, "skew_jsd")
        self.assertAlmostEqual(beta, .25)
        self.assertEqual(offsets, a.chunk_offset_weights_final)
        for g in opt.param_groups:
            self.assertAlmostEqual(g["lr"], .05 * g["peak"])
        z = torch.randn(4, 16)
        torch.testing.assert_close(orthogonalize(z), orthogonalize(z.T).T)

    def test_swa_mean_and_reversible_swap(self):
        model = nn.Linear(3, 5)
        model.bias.requires_grad_(False)
        avg = train.CooldownAverage()
        with torch.no_grad():
            for value in (1, 4, 7):
                model.weight.fill_(value)
                avg.update(model)
        self.assertEqual(set(avg.mean), {"weight"})
        self.assertEqual(avg.mean["weight"].device.type, "cpu")
        avg.swap(model)
        self.assertTrue((model.weight == 4).all())
        avg.swap(model)
        self.assertTrue((model.weight == 7).all())
