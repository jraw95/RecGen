"""CPU contracts for Schedule C, including the live optimizer handoff."""

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
from torch import nn
from transformers import Qwen3Config, Qwen3ForCausalLM

from recgen.layers import LoRALinear
from recgen.teacher_cache import CachedTeacherBatchIterator, build_memmap_corpus, build_teacher_cache
from scripts.colab import train_qwen3_colab as trainer


def args(*extra):
    return trainer.parse_args([
        "--curriculum-mode", "wsd_12_48_40", "--device", "cpu",
        "--adapt-mode", "lora", "--lora-rank", "4", "--lora-alpha", "8",
        "--p1b-mid-lora-rank", "4", "--p1b-mid-lora-alpha", "8",
        "--num-local-dec-layers", "4", "--early-token-layers", "1",
        "--total-steps", "10", "--batch-size", "2", "--seq-len", "16",
        "--stage2-seq-len", "32", "--onpolicy-prompt-len", "8", "--onpolicy-gen-len", "4",
        "--no-compile-t1", "--no-log-samples", "--loss-tile-size", "16",
        *extra,
    ])


def toy_teacher():
    return Qwen3ForCausalLM(Qwen3Config(
        vocab_size=97, hidden_size=64, intermediate_size=96, num_hidden_layers=6,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16, tie_word_embeddings=True,
    )).eval().requires_grad_(False)


class TestSolutionE(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(123)

    def test_merge_nonzero_delta_and_bias(self):
        for dtype in (torch.float32, torch.bfloat16):
            layer = LoRALinear(nn.Linear(32, 48, dtype=dtype), 4, 8)
            with torch.no_grad():
                layer.lora_b.normal_(std=0.1)
            x = torch.randn(4, 32, dtype=dtype)
            expected = layer(x)
            merged = layer.merge_to_linear()
            self.assertIs(type(merged), nn.Linear)
            self.assertTrue(torch.equal(merged.bias, layer.base.bias))
            weight = layer.base.weight.float() + 2 * (layer.lora_b.float() @ layer.lora_a.float())
            self.assertTrue(torch.equal(merged.weight, weight.to(dtype)))
            torch.testing.assert_close(merged(x), expected, atol=0 if dtype == torch.bfloat16 else 1e-5, rtol=0)

    def test_schedule_defaults_and_adaptive_bounds(self):
        self.assertFalse(trainer.parse_args([]).per_group_grad_clip)
        self.assertTrue(args().per_group_grad_clip)
        self.assertFalse(args("--no-per-group-grad-clip").per_group_grad_clip)
        a = args("--total-steps", "6104", "--p1a-adaptive-ema")
        schedule = trainer.WSDCurriculum(a)
        self.assertEqual(schedule.p1b, int(6104 * 0.15))
        schedule.phase = "p1a"
        for step in range(1, 526):
            schedule.observe(step, dict(boundary=0.24, grad_norm=1.5, skipped=False))
        self.assertEqual(schedule.p1b, 525)
        self.assertEqual(schedule.p2, round(6104 * 0.60))

    def test_clip_groups_independently(self):
        bridge, decoder = nn.Parameter(torch.zeros(1)), nn.Parameter(torch.zeros(1))
        opt = torch.optim.AdamW([{"params": [bridge]}, {"params": [decoder]}])
        bridge.grad = torch.tensor([0.25])
        decoder.grad = torch.tensor([100.0])
        norm = trainer.clip_optimizer_groups(opt, 1.0, torch.device("cpu"))
        self.assertAlmostEqual(norm.item(), (100 ** 2 + 0.25 ** 2) ** 0.5, places=5)
        self.assertEqual(bridge.grad.item(), 0.25)
        self.assertAlmostEqual(decoder.grad.item(), 1.0, places=5)

    def test_short_decoder_and_full_encoder(self):
        a = args("--adapt-mode", "full", "--num-local-dec-layers", "3")
        m, _ = trainer.convert_student(toy_teacher(), a)
        schedule = trainer.WSDCurriculum(a)
        opt, _ = trainer.build_optimizer(m, a)
        schedule.apply(m, opt, 0)
        self.assertTrue(all(p.requires_grad for p in m.encoders.parameters()))
        schedule.apply(m, opt, schedule.p1b)
        self.assertFalse(any(p.requires_grad for p in m.encoders.parameters()))
        self.assertTrue(all(p.requires_grad for p in m.decoders.parameters()))
        self.assertFalse(any(isinstance(mod, LoRALinear) for mod in m.modules()))
        lrs = schedule.apply(m, opt, schedule.p2)
        self.assertNotIn("decoder_mid", lrs)
        self.assertTrue(all(p.requires_grad for p in m.encoders.parameters()))

    def test_gradients_fast_paths_and_optimizer_transition(self):
        a = args("--total-steps", "100", "--encoder-tap-layers", "0,1", "--mtp-draft-steps", "2")
        teacher = toy_teacher()
        m, layer = trainer.convert_student(teacher, a)
        opt, _ = trainer.build_optimizer(m, a)
        schedule = trainer.WSDCurriculum(a)
        x = torch.randint(0, 97, (2, 16))
        deep = m.decoders[0].layers
        seen = []
        encoder_grad = []
        for mod in (m.decoders[0], m.early_token_decoder, m.lm_head, teacher.lm_head, m.converters[0]):
            mod.register_forward_hook(lambda mod, *_: seen.append(mod))
        m.encoders[0].register_forward_hook(lambda *_: encoder_grad.append(torch.is_grad_enabled()))

        def update():
            return trainer.train_step(m, teacher, opt, [x], layer, 16, True, False, 1.0,
                                      phase=schedule.phase, per_group_grad_clip=True)

        losses = []
        for step in range(schedule.p1b):
            schedule.apply(m, opt, step)
            result = update()
            self.assertEqual(result["loss"], result["boundary"])
            losses.append(result["loss"])
        self.assertLess(losses[-1], losses[0])
        self.assertFalse(seen)
        self.assertTrue(all(encoder_grad))
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in m.chunkers.parameters()))
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0
                            for name, p in m.encoders.named_parameters() if name.endswith("lora_b")))
        self.assertTrue(all(p.grad is None for p in m.decoders.parameters()))
        resumed = {p: opt.state[p]["exp_avg_sq"].clone() for p in opt.state}
        self.assertTrue(any(opt.state[p]["exp_avg"].count_nonzero() for p in resumed))

        schedule.apply(m, opt, schedule.p1b)
        result = update()
        self.assertGreater(result["mtp"], 0)
        self.assertFalse(encoder_grad[-1])
        self.assertTrue(all(p.grad is None for p in resumed))
        self.assertTrue(all(mod in seen for mod in (m.decoders[0], m.early_token_decoder, m.converters[0])))
        for block in (deep[0], deep[-1], m.early_token_decoder.layers[0]):
            self.assertGreater(block.self_attn.q_proj.weight.grad.abs().sum(), 0)
        adapter = deep[1].self_attn.q_proj
        self.assertIsInstance(adapter, LoRALinear)
        self.assertIsNone(adapter.base.weight.grad)
        self.assertGreater(adapter.lora_b.grad.abs().sum(), 0)
        exported = trainer.export_merged_bf16_state_dict(m)
        self.assertFalse(any("lora_" in k or ".base." in k for k in exported))
        self.assertTrue(torch.equal(exported["decoders.0.layers.1.self_attn.q_proj.weight"],
                                    adapter.merged_weight().bfloat16()))

        @torch.no_grad()
        def ce():
            h, _, _ = trainer.student_forward_packed(m, x, frozen_encoder=schedule.phase == "p1b")
            return nn.functional.cross_entropy(m.lm_head(h[:, 1:]).flatten(0, 1), x[:, 1:].flatten()).item()

        before = ce()
        lrs = schedule.apply(m, opt, schedule.p2)
        self.assertLess(abs(ce() - before), 1e-4)
        self.assertAlmostEqual(lrs["decoder_mid"], a.lr_decoder * 1.35 / 2)
        self.assertAlmostEqual(lrs["decoder_iface"], a.lr_decoder)
        self.assertNotIn(adapter.lora_b, opt.state)
        self.assertNotIn("lora_dec_mid", lrs)
        for p, variance in resumed.items():
            self.assertTrue(p.requires_grad)
            self.assertEqual(opt.state[p]["exp_avg"].count_nonzero(), 0)
            self.assertTrue(torch.equal(opt.state[p]["exp_avg_sq"], variance))
        merged = deep[1].self_attn.q_proj
        self.assertIs(type(merged), nn.Linear)
        self.assertTrue(trainer.fp8_backbone_module_filter(merged, "decoders.0.layers.1.self_attn.q_proj"))
        self.assertTrue(all(p.requires_grad for p in deep[1].parameters()))
        self.assertEqual({g["weight_decay"] for g in opt.param_groups if g["name"] == "decoder_mid"},
                         {0.0, a.weight_decay})
        old = merged.weight.detach().clone()
        update()
        self.assertFalse(torch.equal(old, merged.weight))
        self.assertTrue(encoder_grad[-1])
        lrs = schedule.apply(m, opt, a.total_steps - 1)
        for g in opt.param_groups:
            self.assertAlmostEqual(lrs[g["name"]], g["peak"] * 0.05)

    def test_four_phases_online_and_offline(self):
        for mode in ("dense_kl", "topk_bucket_kl", "cache_v2", "cache_v3"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
                root = Path(tmp)
                offline = mode.startswith("cache")
                options = ["--teacher-cache-dir", str(root / "cache")] if offline else ["--loss-mode", mode]
                a = args("--output-dir", str(root), *options)
                teacher = toy_teacher()
                m, layer = trainer.convert_student(teacher, a)
                tok = trainer._ToyTokenizer()
                stream = cache = None
                if offline:
                    file = root / "wiki.txt"
                    file.write_text(" = Training = \n" + "alpha beta gamma delta " * 30)
                    build_memmap_corpus(root / "data", tok, 16, 320, wikitext_path=file)
                    fmt = dict(boundary_dtype="int8_g64", topk_logprobs_dtype="fp8_e4m3fn") if mode == "cache_v3" else {}
                    build_teacher_cache(root / "data", a.teacher_cache_dir, teacher, top_k=16, batch_size=2,
                                        boundary_layer_idx=layer, device="cpu", log_every=0,
                                        schema_version=int(mode[-1]), **fmt)
                    cache = CachedTeacherBatchIterator(a.teacher_cache_dir, batch_size=2)
                else:
                    corpus = root / "rows.int32"
                    np.random.default_rng(42).integers(0, 97, (32, 32), dtype=np.int32).tofile(corpus)
                    stream = trainer.FlexStream(corpus, row_len=32, seq_len=16, seed=42)
                summary = trainer.run_training(m, None if offline else teacher, layer, stream, stream, tok,
                                               {}, a, torch.device("cpu"), cache_iter=cache)
                records = [json.loads(row) for row in (root / "metrics.jsonl").read_text().splitlines()]
                self.assertEqual([r["phase"] for r in records], ["p1a"] + ["p1b"] * 5 + ["p2a"] * 2 + ["p2b"] * 2)
                self.assertTrue(all(not r["skipped"] for r in records))
                self.assertGreater(records[0]["boundary"], 0)
                self.assertGreater(records[1]["kl"], 0)
                self.assertTrue(all(r["onpolicy_tokens"] == 0 for r in records[:8]))
                self.assertEqual(summary["onpolicy_rollout_calls"], 0 if offline else 1)
                self.assertEqual(records[-1]["seq_len"], 16 if offline else 32)
                ckpt = root / "final_nonembed_bf16.pt"
                state = torch.load(ckpt, map_location="cpu", weights_only=True)
                self.assertTrue(all(t.dtype == torch.bfloat16 for t in state.values()))
                self.assertFalse(trainer.STRIPPED_EMBED_KEYS.intersection(state))
                self.assertFalse(any("lora_" in k or ".base." in k for k in state))
                a.init_from_ckpt = ckpt
                a.adapt_mode = "full"
                a.curriculum_mode = "cosine_standard"
                restored, _ = trainer.convert_student(teacher, a)
                self.assertTrue(all(torch.equal(restored.state_dict()[k], v.float()) for k, v in state.items()))
