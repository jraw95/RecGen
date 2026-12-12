"""CPU contracts for optional Hopper training paths."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from recgen.config import TransformerBlockConfig
from recgen.layers import (
    LoRALinear, RotaryEmbedding, TransformerBlock, get_fused_kernel_status, set_fused_kernels,
)
from recgen.model import RecGenModel
from recgen.tiled_loss import _cce_bucket_kd, tiled_linear_ce_bucket_kd
from scripts.colab import train_qwen3_colab as trainer


def reference_ce(h, w, targets, *, reduction, return_lse, filter_eps, impl):
    assert (reduction, return_lse, filter_eps, impl) == ("none", True, None, "cce")
    logits = h @ w.T
    return nn.functional.cross_entropy(logits, targets, reduction="none"), logits.logsumexp(-1)


def legacy_ce(h, w, targets, **options):
    return reference_ce(h, w, targets, return_lse=True, **options)[0]


class FastStackTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(77)
        self.addCleanup(set_fused_kernels, False)
        self.cfg = TransformerBlockConfig(32, 48, 1, 4, 2, attention_bias=True,
                                          mlp_bias=True, qk_norm=True)
        self.rope = RotaryEmbedding(8, 16)

    def test_cpu_fallback(self):
        block = TransformerBlock(self.cfg)
        x = torch.randn(2, 8, 32)
        set_fused_kernels(False)
        self.assertFalse(get_fused_kernel_status()["enabled"])
        expected = block(x, self.rope)
        RecGenModel.set_fused_kernels(True)
        status = get_fused_kernel_status()
        self.assertTrue(status["enabled"])
        self.assertTrue(all(type(v) is bool for v in status.values()))
        with patch("recgen.layers._liger_op", side_effect=AssertionError):
            self.assertTrue(torch.equal(expected, block(x, self.rope)))

    def test_pack_forward_backward_and_keys(self):
        for bias in (True, False):
            self.cfg.attention_bias = self.cfg.mlp_bias = bias
            block = TransformerBlock(self.cfg)
            x = torch.randn(2, 8, 32, requires_grad=True)
            dy = torch.randn_like(x)
            keys = tuple(block.state_dict())
            leaves = (x, *block.parameters())
            y = block(x, self.rope)
            expected = torch.autograd.grad(y, leaves, dy)
            block.self_attn.enable_packed_projections = block.mlp.enable_packed_projections = True
            actual = block(x, self.rope)
            grads = torch.autograd.grad(actual, leaves, dy)
            self.assertEqual(keys, tuple(block.state_dict()))
            for a, b in zip((y, *expected), (actual, *grads)):
                torch.testing.assert_close(a, b, atol=1e-5, rtol=0)
            block.mlp.gate_proj = LoRALinear(block.mlp.gate_proj, 4)
            self.assertIsNotNone(torch.autograd.grad(block.mlp(x).sum(), block.mlp.gate_proj.lora_b)[0])

    def test_sparse_bucket_gradients(self):
        for vocab, extreme in ((71, False), (71, True), (70001, False)):
            h = torch.randn(7, 8) * 0.4
            w = torch.randn(vocab, 8) * 0.5
            ids = torch.stack([torch.randperm(vocab)[:5] for _ in h])
            ids[:, 0] = vocab - 1
            if extreme:
                h[0].zero_()
                h[0, 0] = 100
                w[-1, 0] = 3
            h.requires_grad_()
            w.requires_grad_()
            target = torch.randint(vocab, (7,))
            lp, tail = torch.randn(7, 5), torch.randn(7)
            lp[1, 2] = tail[1] = tail[3] = -torch.inf
            for ce, kl in ((0., 1.), (1., 0.), (1., 1.), (.25, 1.3)):
                inputs = (h, w, target, ids.int(), lp, tail, ce, kl)
                ref = tiled_linear_ce_bucket_kd(*inputs, tile_size=3)
                if kl == 0:
                    fast = tiled_linear_ce_bucket_kd(*inputs, tile_size=3, use_cce=True)
                else:
                    fast = _cce_bucket_kd(*inputs, 3, legacy_ce if ce == .25 else reference_ce)
                self.assertFalse(fast[1].requires_grad or fast[2].requires_grad)
                expected = torch.autograd.grad(ref[0], (h, w))
                actual = torch.autograd.grad(fast[0], (h, w))
                for a, b in zip((*ref, *expected), (*fast, *actual)):
                    torch.testing.assert_close(a, b, atol=1e-4, rtol=0)

    def test_flags_and_filter(self):
        args = trainer.parse_args([])
        self.assertEqual(args.fp8_recipe, "tensorwise")
        self.assertFalse(any((args.fp8_teacher, args.pack_projections, args.fused_kernels,
                              args.use_cce, args.bf16_sr)))
        for recipe in ("te", "rowwise", "tensorwise"):
            args = trainer.parse_args(["--fp8-recipe", recipe, "--fp8-teacher", "--use-cce"])
            self.assertEqual(args.fp8_recipe, recipe)
            self.assertTrue(args.fp8_teacher and args.use_cce)
        layer = nn.Linear(32, 48)
        self.assertTrue(trainer.fp8_backbone_module_filter(layer, "model.layers.0.mlp.up_proj"))
        for name in ("lm_head", "converters.0.layers.1", "encoders.0.layers.1.q_proj.base"):
            self.assertFalse(trainer.fp8_backbone_module_filter(layer, name))

    def test_te_export_and_strict_reload(self):
        class FakeLinear(nn.Linear):
            def __init__(self, *args, params_dtype, **kwargs):
                super().__init__(*args, dtype=params_dtype, **kwargs)

            def get_extra_state(self):
                return b"metadata"

            def set_extra_state(self, value):
                self.metadata = value

        m = nn.Module()
        m.layers = nn.ModuleList([nn.Linear(32, 32)])
        m.lm_head = nn.Linear(32, 32)
        original = m.state_dict()
        self.assertEqual(trainer._convert_te(m, SimpleNamespace(Linear=FakeLinear)), 1)
        self.assertEqual(original.keys(), m.state_dict().keys())
        self.assertEqual(original.keys(), trainer.export_merged_bf16_state_dict(m, False).keys())
        m.load_state_dict(original, strict=True)

    def test_mid_merge_cleanup_and_dynamic_group(self):
        m = nn.Module()
        m.decoders = nn.ModuleList([nn.Module()])
        mid = nn.Sequential(LoRALinear(nn.Linear(32, 32), 4))
        m.decoders[0].layers = nn.ModuleList([nn.Identity(), mid, nn.Identity()])
        m.lm_head = nn.Linear(32, 32)
        retired = [mid[0].lora_a, mid[0].lora_b]
        args = trainer.parse_args(["--optimizer", "adamw8bit", "--curriculum-mode", "wsd_12_48_40"])
        m.lm_head.requires_grad_(False)
        m.encoders = nn.ModuleList([nn.Linear(32, 32)])
        mock_bnb = SimpleNamespace(optim=SimpleNamespace(AdamW8bit=torch.optim.AdamW))
        with patch.dict("sys.modules", bitsandbytes=mock_bnb):
            opt, _ = trainer.build_optimizer(m, args)
        for p in retired:
            p.grad = torch.ones_like(p)
        opt.step()
        self.assertTrue(all(p in opt.state for p in retired))
        enc = m.encoders[0].weight
        opt.state[enc] = {"state1": torch.ones(8), "absmax1": torch.ones(1), "state2": torch.ones(8)}
        trainer.transition_p1b_to_p2(m, opt, args)
        self.assertFalse(opt.state[enc]["state1"].any() or opt.state[enc]["absmax1"].any())
        self.assertTrue(opt.state[enc]["state2"].all())
        self.assertTrue(all(p.grad is None and p not in opt.state for p in retired))
        self.assertEqual({g["name"] for g in opt.param_groups}, {"lora_enc" if args.adapt_mode == "lora" else "encoder", "decoder_mid"})
        mid(torch.ones(1, 32)).sum().backward()
        opt.step()
        self.assertIn(mid[0].weight, opt.state)
