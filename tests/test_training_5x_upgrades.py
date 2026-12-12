"""CPU unit tests for lossless/near-zero training 5x upgrades (Track 2):

1. Exact O(K)-tail algebraic Bucket-KL (`tiled_linear_ce_bucket_kd`) parity across T=1, T!=1,
   normal rows, ultra-confident rows, mixed tiles, zero-tail rows, and K==V.
2. Cache Schema v3: lossless 18-bit split IDs (V <= 262,144 incl. Nanbeige 166K & Qwen4 248K),
   fp8_e4m3fn clamped log-probs, and per-group int8 boundary hiddens (cos > 0.9998).
3. Offline teacher-cache training (`teacher=None`) & online `--loss-mode topk_bucket_kl`.
4. Strict FP8 backbone filter protecting embeddings, lm_head, bridges, norms, MTP, and LoRA.
5. Multi-source chat corpus fallback preventing exhaustion crashes on 100M+ corpora.
"""

from __future__ import annotations

import importlib.util
import math
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from recgen.config import LoRAConfig, TransformerBlockConfig
from recgen.convert import ConversionSpec, convert_from_toy_transformer
from recgen.model import VanillaCausalLM
from recgen.teacher_cache import (
    CACHE_SCHEMA_VERSION,
    CACHE_SCHEMA_VERSION_V3,
    CachedTeacherBatchIterator,
    build_memmap_corpus,
    build_teacher_cache,
    compute_teacher_topk_and_tail,
    pack_18bit_ids,
    pack_int8_groupwise,
    unpack_18bit_ids,
    unpack_int8_groupwise,
)
from recgen.tiled_loss import tiled_linear_ce_bucket_kd


def _load_colab_trainer_module():
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "colab" / "train_qwen3_colab.py"
    spec = importlib.util.spec_from_file_location("train_qwen3_colab_mod", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _ref_bucket_ce_kd(
    h: torch.Tensor,
    w: torch.Tensor,
    targets: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_lp: torch.Tensor,
    log_tail: torch.Tensor,
    ce_w: float,
    kl_w: float,
    temp: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    z = F.linear(h, w).float()
    log_q_1 = F.log_softmax(z, dim=-1)
    ce = F.nll_loss(log_q_1, targets) if ce_w > 0.0 else torch.zeros((), dtype=torch.float32)

    z_t = z / temp
    log_q = F.log_softmax(z_t, dim=-1)
    idx = topk_ids.long()
    k = idx.shape[1]
    v = z.shape[1]
    log_q_top = log_q.gather(1, idx)
    if k < v:
        z_masked = z_t.clone().scatter(1, idx, float("-inf"))
        lse_tail = torch.logsumexp(z_masked, dim=-1)
        lse_all = torch.logsumexp(z_t, dim=-1)
        log_q_tail = lse_tail - lse_all
    else:
        log_q_tail = torch.full((h.shape[0],), float("-inf"), dtype=torch.float32)

    lp_top = topk_lp.float()
    lp_tail = log_tail.float()
    has_tail = (k < v) & torch.isfinite(lp_tail) & torch.isfinite(log_q_tail)
    lp_tail_safe = torch.where(has_tail, lp_tail, torch.full_like(lp_tail, float("-inf")))
    lp_all = torch.cat([lp_top, lp_tail_safe.unsqueeze(1)], dim=1)
    lp_norm = lp_all - torch.logsumexp(lp_all, dim=-1, keepdim=True)
    lp_top_n = lp_norm[:, :k]
    lp_tail_n = lp_norm[:, k]
    p_top = lp_top_n.exp()
    p_tail = torch.where(has_tail, lp_tail_n.exp(), torch.zeros_like(lp_tail_n))

    kl_h = torch.where(p_top > 0.0, p_top * (lp_top_n - log_q_top), torch.zeros_like(p_top)).sum(dim=-1)
    kl_t = torch.where(has_tail & (p_tail > 0.0), p_tail * (lp_tail_n - log_q_tail), torch.zeros_like(p_tail))
    kl = (temp * temp) * (kl_h + kl_t).mean()
    comb = ce_w * ce + kl_w * kl
    return comb, ce.detach(), kl.detach()


class _DummyWordTokenizer:
    eos_token_id = 2
    vocab_size = 64

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [((ord(ch) % 58) + 3) for ch in text]


class TestTraining5xUpgrades(unittest.TestCase):
    def test_18bit_id_packing_nanbeige_and_qwen4_vocab(self) -> None:
        critical_ids = np.array(
            [
                [0, 1, 65535, 65536, 166100, 166143, 248319, 262143],
                [42, 131071, 131072, 196607, 196608, 200000, 248044, 151936],
            ],
            dtype=np.int32,
        )
        # Test exact multiple of 4 (K=8) and non-multiples of 4 (K=5, K=7)
        for k in (8, 7, 5, 1):
            sub = critical_ids[:, :k]
            lo, hi = pack_18bit_ids(sub)
            self.assertEqual(lo.dtype, np.dtype("<u2"))
            self.assertEqual(hi.dtype, np.uint8)
            self.assertEqual(hi.shape, (2, (k + 3) // 4))
            restored = unpack_18bit_ids(lo, hi)
            self.assertEqual(restored.dtype, np.int32)
            np.testing.assert_array_equal(restored, sub)

        # Out-of-range checks
        with self.assertRaises(ValueError):
            pack_18bit_ids(np.array([262144], dtype=np.int32))
        with self.assertRaises(ValueError):
            pack_18bit_ids(np.array([-1], dtype=np.int32))

    def test_int8_groupwise_boundary_quantization_accuracy(self) -> None:
        torch.manual_seed(17)
        x = torch.randn(4, 16, 256, dtype=torch.bfloat16) * 3.5
        # Include an all-zero row to verify zero-scale safety
        x[0, 0].zero_()
        q_np, s_np = pack_int8_groupwise(x, group_size=64)
        self.assertEqual(q_np.dtype, np.dtype("<i1"))
        self.assertEqual(s_np.dtype, np.dtype("<f2"))
        self.assertEqual(s_np.shape, (4, 16, 4))

        # Storage reduction vs BF16: (256*1 + 4*2) / (256*2) = 264 / 512 = 0.5156
        ratio = (q_np.nbytes + s_np.nbytes) / float(x.numel() * 2)
        self.assertLess(ratio, 0.55)

        rec = unpack_int8_groupwise(q_np, s_np, group_size=64, dtype=torch.bfloat16)
        self.assertEqual(rec.shape, x.shape)
        self.assertEqual(rec.dtype, torch.bfloat16)
        self.assertTrue(torch.isfinite(rec).all().item())
        self.assertEqual(float(rec[0, 0].abs().max().item()), 0.0)

        cos = F.cosine_similarity(x.float().reshape(-1, 256)[1:], rec.float().reshape(-1, 256)[1:], dim=-1)
        self.assertGreater(float(cos.min().item()), 0.9998)

    def test_bucket_kd_algebraic_exact_parity_all_regimes(self) -> None:
        torch.manual_seed(42)
        n, d, v = 10, 12, 37
        w_base = torch.randn(v, d) * 0.4
        h_base = torch.randn(n, d)
        # Make rows 2 and 7 ultra-confident (triggers rare_mask) while other rows are normal!
        h_base[2] = w_base[5] * 25.0
        h_base[7] = w_base[11] * 40.0
        targets = torch.randint(0, v, (n,))
        t_logits = torch.randn(n, v) * 1.5

        for temp in (1.0, 1.7):
            for top_k in (8, v):
                tk_ids, tk_lp, l_tail, _ = compute_teacher_topk_and_tail(t_logits, top_k=top_k, temperature=temp)
                # Make row 4 a zero-tail row when k < v to test mixed zero-tail & positive-tail!
                if top_k < v:
                    l_tail = l_tail.clone()
                    l_tail[4] = float("-inf")

                for ce_w, kl_w in ((1.0, 0.5), (0.0, 1.0), (1.0, 0.0)):
                    h_ref = h_base.clone().requires_grad_(True)
                    w_ref = w_base.clone().requires_grad_(True)
                    comb_ref, ce_ref, kl_ref = _ref_bucket_ce_kd(
                        h_ref, w_ref, targets, tk_ids, tk_lp, l_tail, ce_w=ce_w, kl_w=kl_w, temp=temp
                    )
                    if ce_w > 0.0 or kl_w > 0.0:
                        comb_ref.backward()

                    h_opt = h_base.clone().requires_grad_(True)
                    w_opt = w_base.clone().requires_grad_(True)
                    comb_opt, ce_opt, kl_opt = tiled_linear_ce_bucket_kd(
                        h_opt,
                        w_opt,
                        targets,
                        topk_ids=tk_ids,
                        topk_logprobs=tk_lp,
                        log_tail=l_tail,
                        ce_weight=ce_w,
                        kl_weight=kl_w,
                        temperature=temp,
                        tile_size=4,
                    )
                    comb_opt.backward()

                    self.assertAlmostEqual(float(comb_opt.item()), float(comb_ref.item()), places=5)
                    self.assertAlmostEqual(float(ce_opt.item()), float(ce_ref.item()), places=5)
                    if kl_w > 0.0:
                        self.assertAlmostEqual(float(kl_opt.item()), float(kl_ref.item()), places=5)
                    assert h_opt.grad is not None and w_opt.grad is not None
                    assert h_ref.grad is not None and w_ref.grad is not None
                    self.assertTrue(torch.isfinite(h_opt.grad).all().item())
                    self.assertTrue(torch.isfinite(w_opt.grad).all().item())
                    self.assertLess(float((h_opt.grad - h_ref.grad).abs().max().item()), 1e-4)
                    self.assertLess(float((w_opt.grad - w_ref.grad).abs().max().item()), 1e-4)

    def test_teacher_cache_v3_end_to_end_and_offline_train_step(self) -> None:
        torch.manual_seed(99)
        trainer_mod = _load_colab_trainer_module()
        tok = _DummyWordTokenizer()
        block_cfg = TransformerBlockConfig(
            hidden_size=64, intermediate_size=128, num_layers=4, num_attention_heads=4, num_key_value_heads=2
        )
        teacher = VanillaCausalLM(vocab_size=64, block_cfg=block_cfg).eval().requires_grad_(False)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            wt_file = tmp_p / "wiki.txt"
            wt_file.write_text(
                "\n".join(
                    f" = Article {i} = \n" + ("alpha beta gamma delta epsilon zeta eta theta " * 20)
                    for i in range(6)
                ),
                encoding="utf-8",
            )
            cdir = tmp_p / "corpus"
            build_memmap_corpus(cdir, tok, seq_len=32, max_tokens=256, wikitext_path=wt_file, min_chars=50)

            v2_dir = tmp_p / "cache_v2"
            v3_dir = tmp_p / "cache_v3"
            meta_v2 = build_teacher_cache(
                cdir,
                v2_dir,
                teacher,
                top_k=16,
                temperature=1.0,
                batch_size=2,
                logit_tile_size=16,
                boundary_layer_idx=2,
                meta_block_size=4,
                device="cpu",
                log_every=0,
                schema_version=CACHE_SCHEMA_VERSION,
            )
            meta_v3 = build_teacher_cache(
                cdir,
                v3_dir,
                teacher,
                top_k=16,
                temperature=1.0,
                batch_size=2,
                logit_tile_size=16,
                boundary_layer_idx=2,
                meta_block_size=4,
                device="cpu",
                log_every=0,
                schema_version=CACHE_SCHEMA_VERSION_V3,
                topk_logprobs_dtype="fp8_e4m3fn",
                boundary_dtype="int8_g64",
            )
            self.assertEqual(meta_v2["schema_version"], 2)
            self.assertEqual(meta_v3["schema_version"], 3)
            self.assertEqual(meta_v3["topk_ids_encoding"], "u18")
            self.assertEqual(meta_v3["topk_logprobs_dtype"], "fp8_e4m3fn")
            self.assertEqual(meta_v3["boundary_dtype"], "int8_g64")

            bytes_v2 = sum(f["byte_length"] for f in meta_v2["files"].values())
            bytes_v3 = sum(f["byte_length"] for f in meta_v3["files"].values())
            self.assertLess(bytes_v3, bytes_v2 * 0.65)

            it_v2 = CachedTeacherBatchIterator(v2_dir, batch_size=2, shuffle=False, verify_digests=True)
            it_v3 = CachedTeacherBatchIterator(v3_dir, batch_size=2, shuffle=False, verify_digests=True)
            b2 = next(it_v2)
            b3 = next(it_v3)
            self.assertTrue(torch.equal(b2.input_ids, b3.input_ids))
            self.assertTrue(torch.equal(b2.topk_ids, b3.topk_ids))
            self.assertTrue(torch.allclose(b2.log_tail, b3.log_tail, atol=1e-5))
            assert b2.boundary_hiddens is not None and b3.boundary_hiddens is not None
            b_cos = F.cosine_similarity(
                b2.boundary_hiddens.float().reshape(-1, 64),
                b3.boundary_hiddens.float().reshape(-1, 64),
                dim=-1,
            )
            self.assertGreater(float(b_cos.min().item()), 0.999)

            # Run a real offline train_step with teacher=None using the Schema v3 batch!
            spec = ConversionSpec(
                chunk_sizes=(4,),
                encoder_layers=(3,),
                decoder_layers=(1,),
                grounded_l1_recgen=True,
                boundary_biased_chunker=True,
                lora=LoRAConfig(enabled=True, rank=4, alpha=8.0),
            )
            student, _ = convert_from_toy_transformer(teacher, spec)
            opt = torch.optim.AdamW([p for p in student.parameters() if p.requires_grad], lr=1e-3)
            res = trainer_mod.train_step(
                student,
                teacher=None,
                opt=opt,
                gold_batches=[],
                layer=2,
                tile_size=16,
                shared_head=False,
                compile_t1=False,
                max_grad_norm=1.0,
                cached_batches=[b3],
            )
            self.assertFalse(res["skipped"])
            self.assertTrue(math.isfinite(res["loss"]))
            self.assertGreater(res["kl"], 0.0)
            self.assertGreater(res["boundary"], 0.0)

    def test_online_topk_bucket_kl_and_fp8_filter(self) -> None:
        torch.manual_seed(7)
        trainer_mod = _load_colab_trainer_module()
        from transformers import Qwen3Config, Qwen3ForCausalLM

        teacher = Qwen3ForCausalLM(
            Qwen3Config(
                vocab_size=64,
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=4,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=8,
                tie_word_embeddings=True,
            )
        ).eval().requires_grad_(False)
        args = trainer_mod.parse_args(
            [
                "--dry-run-toy",
                "--num-local-dec-layers",
                "2",
                "--adapt-mode",
                "full",
                "--loss-mode",
                "topk_bucket_kl",
                "--topk-kl",
                "8",
            ]
        )
        args.num_local_dec_layers = 2
        student, bnd_layer = trainer_mod.convert_student(teacher, args)

        # Verify FP8 module filter strictly targets encoder/decoder backbone linears and protects bridges/head
        allowed_names = [
            name for name, mod in student.named_modules() if trainer_mod.fp8_backbone_module_filter(mod, name)
        ]
        self.assertGreater(len(allowed_names), 0)
        for name in allowed_names:
            self.assertTrue(name.startswith(("encoders.", "decoders.", "early_token_decoder.")))
            for forbidden in ("lm_head", "embed", "chunkers", "converters", "dec_token_adapter", "mtp_drafter", "loop_norm"):
                self.assertNotIn(forbidden, name)
        self.assertFalse(trainer_mod.fp8_backbone_module_filter(student.lm_head, "lm_head"))
        self.assertFalse(trainer_mod.fp8_backbone_module_filter(nn.Linear(32, 32), "converters.0.proj"))
        self.assertFalse(trainer_mod.fp8_backbone_module_filter(nn.Linear(10, 32), "encoders.0.layers.0.mlp.up_proj"))

        # Verify online topk_bucket_kl train_step executes cleanly
        opt, _ = trainer_mod.build_optimizer(student, args)
        x = torch.randint(3, 60, (2, 16), dtype=torch.long)
        res = trainer_mod.train_step(
            student,
            teacher,
            opt,
            [x],
            layer=bnd_layer,
            tile_size=8,
            shared_head=False,
            compile_t1=False,
            max_grad_norm=1.0,
            loss_mode="topk_bucket_kl",
            topk_kl=8,
        )
        self.assertFalse(res["skipped"])
        self.assertTrue(math.isfinite(res["loss"]))
        self.assertTrue(math.isfinite(res["kl"]))

    def test_iter_chat_docs_falls_back_on_exhaustion(self) -> None:
        trainer_mod = _load_colab_trainer_module()

        def _fake_load(repo: str, *args, **kwargs):
            if repo == "yahma/alpaca-cleaned":
                return [
                    {"instruction": "Q1", "input": "", "output": "A1"},
                    {"instruction": "Q2", "input": "ctx", "output": "A2"},
                ]
            if repo == "HuggingFaceH4/ultrachat_200k":
                return [
                    {"messages": [{"role": "user", "content": "U1"}, {"role": "assistant", "content": "R1"}]},
                    {"messages": [{"role": "user", "content": "U2"}, {"role": "assistant", "content": "R2"}]},
                ]
            if repo == "Open-Orca/SlimOrca":
                return [
                    {"conversations": [{"from": "human", "value": "H1"}, {"from": "gpt", "value": "G1"}]}
                ]
            return None

        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(trainer_mod, "_try_load_hf_dataset", side_effect=_fake_load):
                docs = list(trainer_mod.iter_chat_docs(Path(tmp), tok=None))
        self.assertEqual(len(docs), 5)
        sources = [src for src, _ in docs]
        self.assertEqual(sources, ["alpaca_chatml", "alpaca_chatml", "ultrachat_chatml", "ultrachat_chatml", "slimorca_chatml"])


if __name__ == "__main__":
    unittest.main()
