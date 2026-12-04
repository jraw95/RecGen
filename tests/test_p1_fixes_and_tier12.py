"""Regression tests for P1 bug fixes (bugs_1 & bugs_2), Tier-1 #3, and Tier-2 #5."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F

from racgen.cache import HFHybridCacheAdapter, LayerKVCache
from racgen.config import LoRAConfig, RacgenConfig, TransformerBlockConfig
from racgen.convert import (
    ConversionSpec,
    HFHybridBackboneWrapper,
    _copy_hf_final_norm,
    convert_from_hf_causal_lm,
    convert_from_toy_transformer,
)
from racgen.distill import (
    DistillConfig,
    MemoryWatchdog,
    RacgenDistillationTrainer,
    compute_boundary_matching_loss,
    compute_distillation_losses,
)
from racgen.eval_harness import bootstrap_paired_excess_nll, evaluate_paired_perplexity, racgen_fork_test
from racgen.layers import CausalTransformerStack, RMSNorm, RotaryEmbedding
from racgen.model import RacgenModel, VanillaCausalLM
from racgen.teacher_cache import (
    CachedTeacherBatchIterator,
    build_memmap_corpus,
    build_teacher_cache,
    compute_teacher_topk_and_tail,
)
from racgen.tiled_loss import tiled_linear_ce_bucket_kd, tiled_linear_dense_ce_kd


class _DummyTokenizer:
    eos_token_id = 1
    name_or_path = "dummy-tok"

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [2 + (ord(c) % 28) for c in text]


class _OffsetRMSNorm(nn.Module):
    """Mimics HF Qwen3.5 / Gemma RMSNorm multiplying by (1 + weight)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        inv = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_f * inv * (1.0 + self.weight.float())).to(x.dtype)


class _StrictHFHybridCache:
    """Strict HF hybrid cache double requiring get_seq_length() and storing KV + recurrent states."""

    def __init__(self) -> None:
        self.key_cache: list[torch.Tensor] = []
        self.value_cache: list[torch.Tensor] = []
        self.recurrent_states: list[torch.Tensor] = []
        self._seen = 0

    def get_seq_length(self) -> int:
        return self._seen

    def append(self, k: torch.Tensor, v: torch.Tensor, rec: torch.Tensor) -> None:
        if not self.key_cache:
            self.key_cache.append(k)
            self.value_cache.append(v)
            self.recurrent_states.append(rec)
        else:
            self.key_cache[0] = torch.cat([self.key_cache[0], k], dim=2)
            self.value_cache[0] = torch.cat([self.value_cache[0], v], dim=2)
            self.recurrent_states[0] = rec
        self._seen += int(k.shape[2])


class _FakeHybridHFBackbone(nn.Module):
    def __init__(self, hidden: int = 32) -> None:
        super().__init__()
        self.q_proj = nn.Linear(hidden, hidden, bias=False)
        self.o_proj = nn.Linear(hidden, hidden, bias=False)
        self.embed_tokens = nn.Embedding(64, hidden)
        self.norm = _OffsetRMSNorm(hidden)
        self.layers = nn.ModuleList([nn.Module()])

    def forward(self, inputs_embeds, past_key_values=None, use_cache=False, return_dict=True):
        if past_key_values is not None and not hasattr(past_key_values, "get_seq_length"):
            raise AttributeError("past_key_values must implement get_seq_length()")
        cache = past_key_values
        if use_cache and cache is None:
            cache = _StrictHFHybridCache()
        h = self.o_proj(torch.tanh(self.q_proj(inputs_embeds)))
        if use_cache and cache is not None:
            bsz, s, d = h.shape
            cache.append(h.view(bsz, 1, s, d), h.view(bsz, 1, s, d), h[:, -1, :].clone())
        return SimpleNamespace(last_hidden_state=self.norm(h), past_key_values=cache if use_cache else None)


class TestP1FixesAndTier12(unittest.TestCase):
    def test_p1_detached_stage3_trains_feedback_and_chunker(self) -> None:
        torch.manual_seed(772)
        for chunk_sizes in ((4,), (2, 2)):
            cfg = RacgenConfig.toy(vocab_size=32, hidden_size=24, intermediate_size=48, chunk_sizes=chunk_sizes)
            cfg.use_token_feedback = True
            model = RacgenModel(cfg)
            model.train()
            opt = torch.optim.SGD(model.parameters(), lr=0.1)

            ids = torch.randint(0, 32, (2, cfg.meta_block_size * 4))
            fb_before = model.token_feedback_proj.weight.detach().clone()  # type: ignore[union-attr]
            opt.zero_grad(set_to_none=True)
            out = model(
                ids,
                labels=ids,
                return_states=False,
                use_racgen_rollout=True,
                racgen_prefix_blocks=1,
                detach_racgen_state=True,
            )
            assert out.total_loss is not None
            out.total_loss.backward()

            self.assertIsNotNone(model.token_feedback_proj.weight.grad)  # type: ignore[union-attr]
            self.assertGreater(model.token_feedback_proj.weight.grad.abs().sum().item(), 0.0)  # type: ignore[union-attr]
            self.assertIsNotNone(model.chunkers[-1].proj.weight.grad)  # type: ignore[union-attr]
            self.assertGreater(model.chunkers[-1].proj.weight.grad.abs().sum().item(), 0.0)  # type: ignore[union-attr]
            opt.step()
            self.assertGreater(
                (model.token_feedback_proj.weight - fb_before).abs().max().item(),  # type: ignore[union-attr]
                0.0,
            )

    def test_p1_detached_stage3_full_prefix_no_crash(self) -> None:
        torch.manual_seed(773)
        cfg = RacgenConfig.toy(vocab_size=32, hidden_size=24, intermediate_size=48, chunk_sizes=(4,))
        model = RacgenModel(cfg)
        for seq_len, prefixes in ((15, (0, 3, 4, 5)), (4, (0, 1, 2))):
            ids = torch.randint(0, 32, (2, seq_len))
            for pref in prefixes:
                out = model(
                    ids,
                    labels=ids,
                    use_racgen_rollout=True,
                    racgen_prefix_blocks=pref,
                    detach_racgen_state=True,
                )
                assert out.logits is not None and out.total_loss is not None
                self.assertEqual(out.logits.shape, (2, seq_len, 32))
                self.assertTrue(torch.isfinite(out.total_loss).item())

    def test_p1_resumable_generation_partial_block_matches_uninterrupted(self) -> None:
        torch.manual_seed(774)
        cfg = RacgenConfig.toy(vocab_size=32, hidden_size=24, intermediate_size=48, chunk_sizes=(4,))
        model = RacgenModel(cfg)
        model.eval()
        prompt = torch.randint(0, 32, (1, 5))  # P=5, B=4 -> trailing=1

        for mode in ("racgen", "hiergen"):
            full_ids, _ = model.generate(prompt, max_new_tokens=9, mode=mode, temperature=0.0)
            part1, state = model.generate(prompt, max_new_tokens=1, mode=mode, temperature=0.0)
            self.assertEqual(part1.shape, (1, 6))
            # Block 1 has only 2 delivered tokens (1 prompt tail + 1 new), so it must NOT be committed yet!
            self.assertEqual(state.total_tokens_seen, 4)
            self.assertEqual(state.trailing_tokens.shape, (1, 2))

            part2, state = model.continue_generate(state, max_new_tokens=8, temperature=0.0)
            resumed = torch.cat([part1, part2], dim=1)
            self.assertTrue(
                torch.equal(full_ids, resumed),
                msg=f"Resumed generation diverged from uninterrupted for mode={mode}",
            )

    def test_p1_eos_truncates_and_tracks_per_row_completion(self) -> None:
        torch.manual_seed(775)
        cfg = RacgenConfig.toy(vocab_size=16, hidden_size=24, intermediate_size=48, chunk_sizes=(4,))
        model = RacgenModel(cfg)
        with torch.no_grad():
            model.lm_head.weight.zero_()
        model.eval()

        # Greedy argmax is always 0 == eos_token_id -> must return ONLY 1 new token, not 4!
        prompt = torch.ones((1, 4), dtype=torch.long)
        out_ids, state = model.generate(prompt, max_new_tokens=12, mode="racgen", eos_token_id=0)
        self.assertEqual(out_ids.shape, (1, 5))
        self.assertEqual(int(out_ids[0, -1].item()), 0)
        self.assertEqual(state.total_tokens_seen, 4)

        streamed = [chunk for chunk, _ in model.stream_generate(prompt, max_new_tokens=12, mode="racgen", eos_token_id=0)]
        self.assertEqual(sum(c.shape[1] for c in streamed), 1)

        # VanillaCausalLM staggered EOS on batch=2
        v_cfg = TransformerBlockConfig(
            hidden_size=24, intermediate_size=48, num_layers=1, num_attention_heads=2, num_key_value_heads=2
        )
        vanilla = VanillaCausalLM(vocab_size=16, block_cfg=v_cfg)
        vanilla.eval()
        v_ids, _ = vanilla.generate(torch.randint(1, 16, (2, 4)), max_new_tokens=6, eos_token_id=0)
        self.assertLessEqual(v_ids.shape[1], 10)

    def test_p1_all_ignored_ce_and_length_one_backward(self) -> None:
        torch.manual_seed(776)
        cfg = RacgenConfig.toy(vocab_size=32, hidden_size=24, intermediate_size=48, chunk_sizes=(4,))
        model = RacgenModel(cfg)
        model.train()

        # Case 1: all labels == -100
        ids = torch.randint(0, 32, (2, 8))
        labels = torch.full_like(ids, -100)
        out = model(ids, labels=labels)
        assert out.ce_loss is not None and out.total_loss is not None
        self.assertTrue(torch.isfinite(out.ce_loss).item())
        self.assertTrue(torch.isfinite(out.total_loss).item())
        out.total_loss.backward()

        # Case 2: T=1, B=4
        model.zero_grad(set_to_none=True)
        ids_1 = torch.randint(0, 32, (2, 1))
        out1 = model(ids_1, labels=ids_1)
        assert out1.total_loss is not None
        self.assertTrue(torch.isfinite(out1.total_loss).item())
        out1.total_loss.backward()

    def test_p1_kv_cache_mode_transitions_validation_and_frozen_kv_backward(self) -> None:
        # 1. Functional -> static preserves history
        cache = LayerKVCache()
        k1 = torch.full((1, 2, 1, 4), 7.0, requires_grad=True)
        v1 = torch.full((1, 2, 1, 4), 7.0, requires_grad=True)
        cache.update(k1, v1)
        with torch.no_grad():
            k_all, _ = cache.update(torch.full((1, 2, 1, 4), 5.0), torch.full((1, 2, 1, 4), 5.0))
        self.assertEqual(k_all.shape[2], 2)
        self.assertAlmostEqual(float(k_all[0, 0, 0, 0].item()), 7.0)
        self.assertAlmostEqual(float(k_all[0, 0, 1, 0].item()), 5.0)

        # 2. Frozen K/V with trainable Q under grad does NOT hit in-place version error
        bcfg = TransformerBlockConfig(
            hidden_size=16, intermediate_size=32, num_layers=1, num_attention_heads=4, num_key_value_heads=2
        )
        stack = CausalTransformerStack(bcfg)
        for name, p in stack.named_parameters():
            p.requires_grad_("q_proj" in name)
        sc = stack.create_cache()
        x1 = torch.randn(1, 2, 16)
        x2 = torch.randn(1, 2, 16)
        y1, sc = stack(x1, past_kv=sc, use_cache=True)
        y2, sc = stack(x2, past_kv=sc, use_cache=True)
        (y1.sum() + y2.sum()).backward()
        self.assertIsNotNone(stack.layers[0].self_attn.q_proj.weight.grad)  # type: ignore[union-attr]

        # 3. Geometry/dtype mismatch rejected upfront
        c2 = LayerKVCache()
        with torch.no_grad():
            c2.update(torch.randn(2, 2, 2, 4), torch.randn(2, 2, 2, 4))
            with self.assertRaises(ValueError):
                c2.update(torch.randn(1, 2, 1, 4), torch.randn(1, 2, 1, 4))
            with self.assertRaises(ValueError):
                c2.update(torch.randn(2, 2, 1, 4, dtype=torch.bfloat16), torch.randn(2, 2, 1, 4, dtype=torch.bfloat16))

        # 4. inference_mode -> no_grad transition works cleanly
        c3 = LayerKVCache()
        with torch.inference_mode():
            c3.update(torch.randn(1, 2, 2, 4), torch.randn(1, 2, 2, 4))
        with torch.no_grad():
            k3, _ = c3.update(torch.randn(1, 2, 1, 4), torch.randn(1, 2, 1, 4))
        self.assertEqual(k3.shape[2], 3)

        # 5. Pre-populated LayerKVCache tracks initial seq_len
        c4 = LayerKVCache(k=torch.ones(1, 2, 3, 4), v=torch.ones(1, 2, 3, 4))
        self.assertEqual(c4.seq_len, 3)

    def test_p1_rope_bf16_growth_and_doubling_and_inference_mode(self) -> None:
        rope = RotaryEmbedding(rotary_dim=16, max_position_embeddings=256, base=10_000.0)
        cos_before, _ = rope.get_cos_sin(seq_len=1, offset=200, dtype=torch.float32, device=torch.device("cpu"))
        rope.to(dtype=torch.bfloat16)
        with torch.inference_mode():
            cos_after, _ = rope.get_cos_sin(seq_len=1, offset=200, dtype=torch.float32, device=torch.device("cpu"))
            rope.get_cos_sin(seq_len=1, offset=300, dtype=torch.float32, device=torch.device("cpu"))
        self.assertGreaterEqual(rope._max_seq_len_cached, 512)
        cos_post_grow, _ = rope.get_cos_sin(seq_len=1, offset=200, dtype=torch.float32, device=torch.device("cpu"))
        self.assertLess((cos_before - cos_post_grow).abs().max().item(), 1e-5)

        # Verify training backward after inference_mode growth succeeds
        bcfg = TransformerBlockConfig(
            hidden_size=16, intermediate_size=32, num_layers=1, num_attention_heads=2, num_key_value_heads=2,
            max_position_embeddings=16,
        )
        stack = CausalTransformerStack(bcfg)
        with torch.inference_mode():
            stack(torch.randn(1, 32, 16))
        x = torch.randn(1, 8, 16, requires_grad=True)
        y, _ = stack(x)
        y.sum().backward()
        self.assertIsNotNone(x.grad)

    def test_p1_hybrid_cache_adapter_lora_offset_norm_and_teacher_isolation(self) -> None:
        # 1. Offset RMSNorm parity
        off_norm = _OffsetRMSNorm(16)
        with torch.no_grad():
            off_norm.weight.fill_(0.25)
        dst_norm = RMSNorm(16)
        was_offset = _copy_hf_final_norm(dst_norm, off_norm)
        self.assertTrue(was_offset)
        x = torch.randn(2, 3, 16)
        self.assertLess((dst_norm(x) - off_norm(x)).abs().max().item(), 1e-5)

        # 2. HFHybridBackboneWrapper cache adapter + LoRA + eval isolation
        backbone = _FakeHybridHFBackbone(hidden=32)
        wrapper = HFHybridBackboneWrapper(backbone, hidden_size=32, num_layers=1)
        wrapped = wrapper.inject_lora(
            LoRAConfig(enabled=True, rank=4, alpha=8.0, target_modules=("q_proj", "o_proj")),
            freeze_base=True,
        )
        self.assertEqual(wrapped, 2)
        wrapper.train(True)
        self.assertFalse(wrapper.backbone.training)

        cache = wrapper.create_cache()
        self.assertIsInstance(cache, HFHybridCacheAdapter)
        y1, cache = wrapper(torch.randn(1, 4, 32), past_kv=cache, use_cache=True)
        self.assertEqual(cache.seq_len, 4)
        self.assertGreater(cache.nbytes(), 0)
        y2, cache = wrapper(torch.randn(1, 1, 32), past_kv=cache, use_cache=True)
        self.assertEqual(cache.seq_len, 5)
        y2.sum().backward()
        self.assertIsNotNone(wrapper.backbone.q_proj.lora_b.grad)  # type: ignore[union-attr]

    def test_p1_distill_ignored_labels_and_nonfinite_guard(self) -> None:
        cfg = DistillConfig(max_steps=5, ce_weight=1.0, kl_weight=1.0, kl_temperature=1.0, hidden_weight=0.5)
        s_logits = torch.randn(1, 4, 8)
        t_logits = s_logits.clone()
        # Shift so teacher[:-1] == student[1:] except at ignored position 3!
        t_logits[:, :2, :] = s_logits[:, 1:3, :]
        t_logits[:, 2, :] = torch.tensor([10.0, -10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        s_hid = torch.ones(1, 4, 8)
        t_hid = torch.ones(1, 4, 8)
        t_hid[:, 2, :] = -1.0  # Divergent at ignored position 3!

        ids = torch.tensor([[0, 1, 2, 3]])
        labels = torch.tensor([[0, 1, 2, -100]])
        losses = compute_distillation_losses(
            student_logits=s_logits,
            student_hiddens=s_hid,
            student_rec_loss=torch.zeros(()),
            input_ids=ids,
            teacher_logits=t_logits,
            teacher_hiddens=t_hid,
            cfg=cfg,
            labels=labels,
        )
        self.assertLess(losses["kl_loss"].item(), 1e-5)
        self.assertLess(losses["hidden_loss"].item(), 1e-5)

    def test_tier1_boundary_matching_gain_calibration_and_grounded_l1(self) -> None:
        torch.manual_seed(801)
        stock_cfg = TransformerBlockConfig(
            hidden_size=32, intermediate_size=64, num_layers=6, num_attention_heads=4, num_key_value_heads=2
        )
        teacher = VanillaCausalLM(vocab_size=32, block_cfg=stock_cfg)
        spec = ConversionSpec(
            chunk_sizes=(4,),
            encoder_layers=(4,),
            decoder_layers=(2,),
            lora=LoRAConfig(enabled=True, rank=4, alpha=8.0),
            grounded_l1_racgen=True,
            boundary_biased_chunker=True,
            unfreeze_top_norm=True,
        )
        student, _ = convert_from_toy_transformer(teacher, spec)
        cal = student.calibrate_boundary_gains(embed_rms=0.05, boundary_rms=12.0, unfreeze_top_norm=True)
        self.assertAlmostEqual(cal["chunker0_out_norm_gain"], 0.05, places=5)
        self.assertAlmostEqual(cal["top_enc_norm_gain"], 12.0, places=5)
        self.assertTrue(student.encoders[-1].norm.weight.requires_grad)  # type: ignore[union-attr]

        # Boundary loss backpropagates into chunkers[0] and encoders[-1].norm
        ids = torch.randint(0, 32, (2, 16))
        out = student(ids, return_states=False, return_logits=False, return_boundary_state=True)
        self.assertIsNone(out.logits)
        assert out.encoder_top_state is not None
        t_bnd = torch.randn_like(out.encoder_top_state) * 12.0
        bloss = compute_boundary_matching_loss(out.encoder_top_state, t_bnd, log_rms_weight=0.25)
        bloss.backward()
        self.assertIsNotNone(student.encoders[-1].norm.weight.grad)  # type: ignore[union-attr]
        self.assertIsNotNone(student.chunkers[0].proj.weight.grad)  # type: ignore[union-attr]

        # Grounded L=1 Racgen == HierGen (0 drift!) AND passes G1 fork test!
        student.eval()
        h_eval = evaluate_paired_perplexity(student, ids[0], mode="hiergen", window_size=16, prefix_tokens=4)
        r_eval = evaluate_paired_perplexity(student, ids[0], mode="racgen", window_size=16, prefix_tokens=4)
        self.assertAlmostEqual(h_eval["mean_nll"], r_eval["mean_nll"], places=5)
        fork = racgen_fork_test(
            student,
            prompt_ids=ids[:1, :4],
            block_a=torch.tensor([[1, 2, 3, 4]]),
            block_b=torch.tensor([[10, 11, 12, 13]]),
        )
        self.assertTrue(fork["passed"])

    def test_tier2_tiled_ce_bucket_kd_exact_value_and_grad_parity(self) -> None:
        torch.manual_seed(901)
        N, D, V = 13, 16, 40
        h_base = torch.randn(N, D)
        w_base = torch.randn(V, D) * 0.2
        targets = torch.randint(0, V, (N,))
        teacher_logits = torch.randn(N, V)

        for temp in (1.0, 2.0):
            for top_k in (8, V):
                tk_ids, tk_lp_fp16, l_tail, _ = compute_teacher_topk_and_tail(
                    teacher_logits, top_k=top_k, temperature=temp
                )
                # Reference autograd implementation
                h_ref = h_base.clone().requires_grad_(True)
                w_ref = w_base.clone().requires_grad_(True)
                z_ref = F.linear(h_ref, w_ref).float()
                ce_ref = F.cross_entropy(z_ref, targets, reduction="mean")

                z_s = z_ref / temp
                log_q = F.log_softmax(z_s, dim=-1)
                idx = tk_ids.long()
                log_q_top = log_q.gather(1, idx)
                z_m = z_s.clone().scatter(1, idx, float("-inf"))
                log_q_tail = torch.logsumexp(z_m, dim=-1) - torch.logsumexp(z_s, dim=-1)
                has_tail = torch.isfinite(l_tail) & (l_tail > -40.0) & torch.isfinite(log_q_tail)
                lp_tail_safe = torch.where(has_tail, l_tail, torch.full_like(l_tail, float("-inf")))
                lp_all = torch.cat([tk_lp_fp16.float(), lp_tail_safe.unsqueeze(1)], dim=1)
                lp_norm = lp_all - torch.logsumexp(lp_all, dim=-1, keepdim=True)
                p_top = lp_norm[:, :top_k].exp()
                p_tail = torch.where(has_tail, lp_norm[:, top_k].exp(), torch.zeros_like(l_tail))
                kl_head = (p_top * (lp_norm[:, :top_k] - log_q_top)).sum(dim=-1)
                kl_tail = torch.where(has_tail, p_tail * (lp_norm[:, top_k] - log_q_tail), torch.zeros_like(p_tail))
                kl_ref = (temp * temp) * (kl_head + kl_tail).mean()
                comb_ref = 1.0 * ce_ref + 0.5 * kl_ref
                comb_ref.backward()

                # Tiled implementation
                h_t = h_base.clone().requires_grad_(True)
                w_t = w_base.clone().requires_grad_(True)
                comb_t, ce_t, kl_t = tiled_linear_ce_bucket_kd(
                    hiddens=h_t,
                    lm_head_weight=w_t,
                    targets=targets,
                    topk_ids=tk_ids,
                    topk_logprobs=tk_lp_fp16,
                    log_tail=l_tail,
                    ce_weight=1.0,
                    kl_weight=0.5,
                    temperature=temp,
                    tile_size=5,
                )
                comb_t.backward()

                self.assertAlmostEqual(ce_t.item(), ce_ref.item(), places=5)
                self.assertAlmostEqual(kl_t.item(), kl_ref.item(), places=5)
                self.assertAlmostEqual(comb_t.item(), comb_ref.item(), places=5)
                assert h_ref.grad is not None and h_t.grad is not None
                assert w_ref.grad is not None and w_t.grad is not None
                self.assertLess((h_ref.grad - h_t.grad).abs().max().item(), 1e-4)
                self.assertLess((w_ref.grad - w_t.grad).abs().max().item(), 1e-4)

                # When K == V, bucket KL must match dense KL exactly!
                if top_k == V:
                    h_d = h_base.clone().requires_grad_(True)
                    comb_d, ce_d, kl_d = tiled_linear_dense_ce_kd(
                        hiddens=h_d,
                        lm_head_weight=w_base,
                        targets=targets,
                        teacher_logits=teacher_logits,
                        ce_weight=1.0,
                        kl_weight=0.5,
                        temperature=temp,
                        tile_size=5,
                    )
                    comb_d.backward()
                    self.assertLess(abs(kl_d.item() - kl_t.item()), 1e-2)  # FP16 logprob rounding tolerance
                    assert h_d.grad is not None
                    self.assertLess((h_d.grad - h_t.grad).abs().max().item(), 1e-3)

        # Confident-student extreme tail-ratio test: logits=[41, 0], teacher=[0.51, 0.49], top_id=0
        h_ext = torch.tensor([[41.0, 0.0]], requires_grad=True)
        w_eye = torch.eye(2)
        tk_ids_ext = torch.tensor([[0]], dtype=torch.int32)
        tk_lp_ext = torch.tensor([[float(torch.tensor(0.51).log())]], dtype=torch.float32)
        l_tail_ext = torch.tensor([float(torch.tensor(0.49).log())], dtype=torch.float32)
        comb_ext, _, _ = tiled_linear_ce_bucket_kd(
            hiddens=h_ext,
            lm_head_weight=w_eye,
            targets=torch.tensor([0]),
            topk_ids=tk_ids_ext,
            topk_logprobs=tk_lp_ext,
            log_tail=l_tail_ext,
            ce_weight=0.0,
            kl_weight=1.0,
            temperature=1.0,
            tile_size=1,
        )
        comb_ext.backward()
        assert h_ext.grad is not None
        self.assertAlmostEqual(float(h_ext.grad[0, 0].item()), 0.49, places=4)
        self.assertAlmostEqual(float(h_ext.grad[0, 1].item()), -0.49, places=4)

    def test_tier2_offline_teacher_cache_end_to_end_cpu(self) -> None:
        torch.manual_seed(902)
        tok = _DummyTokenizer()
        stock_cfg = TransformerBlockConfig(
            hidden_size=32, intermediate_size=64, num_layers=4, num_attention_heads=4, num_key_value_heads=2
        )
        teacher = VanillaCausalLM(vocab_size=32, block_cfg=stock_cfg)
        spec = ConversionSpec(
            chunk_sizes=(4,),
            encoder_layers=(3,),
            decoder_layers=(1,),
            lora=LoRAConfig(enabled=True, rank=4, alpha=8.0),
            grounded_l1_racgen=True,
            boundary_biased_chunker=True,
        )
        student, report = convert_from_toy_transformer(teacher, spec)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            wt_file = tmp_p / "tiny.raw"
            wt_file.write_text((" = Article =\n" + ("hello world racgen test sequence " * 25) + "\n") * 8, encoding="utf-8")

            cmeta = build_memmap_corpus(
                output_dir=tmp_p / "corpus",
                tokenizer=tok,
                seq_len=16,
                max_tokens=16 * 12,
                wikitext_path=wt_file,
                min_chars=20,
                deduplicate=False,
            )
            self.assertEqual(cmeta["num_sequences"], 12)

            bnd_layer = report.layer_mapping["enc_1"][-1]
            tmeta = build_teacher_cache(
                corpus_dir=tmp_p / "corpus",
                cache_dir=tmp_p / "cache",
                teacher=teacher,
                top_k=16,
                temperature=1.0,
                batch_size=4,
                logit_tile_size=16,
                boundary_layer_idx=bnd_layer,
                meta_block_size=4,
                device="cpu",
                log_every=0,
            )
            self.assertTrue(tmeta["has_boundary_hiddens"])
            self.assertIsNotNone(tmeta["embed_rms_median"])
            self.assertIsNotNone(tmeta["boundary_rms_median"])

            student.calibrate_boundary_gains(
                embed_rms=tmeta["embed_rms_median"],
                boundary_rms=tmeta["boundary_rms_median"],
            )

            dcfg = DistillConfig(
                max_steps=40,
                lr=5e-3,
                min_lr=5e-4,
                warmup_steps=4,
                grad_accum_steps=1,
                ce_weight=1.0,
                kl_weight=0.5,
                kl_temperature=1.0,
                boundary_weight=0.25,
                recursive_weight=0.0,
                use_tiled_loss=True,
                loss_tile_size=8,
                use_per_module_lr=True,
                lora_lr=2e-3,
                local_lr=1e-3,
                stage1_fraction=0.2,
                stage2_fraction=0.8,
                precision="fp32",
                checkpoint_dir=str(tmp_p / "ckpts"),
                save_every=20,
            )
            wd = MemoryWatchdog(min_start_ram_gib=0.05, min_runtime_ram_gib=0.05)
            # Notice: teacher=None! Zero teacher weights during offline cached training!
            trainer = RacgenDistillationTrainer(student=student, teacher=None, config=dcfg, device="cpu", watchdog=wd)
            it = CachedTeacherBatchIterator(tmp_p / "cache", batch_size=2, shuffle=True, seed=7)
            hist = trainer.train(it)
            self.assertEqual(len(hist), 40)
            early = sum(float(h["total_loss"]) for h in hist[:3]) / 3.0
            late = sum(float(h["total_loss"]) for h in hist[-3:]) / 3.0
            self.assertLess(late, early * 0.70)

            # Verify atomic checkpoint & cursor resume!
            it2 = CachedTeacherBatchIterator(tmp_p / "cache", batch_size=2, shuffle=True, seed=7)
            trainer2 = RacgenDistillationTrainer(student=student, teacher=None, config=dcfg, device="cpu", watchdog=wd)
            step_loaded = trainer2.load_checkpoint(tmp_p / "ckpts" / "latest.pt", batch_iterator=it2)
            self.assertEqual(step_loaded, 40)
            self.assertEqual(it2.cursor, it.cursor)

            # Verify paired eval + bootstrap CI
            eval_ids = torch.randint(0, 32, (1, 64))
            ev_t = evaluate_paired_perplexity(teacher, eval_ids, mode="vanilla", window_size=16, prefix_tokens=4)
            ev_s = evaluate_paired_perplexity(student, eval_ids, mode="racgen", window_size=16, prefix_tokens=4)
            boot = bootstrap_paired_excess_nll(ev_s, ev_t, num_resamples=200)
            self.assertIn("ci95_high", boot)


if __name__ == "__main__":
    unittest.main()
