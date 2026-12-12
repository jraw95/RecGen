"""CPU checks for exact runtime changes and opt-in long-context inference."""

import copy
from dataclasses import replace
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

from recgen import (
    ExactMemoryStore, LayerKVCache, QuantizedSparseLayerKVCache, RecGenConfig,
    RecGenModel, StaticRecGenKVCache, quest_topk_sparse_attention,
)
from recgen.layers import CausalTransformerStack, _continuation_attention, _split_flash_attention
from recgen.model import _verify_speculative_drafts


def _model(overlap=1):
    cfg = RecGenConfig.toy(
        vocab_size=32, hidden_size=32, intermediate_size=64, chunk_sizes=(4,),
        converter_prefix_lengths=(4,), decoder_layers=(2,), qk_norm=True,
    )
    return RecGenModel(replace(
        cfg, encoders=(replace(cfg.encoders[0], sliding_window=3, global_layer_indices=(1,)),),
        encoder_tap_layers=(0, 1), grounded_l1_recgen=True, decoder_overlap_tokens=overlap,
        early_token_layers=1, mtp_draft_steps=3, use_token_adapter=True,
    )).eval()


def _plain(model, state, blocks, **kwargs):
    return torch.cat([model.decode_meta_block_recgen(state, **kwargs)[0] for _ in range(blocks)], 1)


def _close(x, y):
    torch.testing.assert_close(x, y, atol=1e-5, rtol=0)


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(143)

    @torch.no_grad()
    def test_split_lse_and_window_against_explicit_mask(self):
        for n, m in ((2, 5), (11, 42), (5, 521)):
            q = torch.randn(2, 4, n, 8)
            k, v = torch.randn(2, 2, 2, m, 8)
            delta = torch.arange(m-n, m)[:, None] - torch.arange(m)
            for w in (None, 1, 4, m):
                mask = delta >= 0
                if w:
                    mask &= delta < w
                ref = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=True)
                _close(_continuation_attention(q, k, v, w, 0.), ref)
                if w is None:
                    split = _split_flash_attention(q, k, v)
                    if split is not None:
                        _close(split, ref)
                    with patch("recgen.layers._split_flash_attention", return_value=None):
                        _close(_continuation_attention(q, k, v, w, 0.), ref)

    @torch.no_grad()
    def test_rope_batched_ids_shared_once_and_causal_dispatch(self):
        stack = _model().decoders[0].bfloat16()
        ids = torch.tensor([[2, 8, 271], [12, 21, 4097]])
        rope = stack.rope
        cos, sin = rope.get_cos_sin(3, 0, torch.float32, ids.device, position_ids=ids)
        for i in range(2):
            for j in range(3):
                c, s = rope.get_cos_sin(1, int(ids[i, j]), torch.float32, ids.device)
                _close(cos[i, 0, j], c.flatten())
                _close(sin[i, 0, j], s.flatten())
        x = torch.randn(2, 3, 32).bfloat16()
        with patch.object(rope, "get_cos_sin", wraps=rope.get_cos_sin) as get, patch.object(
            F, "scaled_dot_product_attention", wraps=F.scaled_dot_product_attention
        ) as sdpa:
            batch = stack(x, position_ids=ids)[0]
            self.assertEqual(get.call_count, 1)
            self.assertTrue(all(call.kwargs["is_causal"] and call.kwargs["attn_mask"] is None
                                for call in sdpa.call_args_list))
        separate = torch.cat([stack(x[i:i+1], position_ids=ids[i])[0] for i in range(2)])
        _close(batch, separate)
        _close(stack(x)[0], stack(x, position_ids=torch.arange(3))[0])

    def test_final_prefix_trim_full_model_backward(self):
        for overlap, length in ((0, 16), (1, 16), (1, 32), (2, 32)):
            model = _model(overlap).train()
            if overlap and length == 32:
                model.init_bridges_manifold_preserving()
            model.decoders[0].gradient_checkpointing = True
            ref = copy.deepcopy(model)
            decoder = ref.decoders[0]
            original = decoder.forward

            def untrimmed(x, query_slice=slice(None), **kwargs):
                out, cache = original(x, **kwargs)
                return out[:, query_slice], cache

            ids = torch.randint(0, 32, (2, length))
            with patch.object(decoder, "forward", side_effect=untrimmed):
                full = ref(ids).logits
            shapes = []
            handle = model.decoders[0].layers[-1].mlp.register_forward_pre_hook(
                lambda mod, args: shapes.append(args[0].size(1))
            )
            trimmed = model(ids).logits
            handle.remove()
            self.assertEqual(shapes, [8] if overlap and length == 16 else [4])
            _close(trimmed, full)
            weights = torch.randn_like(full) / full.numel()
            (full * weights).sum().backward()
            (trimmed * weights).sum().backward()
            for a, b in zip(model.parameters(), ref.parameters()):
                _close(a.grad, b.grad)

    def test_slabbed_multilevel_prefill(self):
        for levels in ((4,), (2, 2), (2, 2, 2)):
            cfg = RecGenConfig.toy(hidden_size=32, intermediate_size=64, chunk_sizes=levels)
            model = RecGenModel(replace(cfg, encoders=tuple(
                replace(e, sliding_window=4, global_layer_indices=(e.num_layers - 1,))
                for e in cfg.encoders
            ))).eval()
            ids = torch.randint(0, 32, (2, 9 * cfg.meta_block_size + 1))
            for mode in ("hiergen", "recgen"):
                plain = model.prefill(ids, mode)
                slabs = model.prefill(ids, mode, slab_blocks=2)
                _close(slabs.current_top_state, plain.current_top_state)
                self.assertEqual(slabs.kv_cache.global_kv_bytes(), plain.kv_cache.global_kv_bytes())
                decode = getattr(model, "decode_meta_block_" + mode)
                _close(decode(slabs)[1], decode(plain)[1])

    @torch.no_grad()
    def test_ring_wrap_journal_partial_rollback_and_reappend(self):
        for w in (1, 3, 9):
            cache = LayerKVCache(window_size=w, rollback_slots=4)
            x = torch.randn(2, 2, 81, 8)
            end, ptr = 0, None
            for n in (16, 1, 2, 9, 3, 1, 7):
                slab = x[:, :, end:end+n]
                with patch("torch.cat", side_effect=AssertionError("ring must not concatenate")):
                    cache.update(slab, -slab, ordered=False)
                end += n
                if ptr is None:
                    ptr = cache._k_buf.data_ptr()
                self.assertEqual(ptr, cache._k_buf.data_ptr())
                self.assertEqual(cache._k_buf.size(2), w + 4)
                _close(cache.k, x[:, :, end-w:end])
                _close(cache.v, -x[:, :, end-w:end])
            with self.assertRaises(ValueError):
                cache.truncate(end - 5)
            for distance in (1, 4):
                cache.truncate(end - distance)
                _close(cache.k, x[:, :, end-distance-w:end-distance])
            y = torch.randn_like(x[:, :, :2])
            cache.update(y, -y)
            _close(cache.k, torch.cat((x[:, :, :end-4], y), 2)[:, :, -w:])

    def test_window_functional_grad_and_scratch_reuse(self):
        kv = LayerKVCache(window_size=3)
        x = torch.randn(2, 1, 12, 4, requires_grad=True)
        for slab in x.split(2, dim=2):
            kv.update(slab, slab)
        kv.v.sum().backward()
        _close(x.grad[:, :, -3:], torch.ones_like(x[:, :, -3:]))
        self.assertEqual(x.grad[:, :, :-3].count_nonzero(), 0)
        model = _model()
        state = model.prefill(torch.randint(0, 32, (4, 20)), speculative=True)
        self.assertIsInstance(state.kv_cache, StaticRecGenKVCache)
        model.decode_meta_block_recgen(state)
        def pointers():
            return [layer._k_buf.data_ptr() for s in (state.local_kv, state.early_kv) for layer in s.layers]
        original = pointers()
        model.decode_meta_block_recgen_mtp(state)
        model.decode_meta_block_recgen(state)
        self.assertEqual(original, pointers())
        self.assertEqual(state.local_kv.seq_len + state.early_kv.seq_len, 0)


class SpeculationTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(247)
        self.model = _model()

    def test_eos_and_vectorized_verification(self):
        drafts = torch.zeros(4, 3, dtype=torch.long)
        target = torch.triu(torch.ones(4, 4, dtype=torch.long))
        with patch.object(torch.Tensor, "item", side_effect=AssertionError("synchronization")):
            tokens, counts = _verify_speculative_drafts(drafts, F.one_hot(target).float(), None, 0., None, None)
        self.assertEqual(counts.tolist(), [0, 1, 2, 3])
        self.assertEqual(tokens.tolist(), [[1,-1,-1,-1], [0,1,-1,-1], [0,0,1,-1], [0,0,0,1]])
        out, done, stop = self.model._apply_eos_mask(target, torch.tensor([0,0,0,1]).bool(), 1)
        self.assertTrue(stop and done.all())
        self.assertEqual(out.tolist(), [[1,1,1], [0,1,1], [0,0,1], [1,1,1]])
        # Disjoint distributions force an exact residual draw.
        p = torch.tensor([-torch.inf, 0.]).expand(4, 4, 2)
        q = torch.tensor([1., 0.]).expand(4, 3, 2)
        tokens, counts = _verify_speculative_drafts(drafts, p, q, 1., None, None)
        self.assertTrue((tokens[:, 0] == 1).all() and (counts == 0).all())

    @torch.no_grad()
    def test_mtp_mixed_acceptance_only_retries_incomplete_rows(self):
        model = self.model
        for batch in (1, 4):
            prompt = torch.randint(0, 32, (batch, 32))
            ref, logits, hidden = model.decode_meta_block_recgen(model.prefill(prompt))
            drafts = model.final_norm(hidden)[:, :3].clone()
            for row in range(batch):
                if row < 3:
                    drafts[row, row] *= -1
            state = model.prefill(prompt)
            sizes = []
            hook = model.decoders[0].register_forward_pre_hook(lambda m, args: sizes.append(args[0].size(0)))
            with patch.object(model.mtp_drafter, "draft_from_boundary", return_value=drafts):
                tokens, actual, _ = model.decode_meta_block_recgen_mtp(state, strategy="boundary_mtp3")
            hook.remove()
            self.assertTrue(torch.equal(tokens, ref))
            _close(logits, actual)
            if batch == 4:
                self.assertEqual(state.mtp_accepted_tokens, 6)
                self.assertTrue(sizes[1:] and max(sizes[1:]) < batch)

    def test_parallel_tree_and_gate(self):
        for batch in (1, 4):
            prompt = torch.randint(0, 32, (batch, 24))
            ref = _plain(self.model, self.model.prefill(prompt), 1)
            paths = torch.stack(((ref+1) % 32, ref, (ref+3) % 32), 1)
            with patch.object(self.model.decoders[0], "forward", wraps=self.model.decoders[0].forward) as call:
                got = self.model.decode_meta_block_recgen_tree(self.model.prefill(prompt), paths)
                self.assertEqual(call.call_count, 1)
            self.assertTrue(torch.equal(ref, got))
            state = self.model.prefill(prompt)
            got = self.model.decode_meta_block_recgen_lookahead(state, ref.repeat(1, 2), confidence=.59)
            self.assertTrue(torch.equal(ref, got))
            self.assertEqual(state.recgen_updates, 1)

    def test_cross_block_success_and_both_rollback_points(self):
        for batch in (1, 4):
            prompt = torch.randint(0, 32, (batch, 32))
            plain = self.model.prefill(prompt)
            ref = _plain(self.model, plain, 2)
            continuation = _plain(self.model, plain, 1)
            for miss in (None, 0, 3, 4, 7):
                drafts = ref.clone()
                if miss is not None:
                    drafts[0, miss] = (drafts[0, miss] + 1) % 32
                state = self.model.prefill(prompt, speculative=miss is None)
                calls = state.top_encoder_calls
                got = self.model.decode_meta_block_recgen_lookahead(state, drafts, confidence=.9)
                self.assertTrue(torch.equal(got, ref))
                if miss is None:
                    self.assertEqual(state.top_encoder_calls - calls, 1)
                self.assertEqual(state.kv_cache.top_level_seq_len(), 10)
                self.assertTrue(torch.equal(_plain(self.model, state, 1), continuation))
                _close(state.current_top_state, plain.current_top_state)

    def test_suffix_hit_and_miss_seeded_target_sampling(self):
        for batch in (1, 4):
            base = torch.arange(16).expand(batch, -1)
            for prompt, blocks in ((base, 1), (torch.cat((base, base[:, :8]), 1), 2)):
                for temp in (0., .87):
                    args = dict(temperature=temp, top_k=10, top_p=.95)
                    torch.manual_seed(42)
                    ref = _plain(self.model, self.model.prefill(prompt), blocks, **args)
                    state = self.model.prefill(prompt, archive=True)
                    torch.manual_seed(42)
                    got = self.model.decode_meta_block_recgen_suffix(state, **args)
                    self.assertTrue(torch.equal(got, ref))
                    self.assertTrue(torch.equal(state.memory_stores[0].tokens, torch.cat((prompt, ref), 1)[0]))


class LongContextTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(351)

    def test_quest_needle_and_exact_storage(self):
        cache = QuantizedSparseLayerKVCache()
        k = torch.zeros(1, 2, 4096, 32, dtype=torch.bfloat16)
        v = torch.zeros_like(k)
        k[:, :, 351, 0] = 100
        v[:, :, 351] = 7
        cache.update(k, v)
        q = torch.zeros(1, 4, 1, 32, dtype=k.dtype)
        q[..., 0] = 8
        out, selected = quest_topk_sparse_attention(q, cache, return_indices=True)
        self.assertTrue((selected == 351).any(-1).all())
        self.assertEqual(selected.size(-1), 512)
        _close(out, torch.full_like(q, 7))
        expected = 2 * 2 * (4096 * (16 + 2 * 2) + 256 * 32 * 2)
        self.assertEqual(cache.allocated_nbytes(), expected)
        self.assertEqual(cache.nbytes(), expected)
        self.assertGreater((k.nbytes + v.nbytes) / expected, 2.5)

    def test_quest_incremental_causality_and_global_only(self):
        cache = QuantizedSparseLayerKVCache(page_size=4, group_size=4, top_k=8)
        k, v = torch.randn(2, 2, 2, 23, 8)
        q = torch.randn(2, 4, 23, 8)
        for a, b in ((0, 3), (3, 9), (9, 22), (22, 23)):
            cache.update(k[:, :, a:b], v[:, :, a:b])
        other = QuantizedSparseLayerKVCache(4, 4, 8)
        other.update(k, v)
        _close(cache.k_min[:, :, :6], other.k_min)
        _close(cache.k_max[:, :, :6], other.k_max)
        out, idx = quest_topk_sparse_attention(q, cache, return_indices=True)
        self.assertTrue((idx <= torch.arange(23)[:, None]).all())
        _close(out, quest_topk_sparse_attention(q, other))
        dense = F.scaled_dot_product_attention(
            q, other._unpack(other.k_packed, other.k_scale)[:, :, :23],
            other._unpack(other.v_packed, other.v_scale)[:, :, :23], is_causal=True, enable_gqa=True,
        )
        _close(dense, quest_topk_sparse_attention(q, cache, top_k=23))
        model = _model()
        state = model.prefill(torch.randint(0, 32, (2, 80)), sparse_top_k=16, slab_blocks=3)
        layers = state.kv_cache.encoder_caches[0].layers
        self.assertIsInstance(layers[0], LayerKVCache)
        self.assertIsInstance(layers[1], QuantizedSparseLayerKVCache)
        self.assertTrue(model.decode_meta_block_recgen(state)[1].isfinite().all())

    def test_exact_passkeys_100k_and_identifier_index(self):
        corpus = torch.randint(0, 32, (110_000,), dtype=torch.int32)
        keys = {}
        for i, pos in enumerate((0, 12345, 60000, 109991)):
            keys[pos] = [1000, i, 1002, 9, 8, 0, 2, 1, i]
            corpus[pos:pos+9] = torch.tensor(keys[pos])
        store = ExactMemoryStore(corpus[:12346])
        store.append(corpus[12346:])
        self.assertEqual(store.tokens.nbytes, 4 * len(corpus))
        self.assertEqual(store.tokens.device.type, "cpu")
        for pos, key in keys.items():
            spans = store.retrieve(key[:3], top_k=1)
            self.assertEqual(len(spans), 1)
            self.assertIn(tuple(key), map(tuple, spans[0].unfold(0, len(key), 1).tolist()))
            store.tag_identifier(str(pos), pos, pos + len(key))
            self.assertTrue(torch.equal(store.retrieve(str(pos))[0], store.retrieve(key)[0]))
        self.assertFalse(store.retrieve([2000]))

    def test_transient_recall_one_block_only(self):
        model = _model()
        prompt = torch.arange(24)[None]
        state = model.prefill(prompt, archive=True)
        self.assertTrue(state.inject_recall([7, 8, 9]))
        tokens, logits, _ = model.decode_meta_block_recgen(state)
        self.assertIsNone(state.recall_tokens)
        self.assertEqual(state.local_kv.seq_len, 0)
        ref = model.prefill(prompt)
        _, plain, _ = model.decode_meta_block_recgen(ref, forced_tokens=tokens)
        self.assertFalse(torch.equal(plain, logits))
        _close(model.decode_meta_block_recgen(state)[1], model.decode_meta_block_recgen(ref)[1])


if __name__ == "__main__":
    unittest.main()
