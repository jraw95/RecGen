"""Numerical equivalence tests: HierGen, RecGen, Theorem 1, and zero re-encoding."""

from __future__ import annotations

import unittest

import torch

from photon.config import PhotonConfig
from photon.model import PhotonModel


class TestPhotonEquivalence(unittest.TestCase):
    def test_hiergen_streaming_matches_full_forward(self) -> None:
        """Prefill + step-by-step HierGen matches full forward pass within FP32 tolerance."""
        torch.manual_seed(10)
        for chunk_sizes in ((4,), (2, 2), (4, 4), (2, 2, 2)):
            cfg = PhotonConfig.toy(
                vocab_size=64, hidden_size=32, intermediate_size=64, chunk_sizes=chunk_sizes
            )
            model = PhotonModel(cfg)
            model.eval()

            B = cfg.meta_block_size
            seq_len = B * 4
            ids = torch.randint(0, cfg.vocab_size, (2, seq_len))

            with torch.no_grad():
                full_logits = model(ids, return_states=False).logits

            for prefix_len in (0, B, B * 2, B + 1):
                step_logits, state = model.score_stepwise(ids, prefix_len=prefix_len, mode="hiergen")
                start_tok = (prefix_len // B) * B
                ref = full_logits[:, start_tok:, :]
                max_err = (step_logits - ref).abs().max().item()
                self.assertLess(
                    max_err,
                    1e-4,
                    msg=f"HierGen mismatch for chunk_sizes={chunk_sizes}, prefix_len={prefix_len}: max_err={max_err}",
                )
                self.assertEqual(state.kv_cache.active_local_bytes, 0)

    def test_recgen_streaming_matches_full_recgen_rollout(self) -> None:
        """Prefill + step-by-step RecGen matches full forward(use_recgen_rollout=True)."""
        torch.manual_seed(20)
        for chunk_sizes in ((4,), (2, 2), (4, 4)):
            cfg = PhotonConfig.toy(
                vocab_size=64, hidden_size=32, intermediate_size=64, chunk_sizes=chunk_sizes
            )
            model = PhotonModel(cfg)
            model.eval()

            B = cfg.meta_block_size
            seq_len = B * 4
            ids = torch.randint(0, cfg.vocab_size, (2, seq_len))

            for prefix_blocks in (1, 2):
                with torch.no_grad():
                    rollout_logits = model(
                        ids,
                        return_states=False,
                        use_recgen_rollout=True,
                        recgen_prefix_blocks=prefix_blocks,
                    ).logits

                step_logits, state = model.score_stepwise(
                    ids, prefix_len=prefix_blocks * B, mode="recgen"
                )
                ref = rollout_logits[:, prefix_blocks * B :, :]
                max_err = (step_logits - ref).abs().max().item()
                self.assertLess(
                    max_err,
                    1e-4,
                    msg=f"RecGen rollout mismatch for chunk_sizes={chunk_sizes}, prefix_blocks={prefix_blocks}: {max_err}",
                )
                # Strict RecGen invariants: ZERO bottom-up re-encoding and ZERO lower-encoder KV cache!
                self.assertEqual(state.lower_encoder_calls, 0)
                for lvl_idx in range(cfg.num_levels - 1):
                    self.assertEqual(state.kv_cache.encoder_level_bytes(lvl_idx), 0)
                self.assertEqual(state.recgen_updates, 4 - prefix_blocks)
                self.assertEqual(state.kv_cache.top_level_seq_len(), 4)

    def test_theorem1_exactness_under_recursive_consistency(self) -> None:
        """Paper Theorem 1: when X_hat^(L-1) == X^(L-1), RecGen == HierGen == Full Forward."""
        torch.manual_seed(30)
        cfg = PhotonConfig.toy(
            vocab_size=64, hidden_size=32, intermediate_size=64, chunk_sizes=(4, 4)
        )
        model = PhotonModel(cfg)
        model.eval()

        B = cfg.meta_block_size
        ids = torch.randint(0, cfg.vocab_size, (1, B * 4))

        with torch.no_grad():
            full_out = model(ids, return_states=True)
            assert full_out.encoder_states is not None
            enc_bottleneck = full_out.encoder_states[cfg.num_levels - 1]  # X^(L-1)

        # Prefill 1 block in RecGen mode (discards lower encoder caches).
        state = model.prefill(ids[:, :B], mode="recgen")
        self.assertEqual(state.lower_encoder_calls, 0)
        self.assertEqual(state.kv_cache.encoder_level_bytes(0), 0)

        c_top = cfg.chunk_sizes[-1]
        rec_logits_list = []
        for g in range(1, 4):
            blk_ids = ids[:, g * B : (g + 1) * B]
            true_bottleneck_g = enc_bottleneck[:, g * c_top : (g + 1) * c_top, :]
            _, blk_logits, _ = model.decode_meta_block_recgen(
                state, forced_tokens=blk_ids, bottleneck_override=true_bottleneck_g
            )
            rec_logits_list.append(blk_logits)

        rec_logits = torch.cat(rec_logits_list, dim=1)
        ref_logits = full_out.logits[:, B:, :]
        max_err = (rec_logits - ref_logits).abs().max().item()
        self.assertLess(max_err, 1e-4)
        self.assertEqual(state.lower_encoder_calls, 0)

    def test_arbitrary_prompt_length_generate(self) -> None:
        """Generation works seamlessly for prompts not divisible by meta-block size B."""
        torch.manual_seed(40)
        cfg = PhotonConfig.toy(
            vocab_size=64, hidden_size=32, intermediate_size=64, chunk_sizes=(4, 4)
        )
        model = PhotonModel(cfg)
        model.eval()

        for prompt_len in (1, 3, 7, 16, 21):
            prompt = torch.randint(0, cfg.vocab_size, (1, prompt_len))
            for mode in ("recgen", "hiergen"):
                out_ids, state = model.generate(prompt, max_new_tokens=19, mode=mode, temperature=0.0)
                self.assertEqual(out_ids.shape, (1, prompt_len + 19))
                self.assertTrue(torch.equal(out_ids[:, :prompt_len], prompt))
                if mode == "recgen":
                    self.assertEqual(state.lower_encoder_calls, 0)
                    self.assertEqual(state.kv_cache.encoder_level_bytes(0), 0)

    def test_paper_600m_parameter_counts(self) -> None:
        """Verify chunker/converter exact parameter counts against Paper Table 9 (600M)."""
        cfg = PhotonConfig.paper_600m((4, 4))
        # Instantiate only the bridge modules (tiny RAM) to verify exact param math!
        from photon.layers import ContextChunker, ContextConverter

        chunker_l1 = ContextChunker(4, 416, 1664, mode="concat")
        chunker_l2 = ContextChunker(4, 1664, 1664, mode="linear")
        converter = ContextConverter(1664, 1664, prefix_len=2)

        self.assertEqual(sum(p.numel() for p in chunker_l1.parameters()), 0)
        self.assertEqual(sum(p.numel() for p in chunker_l2.parameters()), 11_083_904)
        self.assertEqual(sum(p.numel() for p in converter.parameters()), 5_541_120)
        self.assertEqual(cfg.meta_block_size, 16)

    def test_token_grounded_recgen_reflects_sampled_tokens(self) -> None:
        """With use_token_feedback=True, different sampled tokens in block g produce distinct X_{g+1}^(L)."""
        torch.manual_seed(77)
        cfg = PhotonConfig.toy(vocab_size=64, hidden_size=32, intermediate_size=64, chunk_sizes=(2, 2))
        cfg.use_token_feedback = True
        model = PhotonModel(cfg)
        with torch.no_grad():
            torch.nn.init.eye_(model.token_feedback_proj.weight)  # type: ignore[union-attr]
        model.eval()

        prompt = torch.randint(0, 64, (1, 4))
        blk_alice = torch.tensor([[1, 2, 3, 4]])
        blk_bob = torch.tensor([[10, 20, 30, 40]])

        st_a = model.prefill(prompt, mode="recgen")
        st_b = model.prefill(prompt, mode="recgen")
        model.decode_meta_block_recgen(st_a, forced_tokens=blk_alice)
        model.decode_meta_block_recgen(st_b, forced_tokens=blk_bob)

        diff = (st_a.current_top_state - st_b.current_top_state).abs().max().item()
        self.assertGreater(diff, 1e-3)
        self.assertEqual(st_a.lower_encoder_calls, 0)
        self.assertEqual(st_a.kv_cache.encoder_level_bytes(0), 0)


if __name__ == "__main__":
    unittest.main()
