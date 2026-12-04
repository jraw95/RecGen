"""Strict zero-future-leakage causality tests for PHOTON."""

from __future__ import annotations

import unittest

import torch

from photon.config import PhotonConfig
from photon.model import PhotonModel


class TestPhotonCausality(unittest.TestCase):
    def _assert_perturbation_causal(self, chunk_sizes: tuple[int, ...], seq_len: int) -> None:
        torch.manual_seed(42)
        cfg = PhotonConfig.toy(vocab_size=64, hidden_size=32, intermediate_size=64, chunk_sizes=chunk_sizes)
        model = PhotonModel(cfg)
        model.eval()

        base_ids = torch.randint(0, cfg.vocab_size, (1, seq_len))
        with torch.no_grad():
            base_logits = model(base_ids, return_states=False).logits

        # Test perturbations across meta-block boundaries, sub-chunk boundaries, and interior positions.
        probe_positions = sorted(
            {0, 1, seq_len // 3, seq_len // 2, seq_len - 2, seq_len - 1}
            | {min(seq_len - 1, cfg.chunk_sizes[0]), min(seq_len - 1, cfg.meta_block_size)}
        )
        for pos in probe_positions:
            mod_ids = base_ids.clone()
            mod_ids[0, pos] = (mod_ids[0, pos] + 7) % cfg.vocab_size
            with torch.no_grad():
                mod_logits = model(mod_ids, return_states=False).logits

            # logits[:, k] predicts input_ids[:, k] given input_ids[:, :k].
            # Therefore perturbing input_ids[:, pos] MUST NOT alter logits[:, :pos+1].
            max_diff = (base_logits[:, : pos + 1, :] - mod_logits[:, : pos + 1, :]).abs().max().item()
            self.assertEqual(
                max_diff,
                0.0,
                msg=f"Future leakage detected for chunk_sizes={chunk_sizes}, seq_len={seq_len}, pos={pos}: max_diff={max_diff}",
            )

    def test_causality_level1(self) -> None:
        self._assert_perturbation_causal((4,), seq_len=16)

    def test_causality_level2_2x2(self) -> None:
        self._assert_perturbation_causal((2, 2), seq_len=16)

    def test_causality_level2_4x4(self) -> None:
        self._assert_perturbation_causal((4, 4), seq_len=32)

    def test_causality_level3_2x2x2(self) -> None:
        self._assert_perturbation_causal((2, 2, 2), seq_len=24)

    def test_causality_non_divisible_lengths(self) -> None:
        """Internal right-padding for T not divisible by B must never leak into valid positions."""
        for seq_len in (5, 13, 19, 25):
            self._assert_perturbation_causal((4, 4), seq_len=seq_len)

    def test_sibling_subchunk_independence(self) -> None:
        """Within a meta-block, sibling sub-chunks decode in parallel with zero cross-chunk leakage."""
        torch.manual_seed(7)
        cfg = PhotonConfig.toy(vocab_size=64, hidden_size=32, intermediate_size=64, chunk_sizes=(4, 4))
        model = PhotonModel(cfg)
        model.eval()

        # Meta-block 1 is tokens [0..15]; Meta-block 2 is tokens [16..31] split into 4 chunks of 4:
        # [16..19], [20..23], [24..27], [28..31].
        base_ids = torch.randint(0, cfg.vocab_size, (1, 32))
        mod_ids = base_ids.clone()
        mod_ids[0, 16] = (mod_ids[0, 16] + 11) % cfg.vocab_size

        with torch.no_grad():
            base_logits = model(base_ids, return_states=False).logits
            mod_logits = model(mod_ids, return_states=False).logits

        # Sibling chunks [20..31] must be strictly unaffected by token 16!
        sibling_diff = (base_logits[:, 20:32, :] - mod_logits[:, 20:32, :]).abs().max().item()
        self.assertEqual(sibling_diff, 0.0)
        # Same chunk [17..19] CAN depend on token 16.
        same_chunk_diff = (base_logits[:, 17:20, :] - mod_logits[:, 17:20, :]).abs().max().item()
        self.assertGreater(same_chunk_diff, 0.0)

    def test_gradient_zero_future_leakage(self) -> None:
        """Autograd Jacobian check: d(logits[k]) / d(embeddings[s]) == 0 for all s >= k."""
        torch.manual_seed(123)
        cfg = PhotonConfig.toy(vocab_size=32, hidden_size=24, intermediate_size=48, chunk_sizes=(2, 2))
        model = PhotonModel(cfg)
        model.eval()

        ids = torch.randint(0, cfg.vocab_size, (1, 16))

        # Capture gradient w.r.t. the token embedding outputs via forward hook.
        captured: list[torch.Tensor] = []

        def _hook(_mod: torch.nn.Module, _inp: tuple, out: torch.Tensor) -> torch.Tensor:
            out.retain_grad()
            captured.append(out)
            return out

        handle = model.dec_embed.register_forward_hook(_hook)
        try:
            for target_pos in (0, 3, 4, 9, 15):
                captured.clear()
                model.zero_grad(set_to_none=True)
                logits = model(ids, return_states=False).logits
                logits[0, target_pos].sum().backward()

                # First call to dec_embed (tied with enc_embed) is encoder embedding of shape (1, 16, D).
                enc_emb_grad = captured[0].grad
                assert enc_emb_grad is not None
                future_enc_grad = enc_emb_grad[0, target_pos:, :].abs().max().item()
                self.assertEqual(
                    future_enc_grad,
                    0.0,
                    msg=f"Non-zero encoder gradient from future token at target_pos={target_pos}",
                )
        finally:
            handle.remove()


if __name__ == "__main__":
    unittest.main()
