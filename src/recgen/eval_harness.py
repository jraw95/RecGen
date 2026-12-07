"""Paired perplexity evaluation harness, bootstrap CIs, and RecGen fork test."""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Literal

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from recgen.model import RecGenModel, VanillaCausalLM


def _token_ids_sha256(token_ids: torch.Tensor) -> str:
    arr = token_ids.detach().cpu().to(torch.int32).contiguous().numpy()
    return hashlib.sha256(arr.astype("<i4", copy=False).tobytes()).hexdigest()


def compute_target_alignment_sha256(
    corpus_sha256: str,
    input_shape: list[int] | tuple[int, ...],
    window_size: int,
    prefix_tokens: int,
    target_intervals: list[list[int]] | list[tuple[int, int]],
) -> str:
    """Canonical fingerprint of the exact scored target positions across all windows."""
    payload = {
        "corpus_sha256": str(corpus_sha256),
        "input_shape": [int(x) for x in input_shape],
        "window_size": int(window_size),
        "prefix_tokens": int(prefix_tokens),
        "eval_start": max(1, int(prefix_tokens)),
        "target_intervals": [[int(a), int(b)] for a, b in target_intervals],
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


@torch.no_grad()
def evaluate_paired_perplexity(
    model: nn.Module,
    token_ids: torch.Tensor,
    mode: Literal["stock_hf", "vanilla", "hiergen", "recgen"],
    window_size: int = 512,
    prefix_tokens: int = 32,
) -> dict[str, Any]:
    """Evaluate Stock, HierGen, or RecGen on the EXACT same windows and post-prefix targets.

    In every window `chunk = token_ids[:, start : end]`:
      - Targets scored are `chunk[:, eval_start:]` where `eval_start = max(1, prefix_tokens)`.
      - For `recgen`, `prefix_tokens` must be a multiple of `model.meta_block_size` (e.g., 32
        is compatible with B=4, 8, 16, 32).
      - Partial final windows with at least 1 valid post-prefix target are ALWAYS scored.
      - Raises ValueError if zero targets are scored (never returns fake PPL=1.0).
    """
    if token_ids.dim() == 1:
        token_ids = token_ids.unsqueeze(0)
    if window_size < 2:
        raise ValueError(f"window_size must be >= 2, got {window_size}")
    if prefix_tokens < 0 or prefix_tokens >= window_size:
        raise ValueError(f"prefix_tokens ({prefix_tokens}) must be in [0, window_size={window_size})")

    eval_start = max(1, int(prefix_tokens))
    if mode == "recgen":
        if not isinstance(model, RecGenModel):
            raise TypeError("mode='recgen' requires a RecGenModel")
        B = model.meta_block_size
        if prefix_tokens % B != 0:
            raise ValueError(
                f"prefix_tokens ({prefix_tokens}) must be divisible by meta_block_size ({B}) for paired RecGen eval"
            )
        prefix_blocks = prefix_tokens // B
    else:
        prefix_blocks = 0

    model.eval()
    total_nll = 0.0
    total_count = 0
    window_nlls: list[float] = []
    window_counts: list[int] = []
    window_starts: list[int] = []
    target_intervals: list[list[int]] = []
    seq_len = int(token_ids.shape[1])

    for start in range(0, seq_len - 1, window_size):
        end = min(seq_len, start + window_size)
        chunk = token_ids[:, start:end]
        if chunk.shape[1] <= eval_start:
            continue

        if mode == "stock_hf":
            out = model(input_ids=chunk, use_cache=False)
            logits = out.logits[:, eval_start - 1 : -1, :].float()
        elif mode == "vanilla":
            out_v = model(chunk, use_cache=False)
            logits = out_v["logits"][:, eval_start - 1 : -1, :].float()
        elif mode == "hiergen":
            assert isinstance(model, RecGenModel)
            out_p = model(chunk, labels=None, return_states=False)
            assert out_p.logits is not None
            logits = out_p.logits[:, eval_start:, :].float()
        elif mode == "recgen":
            assert isinstance(model, RecGenModel)
            out_p = model(
                chunk,
                labels=None,
                return_states=False,
                use_recgen_rollout=True,
                recgen_prefix_blocks=prefix_blocks,
                detach_recgen_state=False,
            )
            assert out_p.logits is not None
            logits = out_p.logits[:, eval_start:, :].float()
        else:
            raise ValueError(f"Unknown mode: {mode}")

        targets = chunk[:, eval_start:]
        nll = float(
            F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                targets.reshape(-1),
                reduction="sum",
            ).item()
        )
        cnt = int(targets.numel())
        total_nll += nll
        total_count += cnt
        window_nlls.append(nll)
        window_counts.append(cnt)
        window_starts.append(int(start))
        target_intervals.append([int(start + eval_start), int(end)])

    if total_count == 0:
        raise ValueError(
            f"Zero evaluation targets scored (seq_len={seq_len}, window_size={window_size}, prefix_tokens={prefix_tokens})."
        )

    mean_nll = total_nll / float(total_count)
    corpus_sha = _token_ids_sha256(token_ids)
    alignment_sha = compute_target_alignment_sha256(
        corpus_sha256=corpus_sha,
        input_shape=list(token_ids.shape),
        window_size=int(window_size),
        prefix_tokens=int(prefix_tokens),
        target_intervals=target_intervals,
    )
    return {
        "mode": mode,
        "ppl": math.exp(mean_nll),
        "mean_nll": mean_nll,
        "total_nll": total_nll,
        "token_count": total_count,
        "num_windows": len(window_counts),
        "input_shape": list(token_ids.shape),
        "window_size": int(window_size),
        "prefix_tokens": int(prefix_tokens),
        "corpus_sha256": corpus_sha,
        "window_starts": window_starts,
        "target_intervals": target_intervals,
        "target_alignment_sha256": alignment_sha,
        "window_nlls": window_nlls,
        "window_counts": window_counts,
    }


def bootstrap_paired_excess_nll(
    student_eval: dict[str, Any],
    stock_eval: dict[str, Any],
    num_resamples: int = 2000,
    seed: int = 1234,
) -> dict[str, float]:
    """Compute paired excess NLL (student - stock) and 95% bootstrap CI over identical windows."""
    if student_eval["corpus_sha256"] != stock_eval["corpus_sha256"]:
        raise ValueError("Cannot pair evaluations from different token slices (corpus_sha256 mismatch).")
    if student_eval["window_counts"] != stock_eval["window_counts"]:
        raise ValueError("Cannot pair evaluations with mismatched window counts.")
    s_align = student_eval.get("target_alignment_sha256")
    t_align = stock_eval.get("target_alignment_sha256")
    if s_align is None or t_align is None:
        raise ValueError(
            "Both evaluations must supply 'target_alignment_sha256' to guarantee identical scored target positions."
        )
    if s_align != t_align:
        raise ValueError(
            "Cannot pair evaluations with mismatched scored target positions "
            f"(target_alignment_sha256: student={s_align[:12]} vs stock={t_align[:12]})."
        )
    for key in ("window_size", "prefix_tokens", "input_shape"):
        if key in student_eval and key in stock_eval and student_eval[key] != stock_eval[key]:
            raise ValueError(
                f"Cannot pair evaluations with mismatched '{key}': "
                f"student={student_eval[key]} vs stock={stock_eval[key]}"
            )

    s_nll = np.asarray(student_eval["window_nlls"], dtype=np.float64)
    t_nll = np.asarray(stock_eval["window_nlls"], dtype=np.float64)
    counts = np.asarray(student_eval["window_counts"], dtype=np.float64)
    n_win = len(counts)
    diff_nll = s_nll - t_nll
    point_excess = float(diff_nll.sum() / counts.sum())

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_win, size=(num_resamples, n_win))
    boot_excess = diff_nll[idx].sum(axis=1) / counts[idx].sum(axis=1)
    ci_low = float(np.percentile(boot_excess, 2.5))
    ci_high = float(np.percentile(boot_excess, 97.5))
    return {
        "excess_nll": point_excess,
        "ci95_low": ci_low,
        "ci95_high": ci_high,
        "ppl_ratio": math.exp(point_excess),
        "passes_g2_b4": bool(ci_high <= math.log(1.15)),
        "passes_g2_b16": bool(ci_high <= math.log(1.25)),
    }


@torch.no_grad()
def recgen_fork_test(
    model: RecGenModel,
    prompt_ids: torch.Tensor,
    block_a: torch.Tensor,
    block_b: torch.Tensor,
    probe_next_block: torch.Tensor | None = None,
) -> dict[str, float | bool]:
    """Decisive G1 fork test: verify two differing emitted blocks change next-block RecGen logits."""
    model.eval()
    B = model.meta_block_size
    if block_a.shape[1] != B or block_b.shape[1] != B:
        raise ValueError(f"block_a and block_b must have width B={B}")
    if probe_next_block is None:
        probe_next_block = block_a

    st_a = model.prefill(prompt_ids, mode="recgen")
    st_b = model.prefill(prompt_ids, mode="recgen")

    model.decode_meta_block_recgen(st_a, forced_tokens=block_a)
    model.decode_meta_block_recgen(st_b, forced_tokens=block_b)

    top_diff = float((st_a.current_top_state - st_b.current_top_state).abs().max().item())
    _, logits_a, _ = model.decode_meta_block_recgen(st_a, forced_tokens=probe_next_block)
    _, logits_b, _ = model.decode_meta_block_recgen(st_b, forced_tokens=probe_next_block)
    logit_diff = float((logits_a - logits_b).abs().max().item())
    return {
        "top_state_max_diff": top_diff,
        "next_block_logit_max_diff": logit_diff,
        "passed": bool(logit_diff > 1e-4 and top_diff > 1e-4),
    }
