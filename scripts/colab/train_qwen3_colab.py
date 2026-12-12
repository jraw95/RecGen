#!/usr/bin/env python3
"""Colab-ready grounded L=1 Qwen3 (0.6B / 1.7B) RecGen distillation trainer & corpus builder.

Features:
  1. Self-contained streaming multi-domain corpus builder (web / Qwen3 ChatML / code / clean math)
     with strict 512-token sub-window SHA-256 disjointness against held-out validation/test sets.
  2. Flexible grounded L=1 RecGen distillation with per-group LRs, staged backbone unfreezing +
     linear ramp + cosine decay to 10%, gradient accumulation, Stage 2 long-context switching,
     stronger alternating greedy/sampled on-policy loop-killer rollouts, and forward-compatible
     ConversionSpec inspection (encoder taps, sliding window, MTP).
  3. Fast Colab export: strips frozen embeddings/lm_head (`best_nonembed_bf16.pt`), merges LoRA
     non-destructively on export, and supports warm-starting via `--init-from-ckpt`.
  4. Fast CPU `--dry-run-toy` smoke mode requiring zero external weights or network access.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict, deque
from contextlib import nullcontext
from dataclasses import fields as dataclass_fields, replace
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import sys
import tempfile
import time
from typing import Any, Iterator, Sequence
from urllib.error import HTTPError
from urllib.request import urlopen
import zlib

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from recgen.config import LoRAConfig, RecGenConfig
from recgen.convert import ConversionSpec, convert_from_hf_causal_lm
from recgen.distill import compute_boundary_matching_loss
from recgen.layers import FrozenFP8Linear, LoRALinear, PackedLoRA, RMSNorm, freeze_fp8_linears
from recgen.muon import HybridMuon
from recgen.model import RecGenModel, cosine_distance_loss
from recgen.teacher_cache import (
    AsyncTeacherCachePrefetcher,
    capture_teacher_taps,
    prepend_bos_tokens,
    tap_projection,
    CachedTeacherBatch,
    CachedTeacherBatchIterator,
    compute_teacher_topk_and_tail,
)
from recgen.tiled_loss import tiled_linear_ce_bucket_kd, tiled_linear_dense_ce_kd

STRIPPED_EMBED_KEYS = frozenset({"enc_embed.weight", "dec_embed.weight", "lm_head.weight"})
CLEAN_MATH_TYPES = frozenset({"GSM_AnsAug", "MATH_AnsAug"})

PROMPTS = (
    "The capital of France is",
    "I have 12 apples and give away 5. I have",
    "The old lighthouse keeper opened the letter and",
)

HF_DIRECT_JSON_URLS = {
    "alpaca_cleaned": "https://huggingface.co/datasets/yahma/alpaca-cleaned/resolve/main/alpaca_data_cleaned.json",
    "evol_code": "https://huggingface.co/datasets/nickrosh/Evol-Instruct-Code-80k-v1/resolve/main/EvolInstruct-Code-80k.json",
    "code_alpaca": "https://huggingface.co/datasets/sahil2801/CodeAlpaca-20k/resolve/main/code_alpaca_20k.json",
    "metamath": "https://huggingface.co/datasets/meta-math/MetaMathQA/resolve/main/MetaMathQA-395K.json",
}


def parse_int_list(spec: str) -> tuple[int, ...]:
    s = spec.strip()
    if not s:
        return ()
    return tuple(int(tok.strip()) for tok in s.split(",") if tok.strip())


REASONING_MODEL_MARKERS = ("nanbeige", "qwen3", "qwq", "r1", "think", "reason")


def resolve_enable_thinking(mode: str | bool, model_id: str) -> bool:
    """Resolve --enable-thinking ('auto'|'true'|'false'|bool) for a given model_id."""
    if isinstance(mode, bool):
        return mode
    norm = str(mode).strip().lower()
    if norm in ("true", "1", "yes", "on"):
        return True
    if norm in ("false", "0", "no", "off"):
        return False
    if norm == "auto":
        lower = model_id.lower()
        return any(marker in lower for marker in REASONING_MODEL_MARKERS)
    raise ValueError(f"Unsupported enable_thinking mode: {mode!r}")


def format_qwen3_chat(
    user_text: str,
    assistant_text: str,
    with_system: bool = False,
    enable_thinking: bool = False,
    thinking_text: str | None = None,
) -> str:
    """ChatML formatting with configurable <think> reasoning block preservation."""
    parts: list[str] = []
    if with_system:
        parts.append("<|im_start|>system\nYou are a helpful, concise assistant.<|im_end|>\n")
    parts.append(f"<|im_start|>user\n{user_text}<|im_end|>\n")
    if enable_thinking:
        if thinking_text is not None:
            body = f"<think>\n{thinking_text}\n</think>\n\n{assistant_text}"
        else:
            body = assistant_text
    else:
        body = f"<think>\n\n</think>\n\n{assistant_text}"
    parts.append(f"<|im_start|>assistant\n{body}<|im_end|>")
    return "".join(parts)


def format_chat_turn(
    tok: Any | None,
    user_text: str,
    assistant_text: str,
    with_system: bool = True,
    enable_thinking: bool = True,
    thinking_text: str | None = None,
) -> str:
    """Format a chat turn using the model's native chat template when available, else ChatML."""
    asst_content = assistant_text
    if enable_thinking and thinking_text is not None and "<think>" not in assistant_text:
        asst_content = f"<think>\n{thinking_text}\n</think>\n\n{assistant_text}"
    if tok is not None and getattr(tok, "chat_template", None) and hasattr(tok, "apply_chat_template"):
        msgs: list[dict[str, str]] = []
        if with_system:
            msgs.append({"role": "system", "content": "You are a helpful, concise assistant."})
        msgs.append({"role": "user", "content": user_text})
        msgs.append({"role": "assistant", "content": asst_content})
        try:
            return str(
                tok.apply_chat_template(
                    msgs,
                    tokenize=False,
                    add_generation_prompt=False,
                    enable_thinking=bool(enable_thinking),
                )
            )
        except TypeError:
            try:
                return str(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False))
            except Exception:
                pass
        except Exception:
            pass
    return format_qwen3_chat(
        user_text,
        assistant_text,
        with_system=with_system,
        enable_thinking=enable_thinking,
        thinking_text=thinking_text,
    )


def detect_repetition_loop(
    text: str,
    token_ids: Sequence[int] | None = None,
    *,
    min_4grams: int = 12,
    unique_4gram_threshold: float = 0.65,
    min_zlib_bytes: int = 80,
    zlib_ratio_threshold: float = 0.48,
) -> dict[str, Any]:
    """Composite anti-loop gate combining 4-gram repetition ratio, 6-gram 3x, and zlib ratio."""
    words = re.findall(r"\w+|[^\w\s]", text.lower())
    units: Sequence[Any] = words if len(words) >= 4 else (list(token_ids) if token_ids is not None else words)
    n = len(units)

    # 1. 4-gram repetition ratio (catches alternating / short-phrase loops missed by adjacent 6-gram checks).
    if n >= 4:
        ngrams4 = [tuple(units[i : i + 4]) for i in range(n - 3)]
        unique_4gram_ratio = len(set(ngrams4)) / float(len(ngrams4))
        low_unique_4gram = (len(ngrams4) >= min_4grams) and (unique_4gram_ratio < unique_4gram_threshold)
    else:
        unique_4gram_ratio = 1.0
        low_unique_4gram = False

    # 2. 6-gram >=3x occurrence (both global frequency and legacy strict adjacent 6-gram 3x).
    looped_6gram_3x = False
    looped_adjacent_6gram_3x = False
    if n >= 6:
        ngrams6 = [tuple(units[i : i + 6]) for i in range(n - 5)]
        counts6 = Counter(ngrams6)
        looped_6gram_3x = max(counts6.values(), default=0) >= 3
        if n >= 18:
            for i in range(n - 17):
                g = ngrams6[i]
                if ngrams6[i + 6] == g and ngrams6[i + 12] == g:
                    looped_adjacent_6gram_3x = True
                    break

    # 3. zlib compression ratio (catches multi-sentence / variable-period template loops).
    raw = text.encode("utf-8")
    if raw:
        zlib_compression_ratio = len(zlib.compress(raw, level=6)) / float(len(raw))
        low_zlib_ratio = (len(raw) >= min_zlib_bytes) and (zlib_compression_ratio < zlib_ratio_threshold)
    else:
        zlib_compression_ratio = 1.0
        low_zlib_ratio = False

    looped = bool(looped_6gram_3x or low_unique_4gram or low_zlib_ratio)
    return {
        "looped": looped,
        "looped_6gram_3x": bool(looped_6gram_3x),
        "looped_adjacent_6gram_3x": bool(looped_adjacent_6gram_3x),
        "low_unique_4gram": bool(low_unique_4gram),
        "low_zlib_ratio": bool(low_zlib_ratio),
        "unique_4gram_ratio": round(unique_4gram_ratio, 4),
        "rep4_ratio": round(1.0 - unique_4gram_ratio, 4),
        "zlib_compression_ratio": round(zlib_compression_ratio, 4),
    }


def load_hf_tokenizer(model_id: str, trust_remote_code: bool = True) -> Any:
    from transformers import AutoTokenizer

    prefer_slow = "nanbeige" in model_id.lower()
    if prefer_slow:
        try:
            return AutoTokenizer.from_pretrained(model_id, use_fast=False, trust_remote_code=trust_remote_code)
        except Exception:
            pass
    try:
        return AutoTokenizer.from_pretrained(model_id, trust_remote_code=trust_remote_code)
    except Exception:
        return AutoTokenizer.from_pretrained(model_id, use_fast=False, trust_remote_code=trust_remote_code)


# ---------------------------------------------------------------------------
# CLI Arguments
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)

    # Model & output
    p.add_argument("--model-id", type=str, default="Qwen/Qwen3-0.6B")
    p.add_argument("--trust-remote-code", action=argparse.BooleanOptionalAction, default=True,
                   help="Pass trust_remote_code=True to Hugging Face AutoModel/AutoTokenizer (needed for Nanbeige 4.3-3B).")
    p.add_argument("--output-dir", type=Path, default=ROOT / "runs/colab_qwen3")
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--init-from-ckpt", type=Path, default=None,
                   help="Warm-start student weights from a previous non-embed or full .pt checkpoint.")
    p.add_argument("--recalibrate", action="store_true",
                   help="Run boundary gain calibration even when --init-from-ckpt is set.")
    p.add_argument("--save-full-weights", action="store_true",
                   help="Also save full BF16 weights (including embeddings/lm_head) alongside stripped non-embed weights.")

    # Corpus builder & inputs
    p.add_argument("--build-corpus-dir", type=Path, default=None,
                   help="Directory to build/cache train_{corpus_row_len}.int32 on the fly.")
    p.add_argument("--local-corpus-file", type=Path, default=None,
                   help="Existing .int32 memmap file of 512- or 2048-token rows for offline/unit runs.")
    p.add_argument("--teacher-cache-dir", type=Path, default=None,
                   help="Optional offline Teacher Cache v1/v2/v3 directory to skip online teacher forward.")
    p.add_argument("--loss-mode", choices=["dense_kl", "topk_bucket_kl"], default="dense_kl",
                   help="KD loss mode for online distillation ('topk_bucket_kl' uses exact top-K + tail bucket KL).")
    p.add_argument("--topk-kl", type=int, default=64,
                   help="Top-K support size when --loss-mode topk_bucket_kl.")
    p.add_argument("--target-tokens", type=int, default=25_000_000)
    p.add_argument("--corpus-row-len", type=int, default=2048)
    p.add_argument("--mix-web", type=float, default=0.65)
    p.add_argument("--mix-chat", type=float, default=0.15)
    p.add_argument("--mix-code", type=float, default=0.10)
    p.add_argument("--mix-math", type=float, default=0.10)
    p.add_argument("--include-wikitext2-train", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--wiki-train", type=Path, default=None,
                   help="Optional local wiki.train.raw path to mix into web domain.")

    # Held-out validation / disjointness files
    p.add_argument("--wiki-valid", type=Path, default=None)
    p.add_argument("--wiki-test", type=Path, default=None)
    p.add_argument("--c4-val", type=Path, default=None)
    p.add_argument("--c4-test", type=Path, default=None)
    p.add_argument("--eval-windows", type=int, default=64)
    p.add_argument("--eval-batch-size", type=int, default=None,
                   help="Batch size for evaluate_windows() (default: 8 on CUDA, 1 on CPU).")
    p.add_argument("--auto-download-wiki-val", action=argparse.BooleanOptionalAction, default=True,
                   help="If --wiki-valid is omitted on online runs, download WikiText-2 validation split.")
    p.add_argument("--enable-thinking", choices=("auto", "true", "false"), default="auto",
                   help="Preserve native <think> formatting in chat templates ('auto' enables for reasoning models).")

    # Architecture / ConversionSpec
    p.add_argument("--num-coarse-layers", type=int, default=0,
                   help="Explicit logical layer count for coarse encoder F^(1) (0 = auto: logical_layers - num_local_dec_layers).")
    p.add_argument("--num-local-dec-layers", type=int, default=8)
    p.add_argument("--early-token-layers", type=int, default=0)
    p.add_argument("--decoder-overlap-tokens", type=int, default=0)
    p.add_argument("--converter-prefix-len", type=int, default=2)
    p.add_argument("--token-adapter-type", choices=["linear", "swiglu_residual"], default="linear")
    p.add_argument("--token-adapter-hidden-dim", type=int, default=0)
    p.add_argument("--chunker-init", choices=["boundary_biased", "uniform"], default="boundary_biased")
    p.add_argument("--adapt-mode", choices=["full", "lora"], default=None)
    p.add_argument("--lora-rank", type=int, default=None)
    p.add_argument("--lora-alpha", type=float, default=None)
    p.add_argument("--alias-frozen-weights", action=argparse.BooleanOptionalAction, default=False,
                   help="Share frozen embedding, lm_head, and frozen LoRA base weight tensors directly with teacher to save VRAM.")
    p.add_argument("--optimizer", choices=["adamw", "adamw8bit"], default="adamw")

    # Forward-compatible ConversionSpec optional flags
    p.add_argument("--encoder-tap-layers", type=str, default="",
                   help="Comma-separated encoder layer indices to tap for multi-layer prefix conditioning.")
    p.add_argument("--encoder-sliding-window", type=int, default=0,
                   help="Encoder sliding window size in latent blocks (0=off).")
    p.add_argument("--encoder-global-layers", type=str, default="",
                   help="Comma-separated encoder layer indices kept as global attention.")
    p.add_argument("--mtp-draft-steps", type=int, default=0,
                   help="In-block multi-token prediction draft steps (0=off).")
    p.add_argument("--mtp-loss-weight", type=float, default=0.25)

    # Optimization & schedule
    p.add_argument("--curriculum-mode", choices=["cosine_standard", "wsd_12_48_40"], default="cosine_standard")
    p.add_argument("--p1a-frac", type=float, default=0.12)
    p.add_argument("--p1b-frac", type=float, default=0.48)
    p.add_argument("--p2a-frac", type=float, default=0.20)
    p.add_argument("--p1b-mid-lora-rank", type=int, default=64)
    p.add_argument("--p1b-mid-lora-alpha", type=float, default=128.0)
    p.add_argument("--p2-unfreeze-ramp-frac", type=float, default=0.02)
    p.add_argument("--p2-merged-lr-scale", type=float, default=1.35)
    p.add_argument("--per-group-grad-clip", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--p1a-adaptive-ema", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--total-steps", type=int, default=2000)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--stage2-seq-len", type=int, default=None,
                   help="Optional Stage 2 sequence length (e.g. 2048); 0 disables Stage 2 switch.")
    p.add_argument("--stage2-start-frac", type=float, default=0.75)
    p.add_argument("--lr-bridges", type=float, default=3e-4)
    p.add_argument("--lr-decoder", type=float, default=None)
    p.add_argument("--lr-encoder", type=float, default=4e-5)
    p.add_argument("--lr-lora", type=float, default=None)
    p.add_argument("--warmup-frac", type=float, default=None)
    p.add_argument("--freeze-backbone-frac", type=float, default=0.03)
    p.add_argument("--unfreeze-ramp-frac", type=float, default=0.02)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--loss-tile-size", type=int, default=256)
    p.add_argument("--grad-ckpt", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--grad-ckpt-mode", choices=["auto", "off", "encoder_only", "full"], default="auto",
                   help="Gradient checkpointing scope ('auto' follows --grad-ckpt; 'encoder_only' checkpoints F^(1) only).")
    p.add_argument("--compile-t1", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--compile-backbones", action=argparse.BooleanOptionalAction, default=False,
                   help="In-place block-level torch.compile on teacher and student Transformer blocks (preserves state_dict keys).")
    p.add_argument("--fused-kernels", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--pack-projections", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--use-cce", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--bf16-sr", action=argparse.BooleanOptionalAction, default=False,
                   help="Use BF16 masters with torchao stochastic rounding (requires adamw8bit).")
    p.add_argument("--fp8-recipe", choices=["tensorwise", "rowwise", "te"], default="tensorwise")
    p.add_argument("--fp8-teacher", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--fp8-training", action=argparse.BooleanOptionalAction, default=False,
                   help="Opt-in FP8 linear training on F^(1)/G^(1) backbone layers only (SM89+/SM90+; keeps bridges/embeds/head in BF16/FP32).")
    p.add_argument("--shared-head", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--amp-dtype", choices=["auto", "bf16", "fp16"], default="auto",
                   help="CUDA autocast dtype: 'auto' picks bf16 on SM80+/ROCm and fp16+GradScaler on Turing T4.")

    # On-policy loop-killer rollouts
    p.add_argument("--onpolicy-frac", type=float, default=None)
    p.add_argument("--onpolicy-start-frac", type=float, default=None)
    p.add_argument("--onpolicy-prompt-len", type=int, default=128)
    p.add_argument("--onpolicy-gen-len", type=int, default=64)
    p.add_argument("--onpolicy-every", type=int, default=None)

    # Eval / checkpoint cadence
    p.add_argument("--eval-every-steps", type=int, default=250)
    p.add_argument("--max-minutes", type=float, default=0.0,
                   help="Optional wall-clock limit in minutes (0 = run full --total-steps).")
    p.add_argument("--log-samples", action=argparse.BooleanOptionalAction, default=True)

    # Fast CPU unit smoke test
    p.add_argument("--dry-run-toy", action="store_true",
                   help="Build tiny random Qwen3Config teacher + synthetic corpus on CPU, run 4 steps "
                        "including staged unfreezing + on-policy rollout + eval + stripped BF16 export.")

    p.add_argument("--optimizer-mode", choices=("adamw", "hybrid_muon"), default="adamw")
    p.add_argument("--muon-lr", type=float, default=0.015)
    p.add_argument("--muon-lora-lr", type=float, default=0.001,
                   help="Muon LR for encoder LoRA adapters (0 keeps LoRA on AdamW; lora_dec_mid always stays on AdamW).")
    p.add_argument("--muon-scaling", choices=("spectral_mup", "moonlight"), default="spectral_mup",
                   help="Muon matrix step scaling ('spectral_mup' uses sqrt(d_out/d_in) with LoRA 1/(alpha/r) invariance).")
    p.add_argument("--muon-loraplus-ratio", type=float, default=4.0,
                   help="LoRA+ B/A step multiplier for Muon LoRA adapters under spectral_mup scaling.")
    p.add_argument("--muon-momentum", type=float, default=0.95)
    p.add_argument("--muon-ns-steps", type=int, default=5)
    p.add_argument("--muon-wd", type=float, default=0.01)
    p.add_argument("--prepend-bos", action="store_true")
    p.add_argument("--eval-only-gc", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--tap-jl-dim", type=int, default=512)
    p.add_argument("--tap-jl-seed", type=int, default=42)
    p.add_argument("--tap-loss-weights")
    p.add_argument("--chunk-offset-weights")
    p.add_argument("--chunk-offset-weights-final")
    p.add_argument("--kd-divergence", choices=("forward_kl", "skew_jsd"), default="forward_kl")
    p.add_argument("--jsd-beta", type=float, default=0.25)
    p.add_argument("--jsd-beta-start", type=float, default=0.5)
    p.add_argument("--kl-difficulty-weight", action="store_true")
    p.add_argument("--web-kd-temp", type=float, default=1.0,
                   help="KD temperature for web/pretraining rows in dual-mode distillation (e.g. 1.5 for RL teachers).")
    p.add_argument("--web-ce-weight", type=float, default=1.0,
                   help="CE loss weight for web/pretraining rows in dual-mode distillation.")
    p.add_argument("--web-kl-weight", type=float, default=1.0,
                   help="KD loss weight for web/pretraining rows in dual-mode distillation.")
    p.add_argument("--selfgen-kd-temp", type=float, default=1.0,
                   help="KD temperature for teacher self-generated <think>/prose rows in dual-mode distillation.")
    p.add_argument("--selfgen-ce-weight", type=float, default=1.0,
                   help="CE loss weight for teacher self-generated <think>/prose rows (e.g. 0.1).")
    p.add_argument("--selfgen-kl-weight", type=float, default=1.0,
                   help="KD loss weight for teacher self-generated <think>/prose rows (e.g. 1.0).")
    p.add_argument("--selfgen-corpus-file", type=Path, default=None,
                   help="Optional int32 memmap file of teacher self-gen <think> rows to mix during online training.")
    p.add_argument("--selfgen-mix-frac", type=float, default=0.0,
                   help="Fraction of online training batches drawn from --selfgen-corpus-file (0..1).")
    p.add_argument("--p2b-swa-snapshots", type=int, default=0)
    p.add_argument("--swa-device", choices=("cpu", "gpu"), default="cpu",
                   help="Storage device for CooldownAverage ('gpu' uses fast on-GPU _foreach_lerp_ without CPU stalls).")
    a = p.parse_args(argv)
    if a.eval_only_gc is None and a.device != "auto":
        a.eval_only_gc = a.device.startswith("cuda")
    for key in ("tap_loss_weights", "chunk_offset_weights", "chunk_offset_weights_final"):
        raw = getattr(a, key)
        if raw is not None:
            try:
                values = tuple(map(float, raw.split(",")))
            except ValueError:
                p.error(f"Invalid comma-separated weights for {key}")
            if not all(math.isfinite(v) and v >= 0 for v in values) or sum(values) <= 0:
                p.error(f"{key} must have non-negative finite values and positive sum")
            if key.startswith("chunk") and len(values) != 4:
                p.error("Expected four chunk offsets")
            setattr(a, key, values)
    if a.kd_divergence == "skew_jsd":
        if not (0 < a.jsd_beta < 1 and 0 < a.jsd_beta_start < 1):
            p.error("skew_jsd requires jsd_beta and jsd_beta_start strictly inside (0, 1) for non-zero KD gradients")
    elif not (0 <= a.jsd_beta <= 1 and 0 <= a.jsd_beta_start <= 1):
        p.error("JSD beta must lie in [0,1]")
    if a.p2b_swa_snapshots < 0 or a.tap_jl_dim <= 0:
        p.error("Expected nonnegative snapshot count and positive tap dimension")
    if a.muon_lr <= 0 or a.muon_lora_lr < 0 or a.muon_wd < 0 or a.muon_ns_steps < 1 or not 0 <= a.muon_momentum < 1:
        p.error("Invalid Muon hyperparameters")
    if not (math.isfinite(a.muon_loraplus_ratio) and a.muon_loraplus_ratio > 0):
        p.error("--muon-loraplus-ratio must be finite and > 0")
    if a.eval_batch_size is not None and a.eval_batch_size <= 0:
        p.error("--eval-batch-size must be > 0")
    for temp_flag in ("web_kd_temp", "selfgen_kd_temp"):
        val = getattr(a, temp_flag)
        if not (math.isfinite(val) and val > 0):
            p.error(f"--{temp_flag.replace('_', '-')} must be finite and > 0")
    for w_flag in ("web_ce_weight", "web_kl_weight", "selfgen_ce_weight", "selfgen_kl_weight"):
        val = getattr(a, w_flag)
        if not (math.isfinite(val) and val >= 0):
            p.error(f"--{w_flag.replace('_', '-')} must be finite and >= 0")
    if not (math.isfinite(a.selfgen_mix_frac) and 0.0 <= a.selfgen_mix_frac <= 1.0):
        p.error("--selfgen-mix-frac must lie in [0, 1]")
    wsd = a.curriculum_mode == "wsd_12_48_40"
    online = a.teacher_cache_dir is None
    defaults = dict(
        adapt_mode="lora" if wsd else "full",
        lora_rank=64 if wsd else 32, lora_alpha=128.0 if wsd else 64.0,
        per_group_grad_clip=wsd, warmup_frac=0.02 if wsd else 0.03,
        lr_decoder=8e-5 if wsd else 1e-4, lr_lora=1.2e-4 if wsd else 1e-4,
        stage2_seq_len=2048 if wsd and online and a.corpus_row_len >= 2048 else 0,
        onpolicy_start_frac=0.85 if wsd else 0.50, onpolicy_every=4 if wsd else 2,
        onpolicy_frac=0.10 if wsd and online else 0.0,
    )
    for key, value in defaults.items():
        if getattr(a, key) is None:
            setattr(a, key, value)
    if wsd:
        fractions = (a.p1a_frac, a.p1b_frac, a.p2a_frac)
        if not (all(f > 0 for f in fractions) and sum(fractions) < 1):
            p.error("WSD phase fractions must be positive and sum to less than one")
        if not (a.p1b_mid_lora_rank > 0 and a.p1b_mid_lora_alpha > 0 and a.p2_merged_lr_scale > 0):
            p.error("WSD rank, alpha and merged LR scale must be positive")
        if not 0 <= a.p2_unfreeze_ramp_frac <= 1:
            p.error("--p2-unfreeze-ramp-frac must be in [0, 1]")

    if not a.dry_run_toy:
        if a.total_steps <= 0:
            p.error("--total-steps must be > 0")
        if a.batch_size <= 0 or a.grad_accum <= 0 or a.loss_tile_size <= 0:
            p.error("--batch-size, --grad-accum, and --loss-tile-size must be > 0")
        if a.seq_len <= 0 or a.seq_len % 4 != 0:
            p.error("--seq-len must be a positive multiple of 4")
        if a.stage2_seq_len < 0 or (a.stage2_seq_len > 0 and a.stage2_seq_len % 4 != 0):
            p.error("--stage2-seq-len must be 0 or a positive multiple of 4")
        if a.corpus_row_len <= 0 or a.corpus_row_len % 4 != 0:
            p.error("--corpus-row-len must be a positive multiple of 4")
        if not (0.0 <= a.onpolicy_frac < 1.0):
            p.error("--onpolicy-frac must be in [0, 1)")
        if a.onpolicy_prompt_len <= 0 or a.onpolicy_prompt_len % 4 != 0:
            p.error("--onpolicy-prompt-len must be a positive multiple of 4")
        if a.onpolicy_gen_len <= 0 or a.onpolicy_gen_len % 4 != 0:
            p.error("--onpolicy-gen-len must be a positive multiple of 4")
        if a.onpolicy_every <= 0:
            p.error("--onpolicy-every must be > 0")
        if not (0.0 <= a.freeze_backbone_frac <= 1.0) or not (0.0 <= a.unfreeze_ramp_frac <= 1.0):
            p.error("--freeze-backbone-frac and --unfreeze-ramp-frac must be in [0, 1]")
        if a.encoder_sliding_window < 0 or a.mtp_draft_steps < 0:
            p.error("--encoder-sliding-window and --mtp-draft-steps must be >= 0")
        if a.topk_kl <= 0:
            p.error("--topk-kl must be > 0")

    return a


# ---------------------------------------------------------------------------
# Corpus Builder (Self-Contained Streaming / Direct HTTP + Strict Disjointness)
# ---------------------------------------------------------------------------


def _stream_json_array_file(path: Path) -> Iterator[dict[str, Any]]:
    decoder = json.JSONDecoder()
    with path.open(encoding="utf-8") as stream:
        data = stream.read(1024**2).lstrip()
        if not data.startswith("["):
            raise ValueError(f"Expected JSON array in {path}")
        data = data[1:]
        first = True
        while True:
            data = data.lstrip()
            while not data:
                chunk = stream.read(1024**2)
                if not chunk:
                    raise ValueError(f"Unterminated JSON array in {path}")
                data = chunk.lstrip()
            if data.startswith("]"):
                return
            if not first:
                if not data.startswith(","):
                    raise ValueError(f"Missing JSON delimiter in {path}")
                data = data[1:].lstrip()
            while True:
                try:
                    item, end = decoder.raw_decode(data)
                    break
                except json.JSONDecodeError:
                    chunk = stream.read(1024**2)
                    if not chunk or len(data) >= 16 * 1024**2:
                        raise ValueError(f"Invalid JSON item in {path}")
                    data = (data + chunk).lstrip()
            data = data[end:]
            first = False
            if isinstance(item, dict):
                yield item


def _download_cached_json(cache_dir: Path, key: str) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    dst = cache_dir / f"{key}.json"
    if dst.exists() and dst.stat().st_size > 0:
        return dst
    url = HF_DIRECT_JSON_URLS[key]
    part = dst.with_suffix(".json.part")
    print(f"[corpus] downloading {key} from {url}...", flush=True)
    try:
        with urlopen(url, timeout=180) as resp, part.open("wb") as out:
            shutil.copyfileobj(resp, out, length=1024**2)
        os.replace(part, dst)
    except HTTPError as err:
        raise RuntimeError(f"HTTP {err.code} downloading {url}") from err
    finally:
        part.unlink(missing_ok=True)
    return dst


def _try_load_hf_dataset(*args: Any, **kwargs: Any):
    try:
        from datasets import load_dataset
    except ImportError:
        return None
    return load_dataset(*args, **kwargs)


def iter_web_docs(include_wikitext2: bool, wiki_train_path: Path | None) -> Iterator[tuple[str, str]]:
    if include_wikitext2:
        if wiki_train_path is not None and wiki_train_path.exists():
            raw = wiki_train_path.read_text(encoding="utf-8")
            for article in re.split(r"(?m)(?=^ = [^=].*? = $)", raw):
                if article.strip():
                    yield "wikitext2", article.strip()
        else:
            try:
                ds = _try_load_hf_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
                if ds is not None:
                    buf: list[str] = []
                    for row in ds:
                        txt = str(row.get("text", ""))
                        if re.match(r"^ = [^=].*? = $", txt) and buf:
                            joined = "".join(buf).strip()
                            if joined:
                                yield "wikitext2", joined
                            buf = [txt]
                        else:
                            buf.append(txt)
                    if buf:
                        joined = "".join(buf).strip()
                        if joined:
                            yield "wikitext2", joined
            except Exception as exc:
                print(f"[corpus] warning: skipping WikiText-2 train ({exc})", flush=True)

    ds = _try_load_hf_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
    if ds is None:
        raise RuntimeError(
            "Streaming HuggingFaceFW/fineweb-edu requires the `datasets` package (`pip install datasets`)."
        )
    for row in ds:
        txt = str(row.get("text", "")).strip()
        if txt:
            yield "fineweb_edu", txt


def iter_chat_docs(
    cache_dir: Path, tok: Any | None = None, enable_thinking: bool = True
) -> Iterator[tuple[str, str]]:
    items: Any = None
    try:
        items = _try_load_hf_dataset("yahma/alpaca-cleaned", split="train", streaming=True)
    except Exception:
        items = None
    if items is None:
        items = _stream_json_array_file(_download_cached_json(cache_dir, "alpaca_cleaned"))

    idx = 0
    for item in items:
        instr = str(item.get("instruction", "")).strip()
        inp = str(item.get("input", "")).strip()
        out = str(item.get("output", "")).strip()
        if not instr or not out:
            continue
        user_msg = f"{instr}\n\n{inp}" if inp else instr
        yield "alpaca_chatml", format_chat_turn(
            tok, user_msg, out, with_system=(idx % 2 == 0), enable_thinking=enable_thinking
        )
        idx += 1

    # Fallback open chat streams for large (>60M token) corpora once alpaca-cleaned (~10M tok) finishes.
    try:
        ultra = _try_load_hf_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", streaming=True)
    except Exception:
        ultra = None
    if ultra is not None:
        for item in ultra:
            msgs = item.get("messages")
            if not isinstance(msgs, list) or len(msgs) < 2:
                continue
            user_msg = ""
            asst_msg = ""
            for m in msgs:
                if not isinstance(m, dict):
                    continue
                role = str(m.get("role", "")).strip().lower()
                content = str(m.get("content", "")).strip()
                if role == "user" and not user_msg and content:
                    user_msg = content
                elif role == "assistant" and user_msg and content:
                    asst_msg = content
                    break
            if user_msg and asst_msg:
                yield "ultrachat_chatml", format_chat_turn(
                    tok, user_msg, asst_msg, with_system=(idx % 2 == 0), enable_thinking=enable_thinking
                )
                idx += 1

    try:
        orca = _try_load_hf_dataset("Open-Orca/SlimOrca", split="train", streaming=True)
    except Exception:
        orca = None
    if orca is not None:
        for item in orca:
            convs = item.get("conversations")
            if not isinstance(convs, list) or len(convs) < 2:
                continue
            user_msg = ""
            asst_msg = ""
            for turn in convs:
                if not isinstance(turn, dict):
                    continue
                who = str(turn.get("from", "")).strip().lower()
                val = str(turn.get("value", "")).strip()
                if who == "human" and not user_msg and val:
                    user_msg = val
                elif who == "gpt" and user_msg and val:
                    asst_msg = val
                    break
            if user_msg and asst_msg:
                yield "slimorca_chatml", format_chat_turn(
                    tok, user_msg, asst_msg, with_system=(idx % 2 == 0), enable_thinking=enable_thinking
                )
                idx += 1


def iter_code_docs(
    cache_dir: Path, tok: Any | None = None, enable_thinking: bool = True
) -> Iterator[tuple[str, str]]:
    sources = (
        ("evol_code", "nickrosh/Evol-Instruct-Code-80k-v1"),
        ("code_alpaca", "sahil2801/CodeAlpaca-20k"),
    )
    yielded_any = False
    for key, repo in sources:
        items: Any = None
        try:
            items = _try_load_hf_dataset(repo, split="train", streaming=True)
        except Exception:
            items = None
        if items is None:
            try:
                items = _stream_json_array_file(_download_cached_json(cache_dir, key))
            except Exception as exc:
                print(f"[corpus] warning: {repo} unavailable ({exc}); trying fallback...", flush=True)
                continue
        for idx, item in enumerate(items):
            instr = str(item.get("instruction", "")).strip()
            inp = str(item.get("input", "")).strip()
            out = str(item.get("output", "")).strip()
            if not instr or not out:
                continue
            user_msg = f"{instr}\n\n{inp}" if inp else instr
            yielded_any = True
            if idx % 2 == 0:
                yield f"{key}_chatml", format_chat_turn(
                    tok, user_msg, out, with_system=(idx % 4 == 0), enable_thinking=enable_thinking
                )
            else:
                yield f"{key}_raw", f"{user_msg}\n\n{out}"
        if yielded_any:
            # Prefer Evol-Instruct-Code-80k-v1 when available; also allow fallback to CodeAlpaca if exhausted.
            continue


def iter_clean_math_docs(
    cache_dir: Path, tok: Any | None = None, enable_thinking: bool = True
) -> Iterator[tuple[str, str]]:
    items: Any = None
    try:
        items = _try_load_hf_dataset("meta-math/MetaMathQA", split="train", streaming=True)
    except Exception:
        items = None
    if items is None:
        items = _stream_json_array_file(_download_cached_json(cache_dir, "metamath"))

    idx = 0
    for item in items:
        # STRICT clean-math filter: zero FOBAR/SV reverse templates!
        if item.get("type") not in CLEAN_MATH_TYPES:
            continue
        query = str(item.get("query", "")).strip()
        response = str(item.get("response", "")).strip()
        if not query or not response:
            continue
        if idx % 2 == 0:
            yield "metamath_ansaug_chatml", format_chat_turn(
                tok, query, response, with_system=(idx % 4 == 0), enable_thinking=enable_thinking
            )
        else:
            yield "metamath_ansaug_raw", f"{query}\n\n{response}"
        idx += 1


def _row_subwindow_hashes(row_int32: np.ndarray, sub_len: int = 512) -> list[bytes]:
    """Return SHA-256 digests of every aligned `sub_len`-token sub-window inside `row_int32`."""
    arr = np.asarray(row_int32, dtype="<i4").reshape(-1)
    win = min(sub_len, len(arr))
    digests: list[bytes] = []
    for start in range(0, len(arr) - win + 1, win):
        digests.append(hashlib.sha256(arr[start : start + win].tobytes()).digest())
    return digests


def collect_heldout_512_hashes(
    paths: list[Path | None],
    tok: Any,
    sub_len: int = 512,
) -> set[bytes]:
    """Collect SHA-256 digests of all `sub_len`-token windows from held-out files."""
    hashes: set[bytes] = set()
    for path in paths:
        if path is None or not path.exists():
            continue
        if path.suffix == ".int32":
            arr = np.fromfile(path, dtype="<i4")
        else:
            ids = tok.encode(path.read_text(encoding="utf-8"), add_special_tokens=False)
            arr = np.asarray(ids, dtype="<i4")
        n_win = len(arr) // sub_len
        if n_win == 0:
            continue
        mat = arr[: n_win * sub_len].reshape(n_win, sub_len)
        for row in mat:
            hashes.add(hashlib.sha256(row.tobytes()).digest())
    return hashes


def check_corpus_disjointness(
    corpus_path: Path,
    row_len: int,
    heldout_hashes: set[bytes],
    sub_len: int = 512,
) -> int:
    """Verify zero sub-window overlap between corpus memmap and held-out window hashes."""
    if not heldout_hashes:
        return 0
    arr = np.memmap(corpus_path, dtype="<i4", mode="r").reshape(-1, row_len)
    overlaps = 0
    win = min(sub_len, row_len)
    for row in arr:
        for h in _row_subwindow_hashes(row, sub_len=win):
            if h in heldout_hashes:
                overlaps += 1
                break
    return overlaps


def pack_domain_rows(
    doc_iter: Iterator[tuple[str, str]],
    tok: Any,
    eos_id: int,
    out_path: Path,
    target_rows: int,
    row_len: int,
    excluded_subwindows: set[bytes],
    seen_row_hashes: set[bytes],
    sub_len: int = 512,
) -> dict[str, int]:
    """Pack tokenized documents into fixed `row_len` int32 rows, rejecting any held-out overlap."""
    packed = 0
    rejected_overlap = 0
    rejected_dup = 0
    docs_used = 0
    buf: list[int] = []
    win = min(sub_len, row_len)

    with out_path.open("wb") as stream:
        for _src, text in doc_iter:
            if packed >= target_rows:
                break
            ids = tok.encode(text, add_special_tokens=False)
            if not ids:
                continue
            if ids[-1] != eos_id:
                ids = list(ids) + [eos_id]
            docs_used += 1

            pos = 0
            n = len(ids)
            while pos < n and packed < target_rows:
                need = row_len - len(buf)
                take = min(need, n - pos)
                buf.extend(ids[pos : pos + take])
                pos += take
                if len(buf) == row_len:
                    arr = np.asarray(buf, dtype="<i4")
                    raw = arr.tobytes()
                    rhash = hashlib.sha256(raw).digest()
                    sub_hashes = _row_subwindow_hashes(arr, sub_len=win)
                    if any(sh in excluded_subwindows for sh in sub_hashes):
                        rejected_overlap += 1
                    elif rhash in seen_row_hashes:
                        rejected_dup += 1
                    else:
                        stream.write(raw)
                        seen_row_hashes.add(rhash)
                        packed += 1
                    buf = []

    if packed < target_rows:
        raise RuntimeError(
            f"Domain stream exhausted after packing {packed}/{target_rows} rows into {out_path}"
        )
    return dict(packed=packed, docs_used=docs_used, rejected_overlap=rejected_overlap, rejected_dup=rejected_dup)


def build_or_reuse_colab_corpus(
    corpus_dir: Path,
    tok: Any,
    model_id: str,
    target_tokens: int,
    row_len: int,
    seed: int,
    mix_weights: dict[str, float],
    include_wikitext2: bool,
    wiki_train_path: Path | None,
    heldout_paths: list[Path | None],
    enable_thinking: bool = True,
) -> Path:
    """Build or reuse `corpus_dir/train_{row_len}.int32` with strict 512-token disjointness."""
    corpus_dir.mkdir(parents=True, exist_ok=True)
    out_file = corpus_dir / f"train_{row_len}.int32"
    meta_file = corpus_dir / f"corpus_meta_{row_len}.json"

    total_w = sum(max(0.0, float(v)) for v in mix_weights.values())
    if total_w <= 0.0:
        raise ValueError("Domain mix weights must sum to a positive value")
    norm_mix = {k: max(0.0, float(v)) / total_w for k, v in mix_weights.items()}

    total_rows = max(1, int(math.ceil(target_tokens / float(row_len))))
    domain_rows: dict[str, int] = {}
    assigned = 0
    keys = ["web", "chat", "code", "math"]
    for k in keys[:-1]:
        n_k = int(round(total_rows * norm_mix.get(k, 0.0)))
        domain_rows[k] = n_k
        assigned += n_k
    domain_rows[keys[-1]] = max(0, total_rows - assigned)
    # Adjust largest domain if rounding overshot
    diff = total_rows - sum(domain_rows.values())
    if diff != 0:
        largest = max(domain_rows, key=lambda k: domain_rows[k])
        domain_rows[largest] += diff

    heldout_hashes = collect_heldout_512_hashes(heldout_paths, tok, sub_len=512)
    heldout_digest = hashlib.sha256(b"".join(sorted(heldout_hashes))).hexdigest()

    expected_signature = {
        "row_len": row_len,
        "num_rows": total_rows,
        "total_tokens": total_rows * row_len,
        "seed": seed,
        "domain_rows": domain_rows,
        "model_id": model_id,
        "vocab_size": int(getattr(tok, "vocab_size", 0)),
        "eos_token_id": int(tok.eos_token_id if tok.eos_token_id is not None else 0),
        "heldout_512_count": len(heldout_hashes),
        "heldout_512_digest": heldout_digest,
        "clean_math_types": sorted(CLEAN_MATH_TYPES),
        "enable_thinking": bool(enable_thinking),
    }

    if out_file.exists() and meta_file.exists():
        try:
            existing = json.loads(meta_file.read_text(encoding="utf-8"))
            expected_bytes = total_rows * row_len * 4
            if (
                out_file.stat().st_size == expected_bytes
                and all(existing.get(k) == v for k, v in expected_signature.items())
            ):
                print(
                    f"[corpus] reusing cached {out_file} ({total_rows:,} x {row_len} = {total_rows * row_len:,} tokens)",
                    flush=True,
                )
                return out_file
        except Exception as exc:
            print(f"[corpus] existing metadata mismatch/unreadable ({exc}); rebuilding...", flush=True)

    t0 = time.monotonic()
    eos_id = int(tok.eos_token_id if tok.eos_token_id is not None else 0)
    web_eos_id = eos_id
    try:
        vocab = tok.get_vocab() if hasattr(tok, "get_vocab") else {}
        if isinstance(vocab, dict) and "<|endoftext|>" in vocab:
            web_eos_id = int(vocab["<|endoftext|>"])
    except Exception:
        web_eos_id = eos_id
    raw_cache = corpus_dir / "_raw_cache"
    seen_row_hashes: set[bytes] = set()
    domain_stats: dict[str, dict[str, int]] = {}

    domain_iters = {
        "web": lambda: iter_web_docs(include_wikitext2, wiki_train_path),
        "chat": lambda: iter_chat_docs(raw_cache, tok=tok, enable_thinking=enable_thinking),
        "code": lambda: iter_code_docs(raw_cache, tok=tok, enable_thinking=enable_thinking),
        "math": lambda: iter_clean_math_docs(raw_cache, tok=tok, enable_thinking=enable_thinking),
    }

    with tempfile.TemporaryDirectory(prefix=".build_corpus_", dir=corpus_dir) as tmpdir:
        tmp = Path(tmpdir)
        part_files: dict[str, Path] = {}
        for dom in keys:
            n_dom = domain_rows[dom]
            if n_dom <= 0:
                continue
            print(f"[corpus] packing {dom}: {n_dom:,} rows x {row_len} ({n_dom * row_len:,} tokens)...", flush=True)
            dom_path = tmp / f"{dom}.int32"
            stats = pack_domain_rows(
                domain_iters[dom](),
                tok=tok,
                eos_id=(web_eos_id if dom == "web" else eos_id),
                out_path=dom_path,
                target_rows=n_dom,
                row_len=row_len,
                excluded_subwindows=heldout_hashes,
                seen_row_hashes=seen_row_hashes,
                sub_len=512,
            )
            domain_stats[dom] = stats
            part_files[dom] = dom_path
            print(f"[corpus] {dom} done: {stats}", flush=True)

        # Deterministic interleaved shuffle across domains
        rng = random.Random(seed)
        mmaps = {
            dom: np.memmap(path, dtype="<i4", mode="r", shape=(domain_rows[dom], row_len))
            for dom, path in part_files.items()
        }
        order: list[tuple[str, int]] = []
        for dom, n_dom in domain_rows.items():
            if n_dom > 0:
                order.extend((dom, i) for i in range(n_dom))
        rng.shuffle(order)

        out_tmp = tmp / out_file.name
        with out_tmp.open("wb") as out_s:
            for dom, idx in order:
                out_s.write(mmaps[dom][idx].tobytes())
            out_s.flush()
            os.fsync(out_s.fileno())
        mmaps.clear()

        overlaps = check_corpus_disjointness(out_tmp, row_len, heldout_hashes, sub_len=512)
        if overlaps > 0:
            raise RuntimeError(f"Disjointness check failed: {overlaps} rows overlapped held-out 512-token windows")

        os.replace(out_tmp, out_file)

    meta = {
        **expected_signature,
        "mix_ratios": {k: domain_rows[k] / float(total_rows) for k in keys},
        "domain_stats": domain_stats,
        "build_seconds": round(time.monotonic() - t0, 2),
        "file": out_file.name,
    }
    meta_txt = json.dumps(meta, indent=2) + "\n"
    meta_file.write_text(meta_txt, encoding="utf-8")
    (corpus_dir / "corpus_meta.json").write_text(meta_txt, encoding="utf-8")
    print(
        f"[corpus] built {out_file} ({total_rows:,} rows = {total_rows * row_len:,} tokens) in {meta['build_seconds']}s",
        flush=True,
    )
    return out_file


# ---------------------------------------------------------------------------
# Memmap Stream (Supports 512 / 2048 Row Lengths & Stage 1 -> Stage 2 Slicing)
# ---------------------------------------------------------------------------


def open_int32_rows(path: Path, row_len: int) -> np.ndarray:
    size = path.stat().st_size
    row_bytes = 4 * row_len
    if size == 0 or size % row_bytes != 0:
        raise ValueError(f"Invalid int32 corpus size {size} for row_len={row_len}: {path}")
    return np.memmap(path, dtype="<i4", mode="r").reshape(-1, row_len)


class FlexStream:
    """Shuffled int32 memmap stream supporting Stage 1 slicing (e.g. 512) and Stage 2 full rows (e.g. 2048)."""

    def __init__(self, path: Path, row_len: int, seq_len: int, seed: int) -> None:
        self.path = path
        self.row_len = row_len
        self.seed = seed
        self.raw = open_int32_rows(path, row_len)
        self.epoch = 0
        self.cursor = 0
        self.seq_len = seq_len
        self.data = self._view_for_seq_len(seq_len)
        self._shuffle()

    def _view_for_seq_len(self, seq_len: int) -> np.ndarray:
        if seq_len > self.row_len:
            raise ValueError(
                f"Requested seq_len={seq_len} exceeds corpus row_len={self.row_len} ({self.path})"
            )
        if self.row_len == seq_len:
            return self.raw
        usable = (self.row_len // seq_len) * seq_len
        if usable == self.row_len:
            return self.raw.reshape(-1, seq_len)
        # Non-divisible row_len: slice aligned prefix windows cleanly
        return self.raw[:, :usable].reshape(-1, seq_len)

    def set_seq_len(self, seq_len: int) -> None:
        if seq_len == self.seq_len:
            return
        self.seq_len = seq_len
        self.data = self._view_for_seq_len(seq_len)
        self.epoch += 1
        self.cursor = 0
        self._shuffle()

    def _shuffle(self) -> None:
        rng = np.random.default_rng(self.seed + self.epoch * 1009 + self.seq_len)
        self.order = rng.permutation(len(self.data))

    def batch(self, n: int, device: torch.device) -> torch.Tensor:
        parts = []
        rem = n
        while rem > 0:
            take = min(rem, len(self.order) - self.cursor)
            parts.append(self.order[self.cursor : self.cursor + take])
            self.cursor += take
            rem -= take
            if self.cursor >= len(self.order):
                self.epoch += 1
                self.cursor = 0
                self._shuffle()
        idx = np.concatenate(parts)
        arr = np.array(self.data[idx], dtype=np.int64, copy=True)
        return torch.from_numpy(arr).to(device=device, dtype=torch.long)


# ---------------------------------------------------------------------------
# Model Conversion, Warm-Start Checkpoint Loading, Calibration & Export
# ---------------------------------------------------------------------------


def load_hf_causal_lm(model_id: str, dtype: torch.dtype, trust_remote_code: bool = True) -> nn.Module:
    from transformers import AutoModelForCausalLM

    kwargs: dict[str, Any] = {"attn_implementation": "sdpa", "trust_remote_code": trust_remote_code}
    try:
        return AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype, **kwargs)
    except TypeError:
        return AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype, **kwargs)


def build_conversion_spec(teacher: nn.Module, a: argparse.Namespace) -> tuple[ConversionSpec, int]:
    txt_cfg = getattr(teacher.config, "text_config", teacher.config)
    num_loops = int(getattr(txt_cfg, "num_loops", 1) or 1)
    num_src_layers = len(teacher.model.layers) * num_loops
    req_coarse = int(getattr(a, "num_coarse_layers", 0) or 0)
    coarse = req_coarse if req_coarse > 0 else (num_src_layers - a.num_local_dec_layers)
    if coarse < 1:
        raise ValueError(
            f"Split needs at least 1 encoder layer (teacher has {num_src_layers} logical layers, "
            f"--num-local-dec-layers={a.num_local_dec_layers}, --num-coarse-layers={req_coarse})"
        )
    lora_enabled = a.adapt_mode == "lora"

    spec_field_names = {f.name for f in dataclass_fields(ConversionSpec)}
    kwargs: dict[str, Any] = dict(
        chunk_sizes=(4,),
        converter_prefix_lengths=(a.converter_prefix_len,),
        encoder_layers=(coarse,),
        decoder_layers=(a.num_local_dec_layers,),
        grounded_l1_recgen=True,
        boundary_biased_chunker=(a.chunker_init == "boundary_biased"),
        token_adapter_type=a.token_adapter_type,
        token_adapter_hidden_dim=(a.token_adapter_hidden_dim or None),
        decoder_overlap_tokens=a.decoder_overlap_tokens,
        early_token_layers=a.early_token_layers,
        recursive_loss_weight=0.0,
        freeze_coarse_backbone=lora_enabled,
        lora=LoRAConfig(
            enabled=lora_enabled,
            rank=a.lora_rank if lora_enabled else 0,
            alpha=a.lora_alpha,
            target_modules=(
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ),
        ),
    )

    # Forward-compatible optional ConversionSpec flags
    tap_layers = parse_int_list(a.encoder_tap_layers)
    global_layers = parse_int_list(a.encoder_global_layers)
    optional_requests: list[tuple[str, Any, bool]] = [
        ("encoder_tap_layers", tap_layers, len(tap_layers) > 0),
        (
            "encoder_sliding_window",
            (a.encoder_sliding_window if a.encoder_sliding_window > 0 else None),
            a.encoder_sliding_window > 0,
        ),
        ("encoder_global_layers", global_layers, len(global_layers) > 0),
        ("mtp_draft_steps", a.mtp_draft_steps, a.mtp_draft_steps > 0),
    ]
    for field_name, value, explicitly_requested in optional_requests:
        if field_name in spec_field_names:
            kwargs[field_name] = value
        elif explicitly_requested:
            raise ValueError(
                f"Option --{field_name.replace('_', '-')} was requested ({value!r}), "
                f"but ConversionSpec in this codebase does not define field '{field_name}'."
            )

    return ConversionSpec(**kwargs), coarse - 1


def unwrap_state_dict(raw: Any) -> dict[str, torch.Tensor]:
    if isinstance(raw, dict):
        if "model_state_dict" in raw and isinstance(raw["model_state_dict"], dict):
            return raw["model_state_dict"]
        if "model" in raw and isinstance(raw["model"], dict):
            return raw["model"]
        return raw
    raise ValueError(f"Unsupported checkpoint payload type: {type(raw).__name__}")


def load_init_checkpoint(model: RecGenModel, ckpt_path: Path, teacher: nn.Module) -> None:
    """Load a full or stripped non-embed checkpoint into `model`, auto-restoring frozen teacher embeddings."""
    state = unwrap_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True))
    emb_w = teacher.model.embed_tokens.weight.detach().to(device="cpu", dtype=model.dec_embed.weight.dtype)
    head_w = teacher.lm_head.weight.detach().to(device="cpu", dtype=model.lm_head.weight.dtype)
    if "enc_embed.weight" not in state:
        state["enc_embed.weight"] = emb_w
    if "dec_embed.weight" not in state:
        state["dec_embed.weight"] = emb_w
    if "lm_head.weight" not in state:
        state["lm_head.weight"] = head_w

    # If the checkpoint contains merged weights while `model` uses LoRA, map base weights cleanly.
    model_keys = set(model.state_dict().keys())
    if any(k.endswith(".base.weight") for k in model_keys) and not any(k.endswith(".base.weight") for k in state):
        remapped: dict[str, torch.Tensor] = {}
        for k, v in state.items():
            base_k = k[:-7] + ".base.weight" if k.endswith(".weight") else (k[:-5] + ".base.bias" if k.endswith(".bias") else k)
            if base_k in model_keys:
                remapped[base_k] = v
            else:
                remapped[k] = v
        # Keep fresh LoRA A/B weights initialized in model
        for k, v in model.state_dict().items():
            if k.endswith((".lora_a", ".lora_b")) and k not in remapped:
                remapped[k] = v.detach().cpu()
        state = remapped

    if "decoders.0.norm.weight" in state and getattr(model.decoders[0], "norm", None) is None:
        model.decoders[0].norm = RMSNorm(model.config.decoder_embed_dim, eps=model.config.rms_norm_eps).to(
            device=model.dec_embed.weight.device
        )

    model.load_state_dict(state, strict=True)
    # Keep trainable parameters in FP32 master weights
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    print(f"[init] warm-started weights from {ckpt_path}", flush=True)


@torch.no_grad()
def alias_frozen_teacher_weights(
    m: RecGenModel,
    teacher: nn.Module,
    *,
    alias_encoder_base: bool = True,
) -> int:
    """Zero-copy alias frozen embeddings, lm_head, and frozen coarse LoRA base weights to teacher."""
    aliased_params = 0

    def _try_alias(dst_mod: nn.Module, dst_attr: str, src_param: nn.Parameter) -> None:
        nonlocal aliased_params
        cur = getattr(dst_mod, dst_attr, None)
        if not isinstance(cur, nn.Parameter) or cur.requires_grad:
            return
        if cur.shape == src_param.shape and cur.device == src_param.device and cur.dtype == src_param.dtype:
            setattr(dst_mod, dst_attr, src_param)
            aliased_params += int(src_param.numel())

    _try_alias(m.enc_embed, "weight", teacher.model.embed_tokens.weight)
    _try_alias(m.dec_embed, "weight", teacher.model.embed_tokens.weight)
    if hasattr(teacher, "lm_head") and teacher.lm_head is not None:
        _try_alias(m.lm_head, "weight", teacher.lm_head.weight)

    if alias_encoder_base and hasattr(m.encoders[-1], "layers"):
        enc_layers = m.encoders[-1].layers
        src_layers = teacher.model.layers
        if len(enc_layers) <= len(src_layers):
            for idx, blk in enumerate(enc_layers):
                src_blk = src_layers[idx]
                for dst_parent, src_parent, names in (
                    (blk.self_attn, src_blk.self_attn, ("q_proj", "k_proj", "v_proj", "o_proj")),
                    (blk.mlp, src_blk.mlp, ("gate_proj", "up_proj", "down_proj")),
                ):
                    for pname in names:
                        dmod = getattr(dst_parent, pname, None)
                        smod = getattr(src_parent, pname, None)
                        if dmod is None or smod is None or not hasattr(smod, "weight"):
                            continue
                        if isinstance(dmod, LoRALinear):
                            _try_alias(dmod.base, "weight", smod.weight)
                        elif isinstance(dmod, nn.Linear):
                            _try_alias(dmod, "weight", smod.weight)
    return aliased_params


def convert_student(teacher: nn.Module, a: argparse.Namespace) -> tuple[RecGenModel, int]:
    spec, boundary_layer = build_conversion_spec(teacher, a)
    RecGenModel.set_fused_kernels(getattr(a, "fused_kernels", False))
    m, _ = convert_from_hf_causal_lm(teacher, spec)
    for mod in (m.enc_embed, m.dec_embed, m.lm_head):
        assert not mod.weight.requires_grad
    for p in m.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    if a.init_from_ckpt is not None:
        load_init_checkpoint(m, a.init_from_ckpt, teacher)
    aliased = 0
    if getattr(a, "alias_frozen_weights", False):
        aliased = alias_frozen_teacher_weights(
            m, teacher, alias_encoder_base=(a.init_from_ckpt is None)
        )
    if getattr(a, "curriculum_mode", None) == "wsd_12_48_40":
        for block in m.decoders[0].layers[1:-1]:
            block.requires_grad_(False)
            for name, mod in list(block.named_modules()):
                if isinstance(mod, nn.Linear):
                    block.set_submodule(name, LoRALinear(mod, a.p1b_mid_lora_rank, a.p1b_mid_lora_alpha))
    m.enable_packed_projections(getattr(a, "pack_projections", False))
    ckpt_mode = getattr(a, "grad_ckpt_mode", "auto")
    if ckpt_mode == "auto":
        ckpt_mode = "full" if a.grad_ckpt else "off"
    m.set_gradient_checkpointing(mode=ckpt_mode)
    n_train = sum(p.numel() for p in m.parameters() if p.requires_grad)
    print(
        f"[model] embed_tokens & lm_head frozen; trainable params={n_train:,}, "
        f"boundary_layer={boundary_layer}, aliased_frozen_params={aliased:,}, grad_ckpt={ckpt_mode}",
        flush=True,
    )
    return m, boundary_layer


def fp8_backbone_module_filter(mod: nn.Module, fqn: str) -> bool:
    """Allow FP8 linear conversion ONLY on F^(1)/G^(1) transformer backbone linears (divisible by 16).

    Strictly protects embeddings, lm_head, chunkers, converters, token adapters, MTP drafter,
    norms, and LoRA adapters in BF16/FP32 for lossless stability.
    """
    if type(mod) is not nn.Linear or fqn.endswith(".base"):
        return False
    if (mod.in_features % 16) != 0 or (mod.out_features % 16) != 0:
        return False
    protected_tokens = (
        "embed",
        "lm_head",
        "chunkers",
        "converters",
        "dec_token_adapter",
        "mtp_drafter",
        "loop_norm",
        "lora_",
    )
    if any(tok in fqn for tok in protected_tokens):
        return False
    allowed_prefixes = ("encoders.", "decoders.", "early_token_decoder.", "model.layers.", "layers.")
    return fqn.startswith(allowed_prefixes)


def _strip_te_metadata(module, state, prefix, metadata):
    state.pop(prefix + "_extra_state", None)


def _restore_te_metadata(module, state, prefix, metadata, strict, missing, unexpected, errors):
    # Plain Tier 1 checkpoints contain no runtime scaling history.
    state.setdefault(prefix + "_extra_state", None)


def _convert_te(m, te):
    eligible = [(name, layer) for name, layer in m.named_modules()
                if fp8_backbone_module_filter(layer, name)]
    for name, layer in eligible:
        new = te.Linear(layer.in_features, layer.out_features, bias=layer.bias is not None,
                        params_dtype=layer.weight.dtype, device=layer.weight.device)
        new.weight = layer.weight
        if layer.bias is not None:
            new.bias = layer.bias
        new.train(layer.training)
        new.register_state_dict_post_hook(_strip_te_metadata)
        new.register_load_state_dict_pre_hook(_restore_te_metadata)
        m.set_submodule(name, new)
    return len(eligible)


def _fp8_context(model):
    recipe = getattr(model, "_te_recipe", None)
    if recipe is None:
        return nullcontext()
    import transformer_engine.pytorch as te
    return te.fp8_autocast(enabled=True, fp8_recipe=recipe)


def apply_fp8_training_to_backbones(m: nn.Module, device: torch.device, recipe: str = "tensorwise") -> int:
    """Apply opt-in Float8 linear training to F^(1)/G^(1) backbone blocks on SM89+/SM90+."""
    if device.type != "cuda":
        raise RuntimeError("--fp8-training requires a CUDA GPU with SM89+ (Ada/Hopper/Blackwell).")
    if getattr(torch.version, "hip", None) is None:
        major, minor = torch.cuda.get_device_capability(device)
        if (major, minor) < (8, 9):
            raise RuntimeError(
                f"--fp8-training requires CUDA SM89+ (Ada/Hopper/Blackwell); detected SM{major}{minor}."
            )
    frozen = freeze_fp8_linears(m)
    if not any(fp8_backbone_module_filter(mod, name) for name, mod in m.named_modules()):
        return frozen
    if recipe == "te":
        try:
            import transformer_engine.pytorch as te
            from transformer_engine.common.recipe import DelayedScaling
        except ImportError as exc:
            raise ImportError("--fp8-recipe te requires NVIDIA Transformer Engine") from exc
        from transformer_engine.common import recipe as te_recipe
        # MXFP8 requires Blackwell. Hopper uses delayed scaling.
        mx = getattr(te_recipe, "MXFP8BlockScaling", None)
        m._te_recipe = mx() if mx and torch.cuda.get_device_capability(device)[0] >= 10 else DelayedScaling()
        return frozen + _convert_te(m, te)
    try:
        from torchao.float8 import Float8LinearConfig, convert_to_float8_training  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "--fp8-training requires torchao (`pip install torchao`)."
        ) from exc
    eligible = sum(1 for name, mod in m.named_modules() if fp8_backbone_module_filter(mod, name))
    cfg = Float8LinearConfig.from_recipe_name("rowwise") if recipe == "rowwise" else Float8LinearConfig()
    convert_to_float8_training(m, config=cfg, module_filter_fn=fp8_backbone_module_filter)
    return frozen + eligible


def compile_transformer_backbones(m: RecGenModel, teacher: nn.Module) -> int:
    """Apply in-place block-level `torch.compile(dynamic=True)` preserving exact state_dict keys."""
    if not hasattr(nn.Module, "compile"):
        return 0
    config = torch._dynamo.config
    if hasattr(config, "recompile_limit"):
        config.recompile_limit = max(getattr(config, "recompile_limit", 8), 64)
    elif hasattr(config, "cache_size_limit"):
        config.cache_size_limit = max(config.cache_size_limit, 64)
    if hasattr(config, "accumulated_recompile_limit"):
        config.accumulated_recompile_limit = max(getattr(config, "accumulated_recompile_limit", 256), 1024)
    elif hasattr(config, "accumulated_cache_size_limit"):
        config.accumulated_cache_size_limit = max(config.accumulated_cache_size_limit, 1024)
    compiled = 0
    for stack in list(m.encoders) + list(m.decoders) + ([m.early_token_decoder] if m.early_token_decoder is not None else []):
        layers = getattr(stack, "layers", None)
        if layers is None:
            continue
        for blk in layers:
            blk.compile(dynamic=True)
            compiled += 1
    t_layers = getattr(getattr(teacher, "model", None), "layers", None)
    if t_layers is not None:
        for blk in t_layers:
            blk.compile(dynamic=True)
            compiled += 1
    return compiled


@torch.no_grad()
def export_merged_bf16_state_dict(
    m: RecGenModel,
    strip_embeddings: bool = True,
) -> dict[str, torch.Tensor]:
    """Export CPU BF16 state_dict, non-destructively merging any LoRALinear adapters.

    When `strip_embeddings=True`, omits frozen `enc_embed.weight`, `dec_embed.weight`, and
    `lm_head.weight` (saving 311-622 MB on Colab exports).
    """
    out, unique = {}, {}
    packed = {}
    merged = set()
    static_buffers = set()
    for name, mod in m.named_modules(remove_duplicate=False):
        if hasattr(mod, "qkv_proj") and hasattr(mod, "_qkv_dims"):
            packed[name + ".qkv_proj"] = (("q_proj", "k_proj", "v_proj"), mod._qkv_dims)
        if hasattr(mod, "gate_up_proj") and hasattr(mod, "intermediate_size"):
            packed[name + ".gate_up_proj"] = (("gate_proj", "up_proj"), (mod.intermediate_size,) * 2)
        if isinstance(mod, (LoRALinear, PackedLoRA)):
            merged.add(name)
            out[name + ".weight"] = mod.merged_weight().to(device="cpu", dtype=torch.bfloat16)
            if mod.base.bias is not None:
                out[name + ".bias"] = mod.base.bias.detach().to(device="cpu", dtype=torch.bfloat16)
        elif isinstance(mod, FrozenFP8Linear):
            static_buffers.update((name + ".weight_fp8", name + ".scale", name + ".weight_fp8_t"))
            if name.removesuffix(".base") not in merged:
                out[name + ".weight"] = mod.master_weight(device=torch.device("cpu"), dtype=torch.bfloat16)

    for name, tensor in m.state_dict().items():
        if name.endswith("_extra_state") or name in static_buffers:
            continue
        if not isinstance(tensor, torch.Tensor) or not tensor.is_floating_point():
            continue
        if strip_embeddings and name in STRIPPED_EMBED_KEYS:
            continue
        if any(name.startswith(prefix + ".") for prefix in merged):
            continue
        key = (tensor.data_ptr(), tuple(tensor.shape), tuple(tensor.stride()))
        if key not in unique:
            unique[key] = tensor.detach().to(device="cpu", dtype=torch.bfloat16)
        out[name] = unique[key]

    for path, (names, dims) in packed.items():
        for suffix in ("weight", "bias"):
            value = out.pop(f"{path}.{suffix}", None)
            if value is not None:
                for key, part in zip(names, value.split(dims)):
                    out[f"{path.rsplit('.', 1)[0]}.{key}.{suffix}"] = part
    return out


def atomic_save(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    try:
        torch.save(obj, tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        print(json.dumps(record, allow_nan=False), file=f)


# ---------------------------------------------------------------------------
# Optimizer & Staged Unfreezing + Cosine LR Schedule
# ---------------------------------------------------------------------------


def _bf16_master(name, param):
    return (param.ndim == 2 and name.startswith(("encoders.", "decoders.", "early_token_decoder."))
            and name.endswith(".weight") and "adapter" not in name)


def _group_lr_telemetry(opt: torch.optim.Optimizer) -> dict[str, float]:
    """Build collision-free group LR telemetry (distinct `<group>_muon` keys for Muon groups)."""
    out: dict[str, float] = {}
    for g in opt.param_groups:
        key = f"{g['name']}_muon" if g.get("muon") else str(g["name"])
        out[key] = float(g["lr"])
    return out


def build_optimizer(m: RecGenModel, a: argparse.Namespace) -> tuple[torch.optim.Optimizer, list[nn.Parameter]]:
    """Build AdamW with separate groups: bridges, decoder, encoder, lora."""
    grouped: dict[tuple[str, float, bool, float, float], list[nn.Parameter]] = defaultdict(list)
    backbone_params: list[nn.Parameter] = []

    lora_param_meta: dict[int, tuple[float, str]] = {}
    for mod in m.modules():
        if isinstance(mod, LoRALinear):
            lora_param_meta[id(mod.lora_a)] = (float(mod.scaling), "a")
            lora_param_meta[id(mod.lora_b)] = (float(mod.scaling), "b")
        elif isinstance(mod, PackedLoRA):
            for ad in mod.adapters:
                lora_param_meta[id(ad.lora_a)] = (float(ad.scaling), "a")
                lora_param_meta[id(ad.lora_b)] = (float(ad.scaling), "b")

    loraplus_ratio = float(getattr(a, "muon_loraplus_ratio", 4.0))
    muon_scaling = str(getattr(a, "muon_scaling", "spectral_mup"))

    wsd = getattr(a, "curriculum_mode", None) == "wsd_12_48_40"
    for name, p in m.named_parameters():
        if not p.requires_grad:
            continue
        if wsd:
            if name.startswith("chunkers."):
                group = "bridges_enc"
            elif name.startswith("encoders."):
                group = "lora_enc" if a.adapt_mode == "lora" else "encoder"
            elif name.startswith(("decoders.", "early_token_decoder.", "final_norm.")):
                group = "lora_dec_mid" if name.endswith((".lora_a", ".lora_b")) else "decoder_iface"
            else:
                group = "bridges_dec"
        elif name.endswith((".lora_a", ".lora_b")):
            group = "lora"
            backbone_params.append(p)
        elif name.startswith(("decoders.", "early_token_decoder.", "final_norm.")):
            group = "decoder"
            backbone_params.append(p)
        elif name.startswith("encoders."):
            group = "encoder"
            backbone_params.append(p)
        else:
            group = "bridges"
        wd = a.weight_decay if p.ndim >= 2 else 0.0
        muon_lora_lr = float(getattr(a, "muon_lora_lr", 0.001))
        is_bridge_2d = p.ndim == 2 and name.startswith(("chunkers.", "converters.", "dec_token_adapter."))
        # Keep temporary decoder MidLoRA strictly on AdamW to avoid pretrained G^(1) shock in P1b.
        is_enc_lora_2d = (
            p.ndim == 2
            and muon_lora_lr > 0.0
            and group != "lora_dec_mid"
            and name.endswith((".lora_a", ".lora_b"))
        )
        muon = getattr(a, "optimizer_mode", "adamw") == "hybrid_muon" and (is_bridge_2d or is_enc_lora_2d)
        lora_scale_inv = 1.0
        loraplus_mult = 1.0
        if muon and is_enc_lora_2d and id(p) in lora_param_meta:
            scaling, role = lora_param_meta[id(p)]
            if scaling > 0.0:
                lora_scale_inv = 1.0 / scaling
            if role == "b":
                loraplus_mult = loraplus_ratio
        grouped[(group, wd, muon, lora_scale_inv, loraplus_mult)].append(p)

    lr_map = {
        "bridges": a.lr_bridges,
        "decoder": a.lr_decoder,
        "encoder": a.lr_encoder,
        "lora": a.lr_lora,
        "bridges_enc": a.lr_bridges,
        "bridges_dec": a.lr_bridges,
        "decoder_iface": a.lr_decoder,
        "lora_enc": a.lr_lora,
        "lora_dec_mid": 1.5e-4,
    }
    param_groups = []
    muon_groups = []
    for (gname, wd, muon, lora_scale_inv, loraplus_mult), params in grouped.items():
        if muon:
            muon_peak = float(getattr(a, "muon_lora_lr", 0.001)) if gname in ("lora", "lora_enc") else a.muon_lr
            muon_groups.append(
                dict(
                    name=gname,
                    params=params,
                    peak=muon_peak,
                    lr=muon_peak,
                    weight_decay=a.muon_wd,
                    muon=True,
                    scaling_mode=muon_scaling,
                    lora_scale_inv=lora_scale_inv,
                    loraplus_mult=loraplus_mult,
                )
            )
            continue
        peak = lr_map[gname]
        param_groups.append(
            dict(name=gname, params=params, peak=peak, lr=peak, weight_decay=wd)
        )

    opt_name = getattr(a, "optimizer", "adamw")
    if getattr(a, "bf16_sr", False):
        if opt_name != "adamw8bit" or not m.lm_head.weight.is_cuda:
            raise ValueError("--bf16-sr requires CUDA and --optimizer adamw8bit")
        from torchao.optim import AdamW8bit
        for name, param in m.named_parameters():
            if param.requires_grad and _bf16_master(name, param):
                param.data = param.data.bfloat16()
        opt = AdamW8bit(param_groups, betas=(0.9, 0.95), eps=1e-8, bf16_stochastic_round=True)
    elif opt_name == "adamw8bit":
        try:
            import bitsandbytes as bnb  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError("--optimizer adamw8bit requires bitsandbytes (`pip install bitsandbytes`).") from exc
        opt = bnb.optim.AdamW8bit(param_groups, betas=(0.9, 0.95), eps=1e-8)
    else:
        use_fused = m.lm_head.weight.is_cuda
        opt = torch.optim.AdamW(param_groups, betas=(0.9, 0.95), eps=1e-8, fused=use_fused)
    if muon_groups:
        opt = HybridMuon(opt, muon_groups, a.muon_momentum, a.muon_ns_steps, scaling_mode=muon_scaling)
    return opt, backbone_params


ENCODER_GROUPS = frozenset({"bridges_enc", "lora_enc", "encoder"})


def _merge_mid_adapters(m: RecGenModel, opt: torch.optim.Optimizer, a: argparse.Namespace) -> None:
    """Retire temporary adapters, keeping the seam optimizer and encoder variance warm."""
    opt.zero_grad(set_to_none=True)
    for group in list(opt.param_groups):
        if group["name"] == "lora_dec_mid":
            for param in group["params"]:
                param.grad = None
                opt.state.pop(param, None)
        elif group["name"] in ENCODER_GROUPS:
            for param in group["params"]:
                param.requires_grad_(True)
                state = opt.state.get(param, {})
                if "momentum_buffer" in state:
                    state["momentum_buffer"].zero_()
                if "exp_avg" in state:
                    if getattr(a, "bf16_sr", False):
                        # torchao quantized buffers implement copy_ but not zero_.
                        state["exp_avg"].copy_(torch.zeros_like(param))
                    else:
                        state["exp_avg"].zero_()
                elif "state1" in state:  # bitsandbytes AdamW8bit
                    state["state1"].zero_()
                    for key in ("absmax1", "max1", "new_max1"):
                        if key in state:
                            state[key].zero_()
    opt.param_groups[:] = [g for g in opt.param_groups if g["name"] != "lora_dec_mid"]

    interior = m.decoders[0].layers[1:-1]
    for block in interior:
        for name, mod in list(block.named_modules()):
            if isinstance(mod, (LoRALinear, PackedLoRA)):
                block.set_submodule(name, mod.merge_to_linear())
        block.float().requires_grad_(True)
        if getattr(a, "bf16_sr", False):
            for name, param in block.named_parameters():
                if _bf16_master("decoders." + name, param):
                    param.data = param.data.bfloat16()
    if a.fp8_training and len(interior):
        # Restrict torchao conversion to the new projections. Keep existing FP8 modules intact.
        scope = nn.Module()
        scope.layers = interior
        count = apply_fp8_training_to_backbones(scope, m.lm_head.weight.device, a.fp8_recipe)
        if getattr(m, "_te_recipe", None) is None:
            m._te_recipe = getattr(scope, "_te_recipe", None)
        print(f"[fp8] enabled training on {count} merged decoder projections", flush=True)

    peak = a.lr_decoder * a.p2_merged_lr_scale
    grouped = defaultdict(list)
    for param in interior.parameters():
        grouped[a.weight_decay if param.ndim >= 2 else 0.0].append(param)
    for wd, params in grouped.items():
        add_group = opt.add_adam_group if isinstance(opt, HybridMuon) else opt.add_param_group
        add_group(dict(name="decoder_mid", params=params, peak=peak, lr=peak, weight_decay=wd))


def transition_p1b_to_p2(m: RecGenModel, opt: torch.optim.Optimizer, a: argparse.Namespace) -> None:
    _merge_mid_adapters(m, opt, a)
    # Drop loop locals holding old modules/parameter groups before reclaiming memory.
    gc.collect()
    if m.lm_head.weight.is_cuda:
        torch.cuda.empty_cache()


def _set_group_lr(group, lr):
    if isinstance(group["lr"], torch.Tensor):
        group["lr"].fill_(lr)
    else:
        group["lr"] = lr


class WSDCurriculum:
    """Zero-based phase boundaries. Reserve a step per phase even for a four-step smoke run."""

    def __init__(self, a: argparse.Namespace):
        self.args = a
        n = a.total_steps
        self.p1b = max(1, min(n - 3, round(n * a.p1a_frac)))
        self.p2 = max(self.p1b + 1, min(n - 2, round(n * (a.p1a_frac + a.p1b_frac))))
        self.decay = max(self.p2 + 1, min(n - 1, round(n * (a.p1a_frac + a.p1b_frac + a.p2a_frac))))
        self.phase = ""
        self.history: deque[float] = deque(maxlen=121)
        self.grad_ema = self.peak_grad = 0.0
        self.hits = 0
        if a.p1a_adaptive_ema:
            self.p1b = max(1, min(self.p2 - 1, int(n * 0.15)))

    def observe(self, completed: int, metrics: dict[str, Any]) -> None:
        if not self.args.p1a_adaptive_ema or self.phase != "p1a" or metrics["skipped"]:
            return
        n = self.args.total_steps
        beta = 0.95 if self.history else 0.0
        self.grad_ema = beta * self.grad_ema + (1 - beta) * metrics["grad_norm"]
        self.history.append(beta * (self.history[-1] if self.history else 0) + (1 - beta) * metrics["boundary"])
        if completed >= self.args.warmup_frac * n:
            self.peak_grad = max(self.peak_grad, self.grad_ema)
        if completed < 0.08 * n or completed % 25 or len(self.history) < 121:
            return
        plateau = self.history[-1] <= 0.26 and self.history[-1] >= 0.985 * self.history[0]
        self.hits = self.hits + 1 if plateau and self.grad_ema <= max(2.5, 0.2 * self.peak_grad) else 0
        if self.hits >= 2:
            self.p1b = completed

    def apply(self, m: RecGenModel, opt: torch.optim.Optimizer, step: int) -> dict[str, float]:
        a = self.args
        n = a.total_steps
        if step < self.p1b:
            phase = "p1a"
        elif step < self.p2:
            phase = "p1b"
        elif step < self.decay:
            phase = "p2a"
        else:
            phase = "p2b"
        if phase != self.phase:
            if phase == "p2a":
                transition_p1b_to_p2(m, opt, a)
            else:
                opt.zero_grad(set_to_none=True)
        lrs = {}
        for group in opt.param_groups:
            name = group["name"]
            encoder = name in ENCODER_GROUPS
            active = step >= self.p2 or encoder == (phase == "p1a")
            if phase != self.phase:
                for param in group["params"]:
                    param.requires_grad_(active)
            if not active:
                factor = 0.0
            elif phase == "p2b":
                progress = 1.0 if self.decay == n - 1 else (step - self.decay) / (n - 1 - self.decay)
                factor = 0.525 + 0.475 * math.cos(math.pi * progress)
            elif step >= self.p2 and (encoder or name == "decoder_mid"):
                factor = min(1.0, (step - self.p2 + 1) / max(1, round(n * a.p2_unfreeze_ramp_frac)))
            elif encoder:
                boost = {"bridges_enc": 1.2, "lora_enc": 1.5}.get(name, 1.0)
                factor = boost * min(1.0, (step + 1) / max(1, round(n * a.warmup_frac)))
            else:
                ramp = 0.03 if name == "decoder_iface" else a.warmup_frac
                factor = min(1.0, (step - self.p1b + 1) / max(1, round(n * ramp)))
            lr_val = group["peak"] * factor
            if group.get("muon"):
                lrs[f"{name}_muon"] = lr_val
                lrs.setdefault(name, lr_val)
            else:
                lrs[name] = lr_val
            _set_group_lr(group, lr_val)
        self.phase = phase
        return lrs


def apply_lr_and_unfreeze_schedule(
    opt: torch.optim.Optimizer,
    step: int,
    total_steps: int,
    a: argparse.Namespace,
    backbone_params: list[nn.Parameter],
) -> tuple[dict[str, float], bool]:
    """Apply staged backbone unfreezing + linear ramp + cosine decay to 10% of peak.

    Args:
        step: 0-indexed optimizer step (`0 .. total_steps - 1`).
    Returns:
        (lrs_by_group_name, is_backbone_frozen)
    """
    S = max(1, int(total_steps))
    s = step + 1  # 1-indexed

    freeze_steps = int(round(a.freeze_backbone_frac * S)) if a.freeze_backbone_frac > 0.0 else 0
    freeze_steps = min(freeze_steps, max(0, S - 1))
    ramp_steps = int(round(a.unfreeze_ramp_frac * S)) if a.unfreeze_ramp_frac > 0.0 else 0
    if a.unfreeze_ramp_frac > 0.0 and ramp_steps == 0:
        ramp_steps = 1

    warmup_steps = max(1, math.ceil(a.warmup_frac * S)) if a.warmup_frac > 0.0 else 0

    # Always-active bridges schedule: linear warmup -> cosine decay to 10% of peak
    if warmup_steps > 0 and s <= warmup_steps:
        bridge_factor = s / float(warmup_steps)
    else:
        prog = min(1.0, max(0.0, (s - warmup_steps) / float(max(1, S - warmup_steps))))
        bridge_factor = 0.55 + 0.45 * math.cos(math.pi * prog)

    # Backbone schedule (decoder, encoder, lora)
    backbone_frozen = step < freeze_steps
    for p in backbone_params:
        p.requires_grad_(not backbone_frozen)

    if backbone_frozen:
        backbone_factor = 0.0
    elif freeze_steps == 0 and ramp_steps == 0:
        backbone_factor = bridge_factor
    else:
        u = step - freeze_steps + 1  # 1-indexed step since unfreezing
        ramp = min(1.0, u / float(ramp_steps)) if ramp_steps > 0 else 1.0
        decay_start = freeze_steps + ramp_steps
        if s <= decay_start:
            cos_factor = 1.0
        else:
            prog = min(1.0, max(0.0, (s - decay_start) / float(max(1, S - decay_start))))
            cos_factor = 0.55 + 0.45 * math.cos(math.pi * prog)
        backbone_factor = ramp * cos_factor

    lrs: dict[str, float] = {}
    for group in opt.param_groups:
        gname = group["name"]
        factor = bridge_factor if gname == "bridges" else backbone_factor
        lr = group["peak"] * factor
        _set_group_lr(group, lr)
        lrs[gname] = lr

    return lrs, backbone_frozen


# ---------------------------------------------------------------------------
# Forward Helpers, Calibration, On-Policy Rollouts & Step Update
# ---------------------------------------------------------------------------


def resolve_amp_dtype(device: torch.device, requested: str = "auto") -> torch.dtype:
    if device.type != "cuda":
        return torch.float32
    if requested == "bf16":
        return torch.bfloat16
    if requested == "fp16":
        return torch.float16
    # On NVIDIA Turing (SM 7.5, e.g. T4), native BF16 tensor cores are absent; use FP16 + GradScaler.
    if getattr(torch.version, "hip", None) is None:
        major, _ = torch.cuda.get_device_capability(device)
        if major < 8:
            return torch.float16
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def autocast_ctx(x: torch.Tensor, amp_dtype: torch.dtype = torch.bfloat16):
    return torch.autocast("cuda", dtype=amp_dtype) if x.is_cuda else nullcontext()


@torch.no_grad()
def teacher_targets(teacher: nn.Module, x: torch.Tensor, layer: int, tap_layers=()):
    with capture_teacher_taps(teacher.model.layers, tap_layers or (layer,)) as capture, capture() as captured:
        h = teacher.model(input_ids=x, use_cache=False).last_hidden_state
    return h, captured if tap_layers else captured[layer]


@torch.no_grad()
def calibrate_student(
    m: RecGenModel, teacher: nn.Module, x: torch.Tensor, layer: int, amp_dtype: torch.dtype = torch.bfloat16
) -> None:
    def median_rms(h: torch.Tensor) -> float:
        return float(h.float().square().mean(-1).sqrt().median().item())

    with autocast_ctx(x, amp_dtype):
        _, boundary = teacher_targets(teacher, x, layer)
        embed = median_rms(teacher.model.embed_tokens(x[:, 3::4]))
        target = median_rms(boundary)

        def measure() -> dict[str, float]:
            emb = m.enc_embed(x)
            chunk = m.chunkers[0](emb)
            enc_out = m.encoders[0](chunk)
            enc = enc_out[0]
            adapter_rms = (
                median_rms(m.dec_token_adapter.norm(emb[:, 3::4]))
                if hasattr(m.dec_token_adapter, "norm")
                else median_rms(emb[:, 3::4])
            )
            return dict(chunker=median_rms(chunk), encoder=median_rms(enc), adapter=adapter_rms)

        before = measure()
        m.calibrate_boundary_gains(embed, target)
        after = measure()
        print(
            json.dumps(
                dict(
                    event="boundary_calibration",
                    boundary_layer=layer,
                    teacher_embed=round(embed, 5),
                    teacher_boundary=round(target, 5),
                    before=before,
                    after=after,
                )
            ),
            flush=True,
        )


def student_forward_packed(
    m: RecGenModel,
    x: torch.Tensor,
    frozen_encoder: bool = False,
    tap_outputs: list[torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Run grounded L=1 parallel student forward pass.

    Uses the fast packed path when encoder taps and MTP are inactive, and falls back to
    `m.forward(..., return_logits=False, return_boundary_state=True)` for forward compatibility
    when encoder taps or MTP heads are enabled.
    """
    has_taps = bool(getattr(m.config, "encoder_tap_layers", ()))
    has_mtp = int(getattr(m.config, "mtp_draft_steps", 0)) > 0

    if frozen_encoder or tap_outputs is not None:
        with torch.no_grad() if frozen_encoder else nullcontext():
            states, taps = m._encode_blocks(x, return_top_taps=True)
            top = states[-1]
            if tap_outputs is not None and taps:
                tap_outputs.extend(taps)
        start = m.start_latent.to(top.dtype).expand(x.shape[0], 1, -1)
        cond = torch.cat((start, top[:, :-1]), dim=1)
        cond_taps = [torch.cat((start, t[:, :-1]), dim=1) for t in taps] if taps else None
        hidden = m.final_norm(m._decode_token_level_teacher_forced(cond, x, cond_taps=cond_taps))
        mtp_loss = m.compute_mtp_losses(hidden, cond, x)[0] if has_mtp else None
        return hidden, top, mtp_loss

    if not has_taps and not has_mtp:
        top = m._encode_blocks(x)[-1]
        start = m.start_latent.to(top.dtype).expand(x.shape[0], 1, -1)
        cond = torch.cat((start, top[:, :-1]), dim=1)
        hidden = m.final_norm(m._decode_token_level_teacher_forced(cond, x))
        return hidden, top, None

    out = m.forward(x, return_states=False, return_logits=False, return_boundary_state=True)
    top = out.encoder_top_state
    assert top is not None
    mtp_loss = getattr(out, "mtp_loss", None)
    if mtp_loss is None and has_mtp and getattr(m, "mtp_drafter", None) is not None and out.top_cond is not None:
        mtp_loss, _ = m.compute_mtp_losses(out.token_hiddens, out.top_cond, x)
    return out.token_hiddens, top, mtp_loss


def verify_shared_head(m: RecGenModel, teacher: nn.Module, requested: bool) -> bool:
    if not requested:
        return False
    if m.lm_head.weight.requires_grad:
        return False
    if m.lm_head.weight.shape != teacher.lm_head.weight.shape or m.lm_head.weight.dtype != teacher.lm_head.weight.dtype:
        return False
    return bool(torch.equal(m.lm_head.weight, teacher.lm_head.weight))


def _has_eval_mode_effect(model):
    for mod in model.modules():
        if isinstance(mod, (nn.modules.batchnorm._BatchNorm, nn.modules.instancenorm._InstanceNorm,
                            nn.RReLU)):
            return True
        if isinstance(mod, nn.modules.dropout._DropoutNd) and mod.p > 0:
            return True
        if getattr(getattr(mod, "cfg", None), "dropout", 0):
            return True
        if isinstance(mod, (nn.MultiheadAttention, nn.RNNBase)) and mod.dropout:
            return True
    return False


@torch.compiler.disable
@torch.no_grad()
def generate_onpolicy_rollouts(
    m: RecGenModel,
    prompts: torch.Tensor,
    gen_len: int,
    eos_id: int | None,
    temperature: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate student continuations of length `gen_len` with strict post-EOS masking."""
    switch = m.training and _has_eval_mode_effect(m)
    if switch:
        m.eval()
    try:
        seq, _ = m.generate(
            prompts,
            max_new_tokens=gen_len,
            mode="recgen",
            temperature=float(temperature),
            eos_token_id=eos_id,
        )
    finally:
        if switch:
            m.train(True)

    p_len = prompts.shape[1]
    target_len = p_len + gen_len
    pad_tok = eos_id if eos_id is not None else 0
    if seq.shape[1] < target_len:
        pad = torch.full((seq.shape[0], target_len - seq.shape[1]), pad_tok, dtype=seq.dtype, device=seq.device)
        seq = torch.cat([seq, pad], dim=1)
    full_seq = seq[:, :target_len]
    cont = full_seq[:, p_len:]

    if eos_id is not None:
        is_eos = cont == eos_id
        # First EOS stays valid; strictly post-EOS positions are masked out.
        prior_eos = torch.cumsum(is_eos.int(), dim=1) - is_eos.int()
        cont_mask = prior_eos == 0
    else:
        cont_mask = torch.ones_like(cont, dtype=torch.bool)

    return full_seq, cont_mask


@torch.no_grad()
def _online_teacher_topk_and_tail(
    teacher_hiddens: torch.Tensor,
    teacher_lm_head_weight: torch.Tensor,
    top_k: int,
    tile_size: int,
    temperature: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Tile-project teacher hiddens to exact top-K IDs, FP16 logprobs, and FP32 log_tail without (N, V) alloc."""
    n_rows = int(teacher_hiddens.shape[0])
    w_dtype = teacher_lm_head_weight.dtype
    step = max(1, int(tile_size))
    ids_parts: list[torch.Tensor] = []
    lp_parts: list[torch.Tensor] = []
    tail_parts: list[torch.Tensor] = []
    for start in range(0, n_rows, step):
        end = min(n_rows, start + step)
        th = teacher_hiddens[start:end]
        if th.dtype != w_dtype:
            th = th.to(w_dtype)
        z_t = F.linear(th, teacher_lm_head_weight)
        tk_i, tk_lp, lt, _ = compute_teacher_topk_and_tail(z_t, top_k=top_k, temperature=temperature)
        ids_parts.append(tk_i)
        lp_parts.append(tk_lp)
        tail_parts.append(lt)
    return torch.cat(ids_parts, dim=0), torch.cat(lp_parts, dim=0), torch.cat(tail_parts, dim=0)


def clip_optimizer_groups(opt: torch.optim.Optimizer, max_norm: float, device: torch.device) -> torch.Tensor:
    """Clip independently while reporting the global pre-clip norm for monitoring."""
    norms = [
        torch.nn.utils.clip_grad_norm_(group["params"], max_norm).float()
        for group in opt.param_groups if any(p.grad is not None for p in group["params"])
    ]
    return torch.stack(norms).norm() if norms else torch.zeros((), device=device)


class TapAlignment:
    """Match logical layer numbers and project both sides with one shared basis."""

    def __init__(self, m, weights, layer, dim, seed, cache=None):
        self.layers = tuple(m.config.encoder_tap_layers)
        if not self.layers or self.layers[-1] != layer or len(weights) != len(self.layers):
            raise ValueError("--tap-loss-weights must match encoder taps ending at the boundary layer")
        self.weights = tuple(v / sum(weights) for v in weights)
        if cache is not None:
            if cache.tap_layers != self.layers:
                raise ValueError("Cache tap indices differ from encoder taps")
            dim, seed = cache.meta["tap_jl_dim"], cache.meta["tap_jl_seed"]
        self.projection = tap_projection(m.config.encoders[-1].hidden_size, dim, seed).to(m.lm_head.weight.device)

    def loss(self, student, teacher, *, cached):
        if not teacher or not student or len(student) != len(self.layers):
            raise ValueError("Missing multi-layer boundary targets")
        with torch.autocast(self.projection.device.type, enabled=False):
            loss = 0.
            for i, s, w in zip(self.layers, student, self.weights):
                t = teacher[i]
                if i != self.layers[-1]:
                    s = s.float() @ self.projection
                    if not cached:
                        t = t.float() @ self.projection
                loss = loss + w * compute_boundary_matching_loss(s, t.to(s.dtype))
            return loss


def _split_dual_mode_kd_cached(
    hidden: torch.Tensor,
    lm_head_weight: torch.Tensor,
    x: torch.Tensor,
    cb: CachedTeacherBatch,
    *,
    use_cce: bool,
    tile_size: int,
    loss_opts: dict[str, Any],
    web_ce_weight: float,
    web_kl_weight: float,
    web_kd_temp: float,
    selfgen_ce_weight: float,
    selfgen_kl_weight: float,
    selfgen_kd_temp: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute cached bucket KD with optional web vs teacher self-gen dual-mode loss weights."""
    assert cb.topk_ids is not None and cb.topk_logprobs is not None and cb.log_tail is not None
    bsz = x.size(0)
    is_sg = cb.is_selfgen
    differs = (
        web_ce_weight != selfgen_ce_weight
        or web_kl_weight != selfgen_kl_weight
        or web_kd_temp != selfgen_kd_temp
    )
    if is_sg is None or not differs or bsz == 0:
        kd_temp = float(cb.temperature) if cb.temperature is not None else float(web_kd_temp)
        return tiled_linear_ce_bucket_kd(
            hidden[:, 1:].flatten(0, 1),
            lm_head_weight,
            x[:, 1:].reshape(-1),
            topk_ids=cb.topk_ids.flatten(0, 1),
            topk_logprobs=cb.topk_logprobs.flatten(0, 1),
            log_tail=cb.log_tail.flatten(0, 1),
            use_cce=use_cce,
            ce_weight=web_ce_weight,
            kl_weight=web_kl_weight,
            temperature=kd_temp,
            **loss_opts,
            tile_size=tile_size,
        )

    sg_mask = is_sg.to(device=x.device, dtype=torch.bool)
    n_sg = int(sg_mask.sum().item())
    n_web = bsz - n_sg
    if n_sg == 0 or n_web == 0:
        use_sg = n_sg == bsz
        ce_w = selfgen_ce_weight if use_sg else web_ce_weight
        kl_w = selfgen_kl_weight if use_sg else web_kl_weight
        kd_temp = float(cb.temperature) if cb.temperature is not None else float(selfgen_kd_temp if use_sg else web_kd_temp)
        return tiled_linear_ce_bucket_kd(
            hidden[:, 1:].flatten(0, 1),
            lm_head_weight,
            x[:, 1:].reshape(-1),
            topk_ids=cb.topk_ids.flatten(0, 1),
            topk_logprobs=cb.topk_logprobs.flatten(0, 1),
            log_tail=cb.log_tail.flatten(0, 1),
            use_cce=use_cce,
            ce_weight=ce_w,
            kl_weight=kl_w,
            temperature=kd_temp,
            **loss_opts,
            tile_size=tile_size,
        )

    comb_total = torch.zeros((), device=x.device, dtype=torch.float32)
    ce_total = torch.zeros((), device=x.device, dtype=torch.float32)
    kl_total = torch.zeros((), device=x.device, dtype=torch.float32)
    for mask, ce_w, kl_w, fallback_temp in (
        (~sg_mask, web_ce_weight, web_kl_weight, web_kd_temp),
        (sg_mask, selfgen_ce_weight, selfgen_kl_weight, selfgen_kd_temp),
    ):
        frac = float(mask.sum().item()) / float(bsz)
        kd_temp = float(cb.temperature) if cb.temperature is not None else float(fallback_temp)
        c_sub, ce_sub, kl_sub = tiled_linear_ce_bucket_kd(
            hidden[mask, 1:].flatten(0, 1),
            lm_head_weight,
            x[mask, 1:].reshape(-1),
            topk_ids=cb.topk_ids[mask].flatten(0, 1),
            topk_logprobs=cb.topk_logprobs[mask].flatten(0, 1),
            log_tail=cb.log_tail[mask].flatten(0, 1),
            use_cce=use_cce,
            ce_weight=ce_w,
            kl_weight=kl_w,
            temperature=kd_temp,
            **loss_opts,
            tile_size=tile_size,
        )
        comb_total = comb_total + c_sub * frac
        ce_total = ce_total + ce_sub.float() * frac
        kl_total = kl_total + kl_sub.float() * frac
    return comb_total, ce_total, kl_total


def _split_dual_mode_kd_online(
    hidden: torch.Tensor,
    target_h: torch.Tensor,
    m_lm_head: torch.Tensor,
    t_lm_head: torch.Tensor,
    x: torch.Tensor,
    is_selfgen: torch.Tensor | None,
    *,
    loss_mode: str,
    topk_kl: int,
    use_cce: bool,
    tile_size: int,
    shared_head: bool,
    compile_t1: bool,
    loss_opts: dict[str, Any],
    web_ce_weight: float,
    web_kl_weight: float,
    web_kd_temp: float,
    selfgen_ce_weight: float,
    selfgen_kl_weight: float,
    selfgen_kd_temp: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute online KD with optional web (e.g. T=1.5) vs teacher self-gen (e.g. T=1.0) split."""
    def _eval_subset(h_sub: torch.Tensor, th_sub: torch.Tensor, x_sub: torch.Tensor, ce_w: float, kl_w: float, temp: float):
        s_flat = h_sub[:, 1:].flatten(0, 1)
        th_flat = th_sub[:, :-1].flatten(0, 1)
        tgt_flat = x_sub[:, 1:].reshape(-1)
        if loss_mode == "topk_bucket_kl":
            tk_ids, tk_lp, l_tail = _online_teacher_topk_and_tail(
                th_flat, t_lm_head, top_k=topk_kl, tile_size=tile_size, temperature=temp
            )
            return tiled_linear_ce_bucket_kd(
                s_flat,
                m_lm_head,
                tgt_flat,
                topk_ids=tk_ids,
                topk_logprobs=tk_lp,
                log_tail=l_tail,
                **loss_opts,
                use_cce=use_cce,
                ce_weight=ce_w,
                kl_weight=kl_w,
                temperature=temp,
                tile_size=tile_size,
            )
        return tiled_linear_dense_ce_kd(
            s_flat,
            m_lm_head,
            tgt_flat,
            teacher_hiddens=th_flat,
            **loss_opts,
            teacher_lm_head_weight=t_lm_head,
            ce_weight=ce_w,
            kl_weight=kl_w,
            temperature=temp,
            tile_size=tile_size,
            shared_head=shared_head,
            compile_t1=compile_t1,
        )

    bsz = x.size(0)
    differs = (
        web_ce_weight != selfgen_ce_weight
        or web_kl_weight != selfgen_kl_weight
        or web_kd_temp != selfgen_kd_temp
    )
    if is_selfgen is None or not differs or bsz == 0:
        return _eval_subset(hidden, target_h, x, web_ce_weight, web_kl_weight, web_kd_temp)

    sg_mask = is_selfgen.to(device=x.device, dtype=torch.bool)
    n_sg = int(sg_mask.sum().item())
    n_web = bsz - n_sg
    if n_sg == 0:
        return _eval_subset(hidden, target_h, x, web_ce_weight, web_kl_weight, web_kd_temp)
    if n_web == 0:
        return _eval_subset(hidden, target_h, x, selfgen_ce_weight, selfgen_kl_weight, selfgen_kd_temp)

    comb_total = torch.zeros((), device=x.device, dtype=torch.float32)
    ce_total = torch.zeros((), device=x.device, dtype=torch.float32)
    kl_total = torch.zeros((), device=x.device, dtype=torch.float32)
    for mask, ce_w, kl_w, temp in (
        (~sg_mask, web_ce_weight, web_kl_weight, web_kd_temp),
        (sg_mask, selfgen_ce_weight, selfgen_kl_weight, selfgen_kd_temp),
    ):
        frac = float(mask.sum().item()) / float(bsz)
        c_sub, ce_sub, kl_sub = _eval_subset(hidden[mask], target_h[mask], x[mask], ce_w, kl_w, temp)
        comb_total = comb_total + c_sub * frac
        ce_total = ce_total + ce_sub.float() * frac
        kl_total = kl_total + kl_sub.float() * frac
    return comb_total, ce_total, kl_total


def train_step(
    m: RecGenModel,
    teacher: nn.Module | None,
    opt: torch.optim.Optimizer,
    gold_batches: list[torch.Tensor],
    layer: int,
    tile_size: int,
    shared_head: bool,
    compile_t1: bool,
    max_grad_norm: float,
    mtp_loss_weight: float = 0.25,
    onpolicy_batch: tuple[torch.Tensor, torch.Tensor, int] | None = None,
    onpolicy_weight: float = 0.0,
    onpolicy_micro_bsz: int = 8,
    amp_dtype: torch.dtype = torch.bfloat16,
    scaler: torch.amp.GradScaler | None = None,
    loss_mode: str = "dense_kl",
    topk_kl: int = 64,
    cached_batches: list[CachedTeacherBatch] | None = None,
    phase: str = "cosine_standard",
    per_group_grad_clip: bool = False,
    use_cce: bool = False,
    alignment: TapAlignment | None = None,
    chunk_offset_weights=None,
    kd_divergence="forward_kl",
    jsd_beta=0.25,
    kl_difficulty_weight=False,
    web_kd_temp: float = 1.0,
    web_ce_weight: float = 1.0,
    web_kl_weight: float = 1.0,
    selfgen_kd_temp: float = 1.0,
    selfgen_ce_weight: float = 1.0,
    selfgen_kl_weight: float = 1.0,
    gold_is_selfgen: list[torch.Tensor | None] | None = None,
) -> dict[str, Any]:
    """Run one optimizer step with gradient accumulation, optional offline teacher cache, and on-policy KL."""
    opt.zero_grad(set_to_none=True)
    use_cache = cached_batches is not None and len(cached_batches) > 0
    n_accum = len(cached_batches) if use_cache else len(gold_batches)  # type: ignore[arg-type]
    has_onpolicy = phase in ("cosine_standard", "p2b") and onpolicy_batch is not None and onpolicy_weight > 0.0
    gold_scale = (1.0 - onpolicy_weight) if has_onpolicy else 1.0
    micro_scale = gold_scale / float(n_accum)

    device = cached_batches[0].input_ids.device if use_cache else gold_batches[0].device  # type: ignore[index]
    ce_acc = torch.zeros((), device=device, dtype=torch.float32)
    kl_acc = torch.zeros((), device=device, dtype=torch.float32)
    hid_acc = torch.zeros((), device=device, dtype=torch.float32)
    bnd_acc = torch.zeros((), device=device, dtype=torch.float32)
    mtp_acc = torch.zeros((), device=device, dtype=torch.float32)
    gold_loss_acc = torch.zeros((), device=device, dtype=torch.float32)

    tap_layers = alignment.layers if alignment is not None and phase != "p1b" else ()

    def loss_options(x):
        return dict(chunk_offset_weights=chunk_offset_weights, sequence_length=x.size(1),
                    kd_divergence=kd_divergence, jsd_beta=jsd_beta,
                    kl_difficulty_weight=kl_difficulty_weight)

    if phase == "p1a":
        for idx in range(n_accum):
            cb = cached_batches[idx] if use_cache and cached_batches is not None else None
            x = cb.input_ids if cb is not None else gold_batches[idx]
            with autocast_ctx(x, amp_dtype), _fp8_context(m):
                if cb is not None:
                    boundary = cb.tap_hiddens if alignment else cb.boundary_hiddens
                    if boundary is None:
                        raise ValueError("Phase 1a requires cached boundary_hiddens")
                else:
                    assert teacher is not None
                    _, boundary = teacher_targets(teacher, x, layer, tap_layers)
                if alignment:
                    _, taps = m._encode_blocks(x, return_top_taps=True)
                    loss = alignment.loss(taps, boundary, cached=use_cache) / n_accum
                else:
                    top = m._encode_blocks(x)[-1]
                    loss = compute_boundary_matching_loss(top, boundary.to(top.dtype)) / n_accum
            (scaler.scale(loss) if scaler is not None and scaler.is_enabled() else loss).backward()
            bnd_acc += loss.detach().float()
        gold_loss_acc = bnd_acc
    elif use_cache:
        assert cached_batches is not None
        for cb in cached_batches:
            x = cb.input_ids
            with autocast_ctx(x, amp_dtype), _fp8_context(m):
                taps = [] if tap_layers else None
                hidden, top, mtp_loss = student_forward_packed(m, x, frozen_encoder=phase == "p1b",
                                                               tap_outputs=taps)
                if cb.topk_ids is None or cb.topk_logprobs is None or cb.log_tail is None:
                    raise ValueError("Cached KD needs top-K arrays")
                comb, ce, kl = _split_dual_mode_kd_cached(
                    hidden,
                    m.lm_head.weight,
                    x,
                    cb,
                    use_cce=use_cce,
                    tile_size=tile_size,
                    loss_opts=loss_options(x),
                    web_ce_weight=web_ce_weight,
                    web_kl_weight=web_kl_weight,
                    web_kd_temp=web_kd_temp,
                    selfgen_ce_weight=selfgen_ce_weight,
                    selfgen_kl_weight=selfgen_kl_weight,
                    selfgen_kd_temp=selfgen_kd_temp,
                )
                hid = torch.zeros((), device=device, dtype=torch.float32)
                if tap_layers:
                    bnd = alignment.loss(taps, cb.tap_hiddens, cached=True)
                elif phase != "p1b" and cb.boundary_hiddens is not None:
                    assert cb.boundary_hiddens.shape == top.shape, (
                        f"cached boundary {cb.boundary_hiddens.shape} != top {top.shape}"
                    )
                    bnd = compute_boundary_matching_loss(top, cb.boundary_hiddens.to(top.dtype))
                else:
                    bnd = torch.zeros((), device=device, dtype=torch.float32)
                gold_loss = comb + 0.25 * bnd
                if mtp_loss is not None and mtp_loss_weight > 0.0:
                    gold_loss = gold_loss + mtp_loss_weight * mtp_loss
                    mtp_acc = mtp_acc + mtp_loss.detach().float() / float(n_accum)

            scaled_gold = gold_loss * micro_scale
            if scaler is not None and scaler.is_enabled():
                scaler.scale(scaled_gold).backward()
            else:
                scaled_gold.backward()
            gold_loss_acc = gold_loss_acc + gold_loss.detach().float() / float(n_accum)
            ce_acc = ce_acc + ce.float() / float(n_accum)
            kl_acc = kl_acc + kl.float() / float(n_accum)
            hid_acc = hid_acc + hid.detach().float() / float(n_accum)
            bnd_acc = bnd_acc + bnd.detach().float() / float(n_accum)
    else:
        assert teacher is not None, "Online training requires a teacher module when cached_batches is None."
        for b_idx, x in enumerate(gold_batches):
            with autocast_ctx(x, amp_dtype), _fp8_context(m):
                target, boundary = teacher_targets(teacher, x, layer, tap_layers)
                taps = [] if tap_layers else None
                hidden, top, mtp_loss = student_forward_packed(m, x, frozen_encoder=phase == "p1b",
                                                               tap_outputs=taps)

                s = hidden[:, 1:].flatten(0, 1)
                th = target[:, :-1].flatten(0, 1)
                sg_flags = gold_is_selfgen[b_idx] if (gold_is_selfgen is not None and b_idx < len(gold_is_selfgen)) else None
                dense, ce, kl = _split_dual_mode_kd_online(
                    hidden,
                    target,
                    m.lm_head.weight,
                    teacher.lm_head.weight,
                    x,
                    sg_flags,
                    loss_mode=loss_mode,
                    topk_kl=topk_kl,
                    use_cce=use_cce,
                    tile_size=tile_size,
                    shared_head=shared_head,
                    compile_t1=compile_t1,
                    loss_opts=loss_options(x),
                    web_ce_weight=web_ce_weight,
                    web_kl_weight=web_kl_weight,
                    web_kd_temp=web_kd_temp,
                    selfgen_ce_weight=selfgen_ce_weight,
                    selfgen_kl_weight=selfgen_kl_weight,
                    selfgen_kd_temp=selfgen_kd_temp,
                )
                hid = cosine_distance_loss(s, th)
                if phase == "p1b":
                    bnd = bnd_acc.new_zeros(())
                elif tap_layers:
                    bnd = alignment.loss(taps, boundary, cached=False)
                else:
                    bnd = compute_boundary_matching_loss(top, boundary)
                gold_loss = dense + 0.1 * hid + 0.25 * bnd
                if mtp_loss is not None and mtp_loss_weight > 0.0:
                    gold_loss = gold_loss + mtp_loss_weight * mtp_loss
                    mtp_acc = mtp_acc + mtp_loss.detach().float() / float(n_accum)

            scaled_gold = gold_loss * micro_scale
            if scaler is not None and scaler.is_enabled():
                scaler.scale(scaled_gold).backward()
            else:
                scaled_gold.backward()
            gold_loss_acc = gold_loss_acc + gold_loss.detach().float() / float(n_accum)
            ce_acc = ce_acc + ce.float() / float(n_accum)
            kl_acc = kl_acc + kl.float() / float(n_accum)
            hid_acc = hid_acc + hid.detach().float() / float(n_accum)
            bnd_acc = bnd_acc + bnd.detach().float() / float(n_accum)

    onpolicy_kl = torch.zeros((), device=device, dtype=torch.float32)
    onpolicy_tokens = 0
    if has_onpolicy:
        assert onpolicy_batch is not None
        assert teacher is not None, "On-policy rollout KL requires an online teacher module."
        roll_seq, cont_mask, p_len = onpolicy_batch
        onpolicy_tokens = int(cont_mask.sum().item())
        if onpolicy_tokens > 0:
            step_chunk = max(1, int(onpolicy_micro_bsz))
            total_on_kl_weighted = torch.zeros((), device=device, dtype=torch.float32)
            for start in range(0, roll_seq.shape[0], step_chunk):
                end = min(roll_seq.shape[0], start + step_chunk)
                r_sub = roll_seq[start:end]
                m_sub = cont_mask[start:end]
                n_sub = int(m_sub.sum().item())
                if n_sub == 0:
                    continue
                frac = float(n_sub) / float(onpolicy_tokens)
                with autocast_ctx(r_sub, amp_dtype), _fp8_context(m):
                    with torch.no_grad():
                        t_roll = teacher.model(input_ids=r_sub, use_cache=False).last_hidden_state
                    h_roll, _, _ = student_forward_packed(m, r_sub)
                    # Alignment: student hidden[:, k] predicts roll_seq[:, k]; teacher t_roll[:, k-1] predicts roll_seq[:, k].
                    s_on = h_roll[:, p_len:][m_sub]
                    th_on = t_roll[:, p_len - 1 : -1][m_sub]
                    tgt_on = r_sub[:, p_len:][m_sub]
                    on_comb, _, on_kl_det = tiled_linear_dense_ce_kd(
                        s_on,
                        m.lm_head.weight,
                        tgt_on,
                        teacher_hiddens=th_on,
                        teacher_lm_head_weight=teacher.lm_head.weight,
                        ce_weight=0.0,
                        kl_weight=1.0,
                        temperature=1.0,
                        tile_size=tile_size,
                        shared_head=shared_head,
                        compile_t1=compile_t1,
                    )
                scaled_on = on_comb * (onpolicy_weight * frac)
                if scaler is not None and scaler.is_enabled():
                    scaler.scale(scaled_on).backward()
                else:
                    scaled_on.backward()
                total_on_kl_weighted = total_on_kl_weighted + on_kl_det.float() * frac
                del t_roll, h_roll, s_on, th_on, on_comb
            onpolicy_kl = total_on_kl_weighted

    total_reported = gold_loss_acc * gold_scale + onpolicy_kl * (onpolicy_weight if onpolicy_tokens > 0 else 0.0)
    if scaler is not None and scaler.is_enabled():
        scaler.unscale_(opt)
    if per_group_grad_clip:
        norm = clip_optimizer_groups(opt, max_grad_norm, device)
    else:
        trainable = [p for p in m.parameters() if p.requires_grad]
        norm = torch.nn.utils.clip_grad_norm_(trainable, max_grad_norm) if trainable else torch.zeros((), device=device)

    values = torch.stack((total_reported, ce_acc, kl_acc, hid_acc, bnd_acc, mtp_acc, onpolicy_kl, norm.float())).tolist()
    valid = all(math.isfinite(v) for v in values)
    if scaler is not None and scaler.is_enabled():
        if valid:
            scaler.step(opt)
        scaler.update()
    elif valid:
        opt.step()
    return dict(
        zip(("loss", "ce", "kl", "hid", "boundary", "mtp", "onpolicy_kl", "grad_norm"), values),
        onpolicy_tokens=onpolicy_tokens,
        skipped=not valid,
    )


# ---------------------------------------------------------------------------
# Validation Evaluation
# ---------------------------------------------------------------------------


def load_eval_datasets(
    a: argparse.Namespace,
    tok: Any,
    corpus_path: Path,
    corpus_row_len: int,
) -> dict[str, np.ndarray]:
    datasets: dict[str, np.ndarray] = {}
    win_len = 512
    max_win = a.eval_windows

    def _load_split(path: Path) -> np.ndarray:
        if path.samefile(corpus_path):
            raise ValueError(f"Validation file aliases training corpus: {path}")
        if path.suffix == ".int32":
            arr = np.fromfile(path, dtype="<i4")
        else:
            ids = tok.encode(path.read_text(encoding="utf-8"), add_special_tokens=False)
            arr = np.asarray(ids, dtype="<i4")
        n_full = min(max_win, len(arr) // win_len)
        if n_full < 1:
            raise ValueError(f"Validation file {path} has fewer than {win_len} tokens")
        return arr[: n_full * win_len].reshape(n_full, win_len)

    if a.wiki_valid is not None and a.wiki_valid.exists():
        datasets["wt2"] = _load_split(a.wiki_valid)
    elif a.auto_download_wiki_val and a.local_corpus_file is None:
        try:
            ds = _try_load_hf_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation")
            if ds is not None:
                raw_txt = "".join(str(r.get("text", "")) for r in ds)
                ids = tok.encode(raw_txt, add_special_tokens=False)
                arr = np.asarray(ids, dtype="<i4")
                n_full = min(max_win, len(arr) // win_len)
                if n_full > 0:
                    datasets["wt2"] = arr[: n_full * win_len].reshape(n_full, win_len)
                    print(f"[eval] loaded WikiText-2 validation from HF ({n_full} x {win_len})", flush=True)
        except Exception as exc:
            print(f"[eval] warning: could not auto-load WikiText-2 val ({exc})", flush=True)

    if a.c4_val is not None and a.c4_val.exists():
        datasets["c4"] = _load_split(a.c4_val)

    # Verify held-out disjointness against training corpus
    if datasets:
        heldout = {
            hashlib.sha256(row.tobytes()).digest()
            for split in datasets.values()
            for row in split
        }
        overlaps = check_corpus_disjointness(corpus_path, corpus_row_len, heldout, sub_len=win_len)
        if overlaps > 0:
            raise ValueError(f"Validation leakage detected: {overlaps} training rows overlap held-out windows")

    return datasets


@torch.compiler.disable
@torch.no_grad()
def evaluate_windows(
    m: RecGenModel,
    tok: Any,
    datasets: dict[str, np.ndarray],
    output_dir: Path,
    tile_size: int,
    step: int,
    device: torch.device,
    log_samples: bool = True,
    amp_dtype: torch.dtype = torch.bfloat16,
    prepend_bos: bool = False,
    eval_batch_size: int | None = None,
) -> tuple[dict[str, float | None], float]:
    switch = m.training and _has_eval_mode_effect(m)
    if switch:
        m.eval()
    stats: dict[str, float | None] = {"val_wt2_ppl": None, "val_c4_ppl": None}
    means: list[float] = []
    eff_bsz = (8 if device.type == "cuda" else 1) if eval_batch_size is None else max(1, int(eval_batch_size))
    try:
        ctx = torch.autocast("cuda", dtype=amp_dtype) if device.type == "cuda" else nullcontext()
        with ctx:
            for name, data in datasets.items():
                seq_len = int(data.shape[1])
                warmup = 32 if seq_len >= 64 else 4
                scored_per_offset = (seq_len - warmup) // 4
                sums = torch.zeros(4, device=device, dtype=torch.float64)
                n_rows = len(data)
                cur_bsz = eff_bsz
                start = 0
                while start < n_rows:
                    end_row = min(start + cur_bsz, n_rows)
                    try:
                        x = torch.tensor(
                            np.array(data[start:end_row], copy=True),
                            device=device,
                            dtype=torch.long,
                        )
                        if prepend_bos:
                            x = prepend_bos_tokens(x, getattr(tok, "bos_token_id", None))
                        h, _, _ = student_forward_packed(m, x)
                        h_scored = h[:, warmup:seq_len]
                        t_scored = x[:, warmup:seq_len]
                        bsz_cur, s_len = t_scored.shape
                        flat_h = h_scored.reshape(bsz_cur * s_len, -1)
                        flat_t = t_scored.reshape(bsz_cur * s_len)
                        losses = []
                        step_tok = max(1, int(tile_size))
                        for i in range(0, bsz_cur * s_len, step_tok):
                            end = min(i + step_tok, bsz_cur * s_len)
                            z = m.lm_head(flat_h[i:end]).float()
                            losses.append(F.cross_entropy(z, flat_t[i:end], reduction="none"))
                        batch_losses = torch.cat(losses).view(bsz_cur, s_len)
                        sums += batch_losses.double().view(bsz_cur, -1, 4).sum(dim=(0, 1))
                        start = end_row
                    except torch.OutOfMemoryError:
                        if cur_bsz <= 1:
                            raise
                        if device.type == "cuda":
                            torch.cuda.empty_cache()
                        cur_bsz = 1
                nll = sums / float(len(data) * scored_per_offset)
                mean_nll = float(nll.mean().item())
                means.append(mean_nll)
                stats[f"val_{name}_ppl"] = math.exp(min(mean_nll, 50.0))
                for idx_off, val_off in enumerate(nll.tolist()):
                    stats[f"val_{name}_off{idx_off}_ppl"] = math.exp(min(val_off, 50.0))

            if log_samples and tok is not None:
                loop_reports: list[dict[str, Any]] = []
                for prompt in PROMPTS:
                    try:
                        enc = tok(prompt, return_tensors="pt", add_special_tokens=False)
                    except TypeError:
                        enc = tok(prompt, return_tensors="pt")
                    x = enc.input_ids.to(device) if hasattr(enc, "input_ids") else enc["input_ids"].to(device)
                    if prepend_bos:
                        x = torch.cat((x.new_full((len(x), 1), tok.bos_token_id), x), 1)
                    ids, _ = m.generate(
                        x,
                        max_new_tokens=32,
                        mode="recgen",
                        temperature=0.0,
                        eos_token_id=tok.eos_token_id,
                    )
                    gen_ids = ids[0, x.shape[1] :].tolist()
                    sample = tok.decode(gen_ids, skip_special_tokens=True)
                    loop_info = detect_repetition_loop(sample, token_ids=gen_ids)
                    loop_reports.append(loop_info)
                    append_jsonl(
                        output_dir / "samples.jsonl",
                        dict(step=step, prompt=prompt, continuation=sample, **loop_info),
                    )
                if loop_reports:
                    n_samples = float(len(loop_reports))
                    loop_count = sum(1 for r in loop_reports if r["looped"])
                    ngram6_count = sum(1 for r in loop_reports if r["looped_6gram_3x"])
                    stats["sample_loop_count"] = float(loop_count)
                    stats["sample_loop_rate"] = round(loop_count / n_samples, 4)
                    stats["sample_6gram_3x_count"] = float(ngram6_count)
                    stats["sample_mean_rep4_ratio"] = round(
                        sum(float(r["rep4_ratio"]) for r in loop_reports) / n_samples, 4
                    )
                    stats["sample_mean_zlib_ratio"] = round(
                        sum(float(r["zlib_compression_ratio"]) for r in loop_reports) / n_samples, 4
                    )
    finally:
        if switch:
            m.train(True)

    score = (sum(means) / len(means)) if means else math.inf
    return stats, score


# ---------------------------------------------------------------------------
# Stage 2 Micro-Batch & Accumulation Resolution
# ---------------------------------------------------------------------------


def resolve_stage_schedule(
    base_batch_size: int,
    base_grad_accum: int,
    stage1_seq_len: int,
    stage2_seq_len: int,
) -> tuple[int, int]:
    """Adjust Stage 2 micro-batch size and grad_accum to keep tokens/step constant."""
    target_tokens = base_batch_size * base_grad_accum * stage1_seq_len
    ratio = float(stage2_seq_len) / float(stage1_seq_len)
    s2_micro = max(1, int(round(base_batch_size / ratio)))
    s2_accum = max(1, int(round(target_tokens / float(s2_micro * stage2_seq_len))))
    return s2_micro, s2_accum


# ---------------------------------------------------------------------------
# Main Training Loop
# ---------------------------------------------------------------------------


class CooldownAverage:
    """Keep trainable weights in a running mean on CPU (FP32) or on-device (fast _foreach_lerp_)."""

    def __init__(self, device: str = "cpu"):
        if device not in ("cpu", "gpu"):
            raise ValueError(f"Expected swa_device in ('cpu', 'gpu'), got {device!r}")
        self.device = device
        self.count = 0
        self.mean: dict[str, torch.Tensor] = {}

    @torch.no_grad()
    def update(self, model):
        self.count += 1
        alpha = 1.0 / self.count
        if self.device == "gpu":
            buckets: dict[tuple[torch.device, torch.dtype], tuple[list[torch.Tensor], list[torch.Tensor]]] = defaultdict(
                lambda: ([], [])
            )
            for name, p in model.named_parameters():
                if not p.requires_grad:
                    continue
                cur = p.detach()
                if name in self.mean:
                    m_t = self.mean[name]
                    if m_t.device == cur.device and m_t.dtype == cur.dtype:
                        buckets[(m_t.device, m_t.dtype)][0].append(m_t)
                        buckets[(m_t.device, m_t.dtype)][1].append(cur)
                    else:
                        m_t.lerp_(cur.to(device=m_t.device, dtype=m_t.dtype), alpha)
                else:
                    self.mean[name] = cur.clone()
            for means, curs in buckets.values():
                torch._foreach_lerp_(means, curs, alpha)
            return

        for name, p in model.named_parameters():
            if p.requires_grad:
                current = p.detach().to(device="cpu", dtype=torch.float32, copy=True)
                if name in self.mean:
                    self.mean[name].lerp_(current, alpha)
                else:
                    self.mean[name] = current

    @torch.no_grad()
    def swap(self, model):
        for name, p in model.named_parameters():
            if name in self.mean:
                if self.device == "gpu":
                    current = p.detach().clone()
                    p.copy_(self.mean[name])
                    self.mean[name] = current
                else:
                    current = p.detach().to(device="cpu", copy=True)
                    p.copy_(self.mean[name])
                    self.mean[name] = current


def _loss_schedule(a, wsd, step):
    offsets, beta = a.chunk_offset_weights, a.jsd_beta
    if wsd is not None:
        if wsd.phase == "p2b" and a.chunk_offset_weights_final:
            fraction = (step - wsd.decay + 1) / (a.total_steps - wsd.decay)
            offsets = tuple(x + fraction * (y - x) for x, y in
                            zip(offsets or (1.,) * 4, a.chunk_offset_weights_final))
        if wsd.phase in ("p2a", "p2b"):
            progress = (step - wsd.p2) / max(1, a.total_steps - 1 - wsd.p2)
            beta = a.jsd_beta_start + progress * (beta - a.jsd_beta_start)
        else:
            return offsets, "forward_kl", beta
    return offsets, a.kd_divergence, beta


class _TrainingResources:
    def __init__(self, cache, device, eval_only_gc):
        self.cache, self.device = cache, device
        self.prefetch = None
        self.eval_only_gc = device.type == "cuda" if eval_only_gc is None else eval_only_gc

    def batches(self, count, need_topk):
        if self.prefetch is None or self.prefetch.need_topk != need_topk:
            if self.prefetch is not None:
                self.prefetch.close()
            self.prefetch = AsyncTeacherCachePrefetcher(self.cache, self.device, need_topk)
        return [next(self.prefetch) for _ in range(count)]

    def collect(self):
        if self.eval_only_gc:
            gc.collect()

    def __enter__(self):
        self.restore_gc = self.eval_only_gc and gc.isenabled()
        if self.restore_gc:
            gc.disable()
        return self

    def __exit__(self, *_):
        try:
            if self.prefetch is not None:
                self.prefetch.close()
        finally:
            if self.restore_gc:
                gc.enable()


def run_training(
    m,
    teacher,
    boundary_layer,
    stream,
    prompt_stream,
    tok,
    datasets,
    a,
    device,
    cache_iter=None,
    selfgen_stream=None,
):
    if cache_iter is not None:
        meta = cache_iter.meta
        if bool(meta.get("prepend_bos", False)) != a.prepend_bos or (
            a.prepend_bos and meta.get("bos_token_id") != getattr(tok, "bos_token_id", None)
        ):
            raise ValueError("Cache BOS settings must match --prepend-bos and tokenizer")
    with _TrainingResources(cache_iter, device, a.eval_only_gc) as resources:
        return _run_training(
            m,
            teacher,
            boundary_layer,
            stream,
            prompt_stream,
            tok,
            datasets,
            a,
            device,
            cache_iter,
            resources,
            selfgen_stream=selfgen_stream,
        )


def _run_training(
    m: RecGenModel,
    teacher: nn.Module | None,
    boundary_layer: int,
    stream: FlexStream | None,
    prompt_stream: FlexStream | None,
    tok: Any,
    datasets: dict[str, np.ndarray],
    a: argparse.Namespace,
    device: torch.device,
    cache_iter: CachedTeacherBatchIterator | None,
    resources: _TrainingResources,
    selfgen_stream: FlexStream | None = None,
) -> dict[str, Any]:
    start = time.monotonic()
    a.output_dir.mkdir(parents=True, exist_ok=True)
    opt, backbone_params = build_optimizer(m, a)
    wsd = WSDCurriculum(a) if getattr(a, "curriculum_mode", None) == "wsd_12_48_40" else None
    alignment = (TapAlignment(m, a.tap_loss_weights, boundary_layer, a.tap_jl_dim, a.tap_jl_seed, cache_iter)
                 if a.tap_loss_weights else None)
    swa = CooldownAverage(device=getattr(a, "swa_device", "cpu"))
    swa_selected = False
    snapshots = min(a.p2b_swa_snapshots, a.total_steps - wsd.decay) if wsd else 0
    shared_head = verify_shared_head(m, teacher, a.shared_head) if teacher is not None else False
    amp_dtype = resolve_amp_dtype(device, getattr(a, "amp_dtype", "auto"))
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and amp_dtype == torch.float16))

    # Save exported config (always lora.enabled=False because exported weights are merged)
    export_cfg = replace(m.config, lora=LoRAConfig(enabled=False))
    export_cfg.save_json(a.output_dir / "recgen_config.json")

    stage2_enabled = a.stage2_seq_len > a.seq_len
    stage2_start_step = int(round(a.stage2_start_frac * a.total_steps)) if stage2_enabled else a.total_steps + 1
    s2_micro, s2_accum = (
        resolve_stage_schedule(a.batch_size, a.grad_accum, a.seq_len, a.stage2_seq_len)
        if stage2_enabled
        else (a.batch_size, a.grad_accum)
    )

    onpolicy_start_step = int(round(a.onpolicy_start_frac * a.total_steps))
    if wsd:
        onpolicy_start_step = max(wsd.decay, onpolicy_start_step)
    onpolicy_call_idx = 0

    best_score = math.inf
    last_eval_step = -1
    tokens_seen = 0
    val_stats: dict[str, float | None] = {"val_wt2_ppl": None, "val_c4_ppl": None}
    deadline = (start + 60.0 * a.max_minutes) if a.max_minutes > 0.0 else float("inf")

    def save_best_and_summary(step_idx: int, score: float, force_save: bool = False) -> None:
        nonlocal best_score
        if score < best_score or (swa_selected and score == best_score) or (force_save and not (a.output_dir / "best_nonembed_bf16.pt").exists()):
            best_score = min(best_score, score)
            export_cfg.save_json(a.output_dir / "recgen_config.json")
            atomic_save(export_merged_bf16_state_dict(m, strip_embeddings=True), a.output_dir / "best_nonembed_bf16.pt")
            if a.save_full_weights:
                atomic_save(export_merged_bf16_state_dict(m, strip_embeddings=False), a.output_dir / "best_full_bf16.pt")

    print(
        f"[train] total_steps={a.total_steps}, stage1=(bsz={a.batch_size}, accum={a.grad_accum}, seq={a.seq_len}), "
        f"stage2={'off' if not stage2_enabled else f'(step>={stage2_start_step}, bsz={s2_micro}, accum={s2_accum}, seq={a.stage2_seq_len})'}, "
        f"freeze_frac={a.freeze_backbone_frac}, ramp_frac={a.unfreeze_ramp_frac}, "
        f"onpolicy=(frac={a.onpolicy_frac}, start_step={onpolicy_start_step}, every={a.onpolicy_every}), "
        f"shared_head={shared_head}",
        flush=True,
    )

    step = 0
    while step < a.total_steps and time.monotonic() < deadline:
        tick = time.monotonic()

        # Stage 1 -> Stage 2 transition (online FlexStream mode only; offline cache uses fixed shard seq_len)
        in_stage2 = (cache_iter is None) and stage2_enabled and step >= stage2_start_step
        active_seq = (
            cache_iter.seq_len
            if cache_iter is not None
            else (a.stage2_seq_len if in_stage2 else a.seq_len)
        )
        active_bsz = s2_micro if in_stage2 else a.batch_size
        active_accum = s2_accum if in_stage2 else a.grad_accum
        if cache_iter is None:
            assert stream is not None
            if stream.seq_len != active_seq:
                stream.set_seq_len(active_seq)
                print(
                    f"[train] entering Stage 2 at step={step}: seq_len={active_seq}, "
                    f"micro_bsz={active_bsz}, grad_accum={active_accum}, "
                    f"tokens/step={active_bsz * active_accum * active_seq}",
                    flush=True,
                )

        if wsd:
            prev_phase = wsd.phase
            lrs = wsd.apply(m, opt, step)
            if prev_phase and prev_phase != wsd.phase:
                resources.collect()
            backbone_frozen = step < wsd.p2
            lrs.update(bridges=max(lrs["bridges_enc"], lrs["bridges_dec"]),
                       decoder=lrs["decoder_iface"], lora=lrs.get("lora_enc", 0.0))
        else:
            lrs, backbone_frozen = apply_lr_and_unfreeze_schedule(opt, step, a.total_steps, a, backbone_params)

        if cache_iter is not None:
            cached_batches = resources.batches(active_accum, need_topk=not wsd or wsd.phase != "p1a")
            gold_batches: list[torch.Tensor] = []
            gold_is_selfgen: list[torch.Tensor | None] | None = None
            step_tokens = sum(int(cb.input_ids.numel()) for cb in cached_batches)
        else:
            assert stream is not None
            cached_batches = None
            sg_frac = float(getattr(a, "selfgen_mix_frac", 0.0))
            if selfgen_stream is not None and sg_frac > 0.0:
                if selfgen_stream.seq_len != active_seq:
                    selfgen_stream.set_seq_len(active_seq)
                n_sg_rows = max(0, min(active_bsz, int(round(active_bsz * sg_frac))))
                n_web_rows = active_bsz - n_sg_rows
                gold_batches = []
                gold_is_selfgen = []
                for _ in range(active_accum):
                    parts = []
                    flags = []
                    if n_web_rows > 0:
                        parts.append(stream.batch(n_web_rows, device))
                        flags.append(torch.zeros(n_web_rows, device=device, dtype=torch.bool))
                    if n_sg_rows > 0:
                        parts.append(selfgen_stream.batch(n_sg_rows, device))
                        flags.append(torch.ones(n_sg_rows, device=device, dtype=torch.bool))
                    gold_batches.append(torch.cat(parts, dim=0))
                    gold_is_selfgen.append(torch.cat(flags, dim=0))
            else:
                gold_batches = [stream.batch(active_bsz, device) for _ in range(active_accum)]
                gold_is_selfgen = None
            if a.prepend_bos:
                gold_batches = [prepend_bos_tokens(x, getattr(tok, "bos_token_id", None)) for x in gold_batches]
            step_tokens = sum(int(b.numel()) for b in gold_batches)

        # On-policy loop-killer rollout
        onpolicy_batch = None
        onpolicy_w = 0.0
        if (
            a.onpolicy_frac > 0.0
            and prompt_stream is not None
            and step >= onpolicy_start_step
            and ((step - onpolicy_start_step) % a.onpolicy_every == 0)
        ):
            gold_sup_per_cycle = active_bsz * active_accum * (active_seq - 1) * a.onpolicy_every
            target_on_toks = gold_sup_per_cycle * (a.onpolicy_frac / (1.0 - a.onpolicy_frac))
            roll_bsz = max(2, int(round(target_on_toks / float(a.onpolicy_gen_len))))
            if roll_bsz % 2 != 0:
                roll_bsz += 1
            # Keep rollout batch size reasonable relative to training batch in tiny/toy runs
            roll_bsz = min(roll_bsz, max(2, active_bsz * active_accum * 4))

            roll_rows = prompt_stream.batch(roll_bsz, device)
            p_len = min(a.onpolicy_prompt_len, roll_rows.shape[1])
            p_len = max(4, (p_len // 4) * 4)
            prompts = roll_rows[:, :p_len]
            if a.prepend_bos and cache_iter is None:
                prompts = prepend_bos_tokens(prompts, tok.bos_token_id)
            roll_temp = 0.0 if (onpolicy_call_idx % 2 == 0) else 1.0
            onpolicy_call_idx += 1
            with autocast_ctx(prompts, amp_dtype):
                roll_seq, cont_mask = generate_onpolicy_rollouts(
                    m,
                    prompts,
                    gen_len=a.onpolicy_gen_len,
                    eos_id=tok.eos_token_id,
                    temperature=roll_temp,
                )
            onpolicy_batch = (roll_seq, cont_mask, p_len)
            onpolicy_w = min(0.5, a.onpolicy_frac * a.onpolicy_every)

        offsets, divergence, beta = _loss_schedule(a, wsd, step)
        metrics = train_step(
            m,
            teacher,
            opt,
            gold_batches,
            layer=boundary_layer,
            tile_size=a.loss_tile_size,
            shared_head=shared_head,
            compile_t1=a.compile_t1,
            max_grad_norm=a.max_grad_norm,
            mtp_loss_weight=a.mtp_loss_weight,
            onpolicy_batch=onpolicy_batch,
            onpolicy_weight=onpolicy_w,
            onpolicy_micro_bsz=max(1, active_bsz),
            amp_dtype=amp_dtype,
            scaler=scaler,
            loss_mode=getattr(a, "loss_mode", "dense_kl"),
            topk_kl=int(getattr(a, "topk_kl", 64)),
            cached_batches=cached_batches,
            use_cce=getattr(a, "use_cce", False),
            alignment=alignment, chunk_offset_weights=offsets,
            kd_divergence=divergence, jsd_beta=beta, kl_difficulty_weight=a.kl_difficulty_weight,
            phase=wsd.phase if wsd else "cosine_standard",
            per_group_grad_clip=getattr(a, "per_group_grad_clip", False),
            web_kd_temp=float(getattr(a, "web_kd_temp", 1.0)),
            web_ce_weight=float(getattr(a, "web_ce_weight", 1.0)),
            web_kl_weight=float(getattr(a, "web_kl_weight", 1.0)),
            selfgen_kd_temp=float(getattr(a, "selfgen_kd_temp", 1.0)),
            selfgen_ce_weight=float(getattr(a, "selfgen_ce_weight", 1.0)),
            selfgen_kl_weight=float(getattr(a, "selfgen_kl_weight", 1.0)),
            gold_is_selfgen=gold_is_selfgen,
        )
        if wsd:
            wsd.observe(step + 1, metrics)
            if wsd.phase == "p2b" and snapshots and not metrics["skipped"]:
                idx, length = step - wsd.decay, a.total_steps - wsd.decay
                if (idx + 1) * snapshots // length > idx * snapshots // length:
                    swa.update(m)
            metrics.update(phase=wsd.phase, group_lrs=_group_lr_telemetry(opt))
        elif isinstance(opt, HybridMuon):
            metrics.update(group_lrs=_group_lr_telemetry(opt))
        if device.type == "cuda":
            torch.cuda.current_stream(device).synchronize()
        duration = max(1e-6, time.monotonic() - tick)

        step += 1
        tokens_seen += step_tokens

        should_eval = (
            (a.eval_every_steps > 0 and step % a.eval_every_steps == 0)
            or step == a.total_steps
            or time.monotonic() >= deadline
        )
        if should_eval:
            resources.collect()
            opt.zero_grad(set_to_none=True)
            measured, score = evaluate_windows(
                m,
                tok,
                datasets,
                output_dir=a.output_dir,
                tile_size=a.loss_tile_size,
                step=step,
                device=device,
                log_samples=a.log_samples,
                amp_dtype=amp_dtype,
                prepend_bos=a.prepend_bos,
                eval_batch_size=getattr(a, "eval_batch_size", None),
            )
            val_stats.update(measured)
            last_eval_step = step
            save_best_and_summary(step, score, force_save=(not datasets))

        record: dict[str, Any] = dict(
            step=step,
            total_steps=a.total_steps,
            stage=2 if in_stage2 else 1,
            seq_len=active_seq,
            tokens_seen=tokens_seen,
            tok_per_sec=step_tokens / duration,
            elapsed_s=time.monotonic() - start,
            lr=lrs.get("bridges", 0.0),
            lr_bridges=lrs.get("bridges", 0.0),
            lr_decoder=lrs.get("decoder", 0.0),
            lr_encoder=lrs.get("encoder", 0.0),
            lr_lora=lrs.get("lora", 0.0),
            backbone_frozen=backbone_frozen,
            peak_vram_gib=round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 3) if device.type == "cuda" else 0.0,
            **metrics,
            **val_stats,
        )
        for k, v in list(record.items()):
            if isinstance(v, float) and not math.isfinite(v):
                record[k] = None
        append_jsonl(a.output_dir / "metrics.jsonl", record)
        print(json.dumps(record), flush=True)

    # Final eval if needed
    if last_eval_step != step:
        resources.collect()
        opt.zero_grad(set_to_none=True)
        measured, score = evaluate_windows(
            m,
            tok,
            datasets,
            output_dir=a.output_dir,
            tile_size=a.loss_tile_size,
            step=step,
            device=device,
            log_samples=a.log_samples,
            amp_dtype=amp_dtype,
            prepend_bos=a.prepend_bos,
            eval_batch_size=getattr(a, "eval_batch_size", None),
        )
        val_stats.update(measured)
        save_best_and_summary(step, score, force_save=True)
    elif not (a.output_dir / "best_nonembed_bf16.pt").exists():
        save_best_and_summary(step, best_score, force_save=True)

    del opt
    if swa.count and datasets:
        resources.collect()
        swa.swap(m)
        try:
            averaged, score = evaluate_windows(
                m,
                tok,
                datasets,
                a.output_dir,
                a.loss_tile_size,
                step,
                device,
                False,
                amp_dtype,
                a.prepend_bos,
                eval_batch_size=getattr(a, "eval_batch_size", None),
            )
            if math.isfinite(score) and score <= best_score:
                swa_selected = True
                val_stats.update(averaged)
                save_best_and_summary(step, score)
        finally:
            if not swa_selected:
                swa.swap(m)
    swa.mean.clear()

    # Final exports
    m.zero_grad(set_to_none=True)
    export_cfg.save_json(a.output_dir / "recgen_config.json")
    atomic_save(export_merged_bf16_state_dict(m, strip_embeddings=True), a.output_dir / "final_nonembed_bf16.pt")
    if a.save_full_weights:
        atomic_save(export_merged_bf16_state_dict(m, strip_embeddings=False), a.output_dir / "final_full_bf16.pt")

    summary = dict(
        model_id=a.model_id,
        step=step,
        total_steps=a.total_steps,
        tokens_seen=tokens_seen,
        prepend_bos=a.prepend_bos,
        bos_token_id=getattr(tok, "bos_token_id", None) if a.prepend_bos else None,
        enable_thinking=resolve_enable_thinking(getattr(a, "enable_thinking", "auto"), a.model_id),
        dual_mode_kd=dict(
            web_kd_temp=float(getattr(a, "web_kd_temp", 1.0)),
            web_ce_weight=float(getattr(a, "web_ce_weight", 1.0)),
            web_kl_weight=float(getattr(a, "web_kl_weight", 1.0)),
            selfgen_kd_temp=float(getattr(a, "selfgen_kd_temp", 1.0)),
            selfgen_ce_weight=float(getattr(a, "selfgen_ce_weight", 1.0)),
            selfgen_kl_weight=float(getattr(a, "selfgen_kl_weight", 1.0)),
        ),
        swa_device=getattr(a, "swa_device", "cpu"),
        p2b_swa_snapshots=swa.count,
        p2b_swa_selected=swa_selected,
        best_mean_nll=best_score if math.isfinite(best_score) else None,
        val_wt2_ppl=val_stats.get("val_wt2_ppl"),
        val_c4_ppl=val_stats.get("val_c4_ppl"),
        validation=val_stats,
        onpolicy_rollout_calls=onpolicy_call_idx,
        elapsed_s=round(time.monotonic() - start, 3),
        artifacts=dict(
            config=str(a.output_dir / "recgen_config.json"),
            best_nonembed_bf16=str(a.output_dir / "best_nonembed_bf16.pt"),
            final_nonembed_bf16=str(a.output_dir / "final_nonembed_bf16.pt"),
            metrics=str(a.output_dir / "metrics.jsonl"),
        ),
    )
    (a.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


# ---------------------------------------------------------------------------
# Fast CPU Toy Smoke Mode (`--dry-run-toy`)
# ---------------------------------------------------------------------------


class _ToyTokenizer:
    def __init__(self, vocab_size: int = 97, eos_token_id: int = 2) -> None:
        self.bos_token_id = 1
        self.vocab_size = vocab_size
        self.eos_token_id = eos_token_id

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [((b % (self.vocab_size - 4)) + 3) for b in text.encode("utf-8")]

    def decode(self, ids: Any, skip_special_tokens: bool = True) -> str:
        arr = ids.tolist() if hasattr(ids, "tolist") else list(ids)
        return " ".join(str(int(i)) for i in arr)

    def __call__(self, text: str, return_tensors: str = "pt") -> dict[str, torch.Tensor]:
        ids = self.encode(text)[:16] or [3, 4, 5, 6]
        return {"input_ids": torch.tensor([ids], dtype=torch.long)}


def run_dry_run_toy(a: argparse.Namespace) -> dict[str, Any]:
    """Self-contained CPU smoke test exercising staged unfreezing, on-policy rollout, eval, and stripped export."""
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.set_num_threads(min(2, os.cpu_count() or 1))
    torch.manual_seed(a.seed)
    device = torch.device("cpu")

    vocab_size = 97
    tok = _ToyTokenizer(vocab_size=vocab_size, eos_token_id=2)
    teacher = Qwen3ForCausalLM(
        Qwen3Config(
            vocab_size=vocab_size,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            tie_word_embeddings=True,
        )
    ).eval().requires_grad_(False)

    # Configure compact toy defaults while honoring explicit user overrides where sensible
    toy_a = argparse.Namespace(**vars(a))
    toy_a.model_id = "toy-qwen3"
    toy_a.num_local_dec_layers = min(a.num_local_dec_layers, 2)
    if toy_a.early_token_layers >= toy_a.num_local_dec_layers:
        toy_a.early_token_layers = 0
    toy_a.total_steps = 4
    toy_a.batch_size = 2
    toy_a.seq_len = 32
    toy_a.corpus_row_len = 64
    toy_a.loss_tile_size = 16
    toy_a.freeze_backbone_frac = 0.25  # step 0 frozen -> step 1..2 ramp -> step 3 cosine decay
    toy_a.unfreeze_ramp_frac = 0.50
    toy_a.warmup_frac = 0.25
    toy_a.onpolicy_frac = 0.20 if a.onpolicy_frac == 0.0 else a.onpolicy_frac
    toy_a.onpolicy_start_frac = 0.50
    toy_a.onpolicy_prompt_len = 16
    toy_a.onpolicy_gen_len = 8
    toy_a.onpolicy_every = 1
    toy_a.eval_every_steps = 2
    toy_a.compile_t1 = False
    toy_a.log_samples = True

    if toy_a.stage2_seq_len > 0:
        toy_a.stage2_seq_len = 64

    toy_a.output_dir.mkdir(parents=True, exist_ok=True)
    corpus_path = toy_a.output_dir / "toy_train_64.int32"
    rng = np.random.default_rng(a.seed)
    # Disjoint synthetic ranges: train uses [10..59], wt2 val uses [60..75], c4 val uses [76..95]
    train_mat = rng.integers(10, 60, size=(32, 64), dtype=np.int32)
    train_mat.astype("<i4").tofile(corpus_path)

    datasets = {
        "wt2": rng.integers(60, 76, size=(4, 64), dtype=np.int32),
        "c4": rng.integers(76, 96, size=(4, 64), dtype=np.int32),
    }

    stream = FlexStream(corpus_path, row_len=64, seq_len=toy_a.seq_len, seed=toy_a.seed)
    prompt_stream = FlexStream(corpus_path, row_len=64, seq_len=toy_a.seq_len, seed=toy_a.seed + 777)

    model, boundary_layer = convert_student(teacher, toy_a)
    if toy_a.init_from_ckpt is None or toy_a.recalibrate:
        cal_x = stream.batch(4, device)
        if toy_a.prepend_bos:
            cal_x = prepend_bos_tokens(cal_x, tok.bos_token_id)
        calibrate_student(model, teacher, cal_x, boundary_layer)

    summary = run_training(model, teacher, boundary_layer, stream, prompt_stream, tok, datasets, toy_a, device)
    print(f"[dry-run-toy] PASS: {json.dumps(summary)}", flush=True)
    return summary


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> None:
    a = parse_args(argv)
    if a.dry_run_toy:
        run_dry_run_toy(a)
        return

    if a.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(a.device)

    torch.manual_seed(a.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(a.seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    tok = load_hf_tokenizer(a.model_id, trust_remote_code=a.trust_remote_code)

    # Resolve corpus path
    cache_iter: CachedTeacherBatchIterator | None = None
    if getattr(a, "teacher_cache_dir", None) is not None:
        cache_iter = CachedTeacherBatchIterator(
            a.teacher_cache_dir,
            batch_size=a.batch_size,
            shuffle=True,
            seed=a.seed,
            verify_digests=False,
            need_topk=a.curriculum_mode != "wsd_12_48_40",
        )
        corpus_path = Path(a.teacher_cache_dir) / "input_ids.int32"
        row_len = cache_iter.seq_len
        print(
            f"[cache] using offline Teacher Cache v{cache_iter.schema_version} at {a.teacher_cache_dir} "
            f"({cache_iter.num_sequences:,} x {cache_iter.seq_len}, K={cache_iter.top_k}, "
            f"ids={cache_iter._topk_ids_encoding}, lp={cache_iter._topk_lp_dtype}, bnd={cache_iter._boundary_dtype})",
            flush=True,
        )
    elif a.local_corpus_file is not None:
        corpus_path = a.local_corpus_file
        if not corpus_path.exists():
            raise FileNotFoundError(f"--local-corpus-file not found: {corpus_path}")
        row_len = a.corpus_row_len
        if corpus_path.stat().st_size % (4 * row_len) != 0:
            if corpus_path.stat().st_size % (4 * 512) == 0:
                row_len = 512
            elif corpus_path.stat().st_size % (4 * 2048) == 0:
                row_len = 2048
            else:
                raise ValueError(f"Cannot infer row length for {corpus_path}")
        heldout_hashes = collect_heldout_512_hashes(
            [a.wiki_valid, a.wiki_test, a.c4_val, a.c4_test], tok, sub_len=512
        )
        overlaps = check_corpus_disjointness(corpus_path, row_len, heldout_hashes, sub_len=512)
        if overlaps > 0:
            raise ValueError(f"Local corpus {corpus_path} has {overlaps} rows overlapping held-out windows")
    else:
        corpus_dir = a.build_corpus_dir or (a.output_dir / "corpus")
        row_len = a.corpus_row_len
        corpus_path = build_or_reuse_colab_corpus(
            corpus_dir=corpus_dir,
            tok=tok,
            model_id=a.model_id,
            target_tokens=a.target_tokens,
            row_len=row_len,
            seed=a.seed,
            mix_weights=dict(web=a.mix_web, chat=a.mix_chat, code=a.mix_code, math=a.mix_math),
            include_wikitext2=a.include_wikitext2_train,
            wiki_train_path=a.wiki_train,
            heldout_paths=[a.wiki_valid, a.wiki_test, a.c4_val, a.c4_test],
            enable_thinking=resolve_enable_thinking(a.enable_thinking, a.model_id),
        )

    if a.stage2_seq_len > row_len:
        raise ValueError(f"--stage2-seq-len ({a.stage2_seq_len}) exceeds corpus row length ({row_len})")

    datasets = load_eval_datasets(a, tok, corpus_path, row_len)
    stream = None if cache_iter is not None else FlexStream(corpus_path, row_len=row_len, seq_len=a.seq_len, seed=a.seed)
    selfgen_stream = None
    if cache_iter is None and getattr(a, "selfgen_corpus_file", None) is not None and a.selfgen_mix_frac > 0.0:
        sg_path = a.selfgen_corpus_file
        if not sg_path.exists():
            raise FileNotFoundError(f"--selfgen-corpus-file not found: {sg_path}")
        sg_row_len = row_len if sg_path.stat().st_size % (4 * row_len) == 0 else a.seq_len
        selfgen_stream = FlexStream(sg_path, row_len=sg_row_len, seq_len=a.seq_len, seed=a.seed + 313)
    prompt_stream = (
        FlexStream(corpus_path, row_len=row_len, seq_len=(cache_iter.seq_len if cache_iter is not None else a.seq_len), seed=a.seed + 777)
        if a.onpolicy_frac > 0.0
        else None
    )

    teacher_dtype = resolve_amp_dtype(device, a.amp_dtype)
    print(f"[env] device={device}, amp_dtype={teacher_dtype}", flush=True)
    teacher = (
        load_hf_causal_lm(a.model_id, dtype=teacher_dtype, trust_remote_code=a.trust_remote_code)
        .to(device)
        .eval()
        .requires_grad_(False)
    )

    model, boundary_layer = convert_student(teacher, a)
    if a.init_from_ckpt is None or a.recalibrate:
        if cache_iter is not None:
            cal_x = cache_iter.next_batch(need_topk=False).input_ids[: min(8, cache_iter.batch_size)].to(device)
            cache_iter.cursor = 0
        else:
            assert stream is not None
            cal_bsz = min(8, len(stream.data))
            cal_x = stream.batch(cal_bsz, device)
            if a.prepend_bos:
                cal_x = prepend_bos_tokens(cal_x, getattr(tok, "bos_token_id", None))
        calibrate_student(model, teacher, cal_x, boundary_layer, amp_dtype=teacher_dtype)
    if cache_iter is not None and a.onpolicy_frac == 0.0 and not getattr(a, "alias_frozen_weights", False):
        # Offline cache with no online rollouts: free the full teacher model from VRAM!
        del teacher
        teacher = None
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    if a.fp8_teacher and teacher is not None:
        count = freeze_fp8_linears(teacher)
        print(f"[fp8] enabled static FP8 on {count} teacher linears", flush=True)
    if getattr(a, "fp8_training", False):
        n_fp8 = apply_fp8_training_to_backbones(model, device, a.fp8_recipe)
        print(f"[fp8] enabled {a.fp8_recipe} Float8 linear training on {n_fp8} backbone linears", flush=True)
    if getattr(a, "compile_backbones", False) and device.type == "cuda":
        n_comp = compile_transformer_backbones(model, teacher) if teacher is not None else compile_transformer_backbones(model, nn.Module())
        print(f"[compile] enabled block-level torch.compile(dynamic=True) on {n_comp} blocks", flush=True)

    run_training(
        model,
        teacher,
        boundary_layer,
        stream,
        prompt_stream,
        tok,
        datasets,
        a,
        device,
        cache_iter=cache_iter,
        selfgen_stream=selfgen_stream,
    )
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
