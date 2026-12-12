"""Pre-tokenized int32 memmap corpora & offline top-K + causal-boundary teacher cache."""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import os
import shutil
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CACHE_SCHEMA_VERSION = 2
CACHE_SCHEMA_VERSION_V3 = 3
SUPPORTED_SCHEMA_VERSIONS = (1, 2, 3)


def pack_18bit_ids(ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pack non-negative token IDs in [0, 262143] losslessly into uint16 low + 2-bit packed high bytes.

    Prevents uint16 overflow for large vocabularies such as Nanbeige4.3-3B (V=166,144) and
    Qwen3.5/Qwen4 (V=248,320) while reducing disk footprint by 43.75% vs int32 (2.25 vs 4 B/id).
    """
    arr = np.asarray(ids, dtype=np.int64)
    if arr.ndim < 1:
        raise ValueError(f"pack_18bit_ids expects at least 1D array, got shape {arr.shape}")
    if arr.size > 0 and (int(arr.min()) < 0 or int(arr.max()) >= (1 << 18)):
        raise ValueError(
            f"Token IDs out of 18-bit range [0, 262143]: min={int(arr.min())}, max={int(arr.max())}"
        )
    low = (arr & 0xFFFF).astype("<u2", copy=False)
    hi = ((arr >> 16) & 0x3).astype(np.uint8, copy=False)
    k = arr.shape[-1]
    pad = (-k) % 4
    if pad:
        pad_width = [(0, 0)] * (hi.ndim - 1) + [(0, pad)]
        hi = np.pad(hi, pad_width, mode="constant", constant_values=0)
    packed_hi = (
        hi[..., 0::4]
        | (hi[..., 1::4] << 2)
        | (hi[..., 2::4] << 4)
        | (hi[..., 3::4] << 6)
    ).astype(np.uint8, copy=False)
    return low, packed_hi


def unpack_18bit_ids(low: np.ndarray, packed_hi: np.ndarray) -> np.ndarray:
    """Losslessly unpack (uint16 low, 2-bit packed high bytes) back to int32 token IDs."""
    low_arr = np.asarray(low, dtype=np.uint16)
    hi_arr = np.asarray(packed_hi, dtype=np.uint8)
    k = low_arr.shape[-1]
    expected_hi_k = (k + 3) // 4
    if hi_arr.shape[:-1] != low_arr.shape[:-1] or hi_arr.shape[-1] != expected_hi_k:
        raise ValueError(
            f"18-bit unpack shape mismatch: low={low_arr.shape}, packed_hi={hi_arr.shape} "
            f"(expected trailing dim {expected_hi_k})"
        )
    hi_unpacked = np.stack(
        (
            hi_arr & 0x3,
            (hi_arr >> 2) & 0x3,
            (hi_arr >> 4) & 0x3,
            (hi_arr >> 6) & 0x3,
        ),
        axis=-1,
    ).reshape(*hi_arr.shape[:-1], expected_hi_k * 4)[..., :k]
    return low_arr.astype(np.int32) | (hi_unpacked.astype(np.int32) << 16)


def resolve_int8_group_size(hidden_size: int, preferred: int = 64) -> int:
    """Pick the largest group size <= preferred that evenly divides hidden_size."""
    g = min(max(1, int(preferred)), int(hidden_size))
    while g > 1 and (hidden_size % g) != 0:
        g -= 1
    return g


def pack_int8_groupwise(x: torch.Tensor, group_size: int = 64) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric per-group int8 quantization with fp16 scales (cos > 0.9999, ~1.94x smaller than bf16)."""
    d = int(x.shape[-1])
    if group_size <= 0 or d % group_size != 0:
        raise ValueError(f"hidden_size={d} must be divisible by group_size={group_size}")
    n_groups = d // group_size
    xf = x.detach().float().reshape(*x.shape[:-1], n_groups, group_size)
    max_abs = xf.abs().amax(dim=-1, keepdim=True)
    scales = (max_abs / 127.0).clamp(min=1e-8)
    scales_fp16 = scales.to(torch.float16)
    # Quantize against the stored FP16 scale so dequantization has zero scale-rounding drift.
    q = torch.round(xf / scales_fp16.float().clamp(min=1e-8)).clamp(-127.0, 127.0).to(torch.int8)
    q_np = q.reshape(*x.shape).contiguous().cpu().numpy().astype("<i1", copy=False)
    s_np = scales_fp16.squeeze(-1).contiguous().cpu().numpy().astype("<f2", copy=False)
    return q_np, s_np


def unpack_int8_groupwise(
    q: np.ndarray,
    scales: np.ndarray,
    group_size: int = 64,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Dequantize per-group int8 + fp16 scales back to `dtype` (default bfloat16)."""
    q_t = torch.from_numpy(np.asarray(q, dtype=np.int8).copy())
    s_t = torch.from_numpy(np.asarray(scales, dtype=np.float16).copy()).float()
    d = int(q_t.shape[-1])
    n_groups = d // group_size
    out = (q_t.float().reshape(*q_t.shape[:-1], n_groups, group_size) * s_t.unsqueeze(-1)).reshape(*q_t.shape)
    return out.to(dtype=dtype)


@dataclass
class CachedTeacherBatch:
    """One microbatch from an offline teacher cache shard."""

    input_ids: torch.Tensor  # (B, T) int64
    topk_ids: torch.Tensor  # (B, T-1, K) int32
    topk_logprobs: torch.Tensor  # (B, T-1, K) float16
    log_tail: torch.Tensor  # (B, T-1) float32
    boundary_hiddens: torch.Tensor | None = None  # (B, T // meta_B, D) bfloat16/float32
    labels: torch.Tensor | None = None  # optional (B, T) int64 with -100 masks
    # Provenance fields populated by CachedTeacherBatchIterator for strict training-time validation.
    temperature: float | None = None
    boundary_layer_idx: int | None = None
    meta_block_size: int | None = None
    vocab_size: int | None = None
    hidden_size: int | None = None
    teacher_id: str | None = None

    def to(self, device: torch.device, non_blocking: bool = True) -> "CachedTeacherBatch":
        return CachedTeacherBatch(
            input_ids=self.input_ids.to(device, non_blocking=non_blocking),
            topk_ids=self.topk_ids.to(device, non_blocking=non_blocking),
            topk_logprobs=self.topk_logprobs.to(device, non_blocking=non_blocking),
            log_tail=self.log_tail.to(device, non_blocking=non_blocking),
            boundary_hiddens=(
                self.boundary_hiddens.to(device, non_blocking=non_blocking)
                if self.boundary_hiddens is not None
                else None
            ),
            labels=(
                self.labels.to(device, non_blocking=non_blocking)
                if self.labels is not None
                else None
            ),
            temperature=self.temperature,
            boundary_layer_idx=self.boundary_layer_idx,
            meta_block_size=self.meta_block_size,
            vocab_size=self.vocab_size,
            hidden_size=self.hidden_size,
            teacher_id=self.teacher_id,
        )


def _file_sha256_and_size(path: Path) -> tuple[str, int]:
    h = hashlib.sha256()
    total = 0
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
            total += len(chunk)
    return h.hexdigest(), total


def _fsync_file(path: Path) -> None:
    fd = os.open(str(path), os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _fsync_dir(path: Path) -> None:
    try:
        fd = os.open(str(path), os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        pass


def compute_teacher_topk_and_tail(
    logits: torch.Tensor,
    top_k: int = 64,
    temperature: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute exact FP32 top-K IDs, FP16 log-probs, FP32 log tail mass, and head mass.

    Centers teacher logits out-of-place before logsumexp so arbitrary common logit offsets
    (e.g. +1e8) never suffer FP32 cancellation.

    Args:
        logits: (..., V) teacher logits.
        top_k: number of retained classes (clamped to V).
        temperature: finite positive distillation temperature.
    Returns:
        topk_ids: (..., K) int32
        topk_logprobs_fp16: (..., K) float16
        log_tail_fp32: (...,) float32  (-inf when K == V)
        head_mass_fp32: (...,) float32
    """
    if not math.isfinite(temperature) or temperature <= 0.0:
        raise ValueError(f"temperature must be finite and > 0, got {temperature}")
    vocab = logits.shape[-1]
    if top_k <= 0:
        raise ValueError(f"top_k must be >= 1, got {top_k}")
    k = min(int(top_k), vocab)

    z = logits.float()
    if temperature != 1.0:
        z = z / float(temperature)
    z_max = z.amax(dim=-1, keepdim=True)
    if not bool(torch.isfinite(z_max).all().item()):
        raise ValueError(
            "Teacher logits contain a row with no finite values (zero total probability mass)."
        )
    # Out-of-place subtraction preserves caller's tensor and prevents FP32 offset cancellation.
    z = z - z_max
    lse = torch.logsumexp(z, dim=-1, keepdim=True)
    log_p = z - lse

    topk_lp, topk_idx = torch.topk(log_p, k=k, dim=-1)
    head_mass = topk_lp.exp().sum(dim=-1).clamp(0.0, 1.0)

    if k < vocab:
        # O(K) exact tail log-mass via log1mexp on normal rows; masked logsumexp fallback ONLY on
        # ultra-confident rows (lse_top > -1e-3) so zero-cancellation holds across arbitrary logits.
        lse_top = torch.logsumexp(topk_lp, dim=-1)
        x_c = lse_top.clamp(max=0.0)
        ln2 = 0.6931471805599453
        use_expm1 = x_c > -ln2
        b_small = torch.log1p(-torch.where(use_expm1, torch.zeros_like(x_c), x_c).exp())
        neg_expm1 = -torch.expm1(torch.where(use_expm1, x_c, torch.full_like(x_c, -ln2)))
        b_large = torch.where(
            neg_expm1 > 0.0,
            neg_expm1.clamp(min=1e-45).log(),
            torch.full_like(neg_expm1, float("-inf")),
        )
        log_tail = torch.where(use_expm1, b_large, b_small)
        rare_mask = lse_top > -1e-3
        if bool(rare_mask.any().item()):
            flat_z = z.reshape(-1, vocab)
            flat_idx = topk_idx.reshape(-1, k)
            flat_lse = lse.reshape(-1)
            flat_rare = rare_mask.reshape(-1)
            rare_i = torch.nonzero(flat_rare, as_tuple=False).squeeze(-1)
            z_sub = flat_z.index_select(0, rare_i).clone()
            z_sub.scatter_(-1, flat_idx.index_select(0, rare_i), float("-inf"))
            lt_sub = torch.logsumexp(z_sub, dim=-1) - flat_lse.index_select(0, rare_i)
            log_tail = log_tail.reshape(-1).clone()
            log_tail.index_copy_(0, rare_i, lt_sub)
            log_tail = log_tail.reshape(logits.shape[:-1])
    else:
        log_tail = torch.full(logits.shape[:-1], float("-inf"), device=logits.device, dtype=torch.float32)

    return (
        topk_idx.to(torch.int32),
        topk_lp.to(torch.float16),
        log_tail.to(torch.float32),
        head_mass.to(torch.float32),
    )


def _iter_source_documents(
    c4_gz_path: Path | None = None,
    wikitext_path: Path | None = None,
    min_chars: int = 200,
    wikitext_repeat: int = 1,
    deduplicate: bool = True,
):
    """Yield unique document strings from WikiText and/or C4 .json.gz shards."""
    seen_hashes: set[bytes] = set()

    if wikitext_path is not None:
        if not wikitext_path.exists():
            raise FileNotFoundError(f"WikiText path does not exist: {wikitext_path}")
        raw = wikitext_path.read_text(encoding="utf-8")
        # Split WikiText-2 into article-level documents on " = Title = " headings.
        docs: list[str] = []
        cur: list[str] = []
        for line in raw.splitlines():
            if line.startswith(" = ") and line.endswith(" = ") and not line.startswith(" = = "):
                if cur:
                    docs.append("\n".join(cur))
                    cur = []
            cur.append(line)
        if cur:
            docs.append("\n".join(cur))
        for rep in range(max(1, wikitext_repeat)):
            for doc in docs:
                text = doc.strip()
                if len(text) < min_chars:
                    continue
                if deduplicate and rep == 0:
                    h = hashlib.blake2b(text.encode("utf-8"), digest_size=16).digest()
                    if h in seen_hashes:
                        continue
                    seen_hashes.add(h)
                yield text

    if c4_gz_path is not None:
        if not c4_gz_path.exists():
            raise FileNotFoundError(f"C4 shard path does not exist: {c4_gz_path}")
        with gzip.open(c4_gz_path, "rt", encoding="utf-8") as fh:
            for line in fh:
                try:
                    text = json.loads(line).get("text", "")
                except json.JSONDecodeError:
                    continue
                if len(text) < min_chars:
                    continue
                if deduplicate:
                    h = hashlib.blake2b(text.strip().encode("utf-8"), digest_size=16).digest()
                    if h in seen_hashes:
                        continue
                    seen_hashes.add(h)
                yield text


def build_memmap_corpus(
    output_dir: str | Path,
    tokenizer: Any,
    seq_len: int,
    max_tokens: int,
    c4_gz_path: str | Path | None = None,
    wikitext_path: str | Path | None = None,
    min_chars: int = 200,
    deduplicate: bool = True,
) -> dict[str, Any]:
    """Pre-tokenize deduplicated EOS-packed documents into an int32 memmap `(num_seqs, seq_len)`."""
    if seq_len < 2:
        raise ValueError(f"seq_len must be >= 2, got {seq_len}")
    if max_tokens < seq_len:
        raise ValueError(f"max_tokens ({max_tokens}) must be >= seq_len ({seq_len})")
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if eos_id is None:
        raise ValueError("Tokenizer must define eos_token_id for explicit EOS document packing.")

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    target_seqs = max_tokens // seq_len
    ids_path = out_dir / "input_ids.int32"
    tmp_path = out_dir / "input_ids.int32.tmp"

    mm = np.memmap(tmp_path, dtype="<i4", mode="w+", shape=(target_seqs, seq_len))
    buf: list[int] = []
    seq_idx = 0
    docs_used = 0
    hasher = hashlib.sha256()

    c4_p = Path(c4_gz_path) if c4_gz_path is not None else None
    wt_p = Path(wikitext_path) if wikitext_path is not None else None

    for text in _iter_source_documents(
        c4_gz_path=c4_p,
        wikitext_path=wt_p,
        min_chars=min_chars,
        deduplicate=deduplicate,
    ):
        toks = tokenizer.encode(text, add_special_tokens=False)
        if not toks:
            continue
        docs_used += 1
        buf.extend(toks)
        buf.append(int(eos_id))
        while len(buf) >= seq_len and seq_idx < target_seqs:
            arr = np.asarray(buf[:seq_len], dtype="<i4")
            del buf[:seq_len]
            mm[seq_idx] = arr
            hasher.update(arr.tobytes())
            seq_idx += 1
        if seq_idx >= target_seqs:
            break

    mm.flush()
    del mm

    if seq_idx == 0:
        tmp_path.unlink(missing_ok=True)
        raise ValueError("Zero sequences were produced from the provided corpus sources.")

    if seq_idx < target_seqs:
        # Shrink file cleanly to exact produced sequences.
        full = np.memmap(tmp_path, dtype="<i4", mode="r", shape=(target_seqs, seq_len))
        trimmed = np.memmap(ids_path, dtype="<i4", mode="w+", shape=(seq_idx, seq_len))
        trimmed[:] = full[:seq_idx]
        trimmed.flush()
        del full, trimmed
        tmp_path.unlink(missing_ok=True)
    else:
        tmp_path.replace(ids_path)

    meta = {
        "schema_version": 1,
        "seq_len": int(seq_len),
        "num_sequences": int(seq_idx),
        "total_tokens": int(seq_idx * seq_len),
        "docs_used": int(docs_used),
        "eos_token_id": int(eos_id),
        "deduplicate": bool(deduplicate),
        "tokenizer_name": str(getattr(tokenizer, "name_or_path", "unknown")),
        "c4_gz_path": str(c4_p) if c4_p is not None else None,
        "wikitext_path": str(wt_p) if wt_p is not None else None,
        "input_ids_sha256": hasher.hexdigest(),
    }
    (out_dir / "corpus_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


@torch.no_grad()
def build_teacher_cache(
    corpus_dir: str | Path,
    cache_dir: str | Path,
    teacher: nn.Module,
    top_k: int = 64,
    temperature: float = 1.0,
    batch_size: int = 8,
    logit_tile_size: int = 256,
    boundary_layer_idx: int | None = None,
    meta_block_size: int = 4,
    device: torch.device | str = "cuda:0",
    teacher_id: str | None = None,
    log_every: int = 50,
    schema_version: int = CACHE_SCHEMA_VERSION,
    topk_logprobs_dtype: str = "fp16",
    boundary_dtype: str = "bf16",
    boundary_group_size: int = 64,
) -> dict[str, Any]:
    """Run one batched teacher prepass over a pre-tokenized int32 corpus to create offline KD + boundary targets.

    Schema versions:
      - schema_version=2 (default): int32 topk_ids, fp16 topk_logprobs, fp32 log_tail, bf16 boundary_hiddens.
      - schema_version=3 (compact): lossless 18-bit split topk_ids (uint16 low + 2-bit packed high for V<=262,144;
        auto int32 fallback for larger V), fp16 or fp8_e4m3fn topk_logprobs, fp32 log_tail, and bf16 or
        per-group int8 (int8_g64) boundary_hiddens (~1.9-2.5x smaller on disk with near-zero loss).

    Atomic & immutable publication guarantees:
      - Rejects aliasing `cache_dir == corpus_dir` or any non-empty existing `cache_dir`.
      - Validates all parameters and layer indices BEFORE opening any output file.
      - Builds all little-endian wire arrays inside a unique sibling staging directory,
        validates row completion, computes per-array SHA-256 & byte lengths, fsyncs, and
        atomically publishes to `cache_dir`. On failure, cleans up staging with zero partial artifacts.
      - For `VanillaCausalLM` teachers, calls the inner backbone directly without projecting full (B, T, V) logits.
    """
    # 1. Validate scalar parameters BEFORE touching the filesystem.
    if int(schema_version) not in (CACHE_SCHEMA_VERSION, CACHE_SCHEMA_VERSION_V3):
        raise ValueError(
            f"schema_version must be {CACHE_SCHEMA_VERSION} or {CACHE_SCHEMA_VERSION_V3}, got {schema_version}"
        )
    if topk_logprobs_dtype not in ("fp16", "fp8_e4m3fn"):
        raise ValueError(f"topk_logprobs_dtype must be 'fp16' or 'fp8_e4m3fn', got {topk_logprobs_dtype!r}")
    if boundary_dtype not in ("bf16", "int8_g64"):
        raise ValueError(f"boundary_dtype must be 'bf16' or 'int8_g64', got {boundary_dtype!r}")
    if int(schema_version) == CACHE_SCHEMA_VERSION and (
        topk_logprobs_dtype != "fp16" or boundary_dtype != "bf16"
    ):
        raise ValueError(
            "topk_logprobs_dtype='fp8_e4m3fn' and boundary_dtype='int8_g64' require schema_version=3."
        )
    if int(top_k) <= 0:
        raise ValueError(f"top_k must be >= 1, got {top_k}")
    if not math.isfinite(temperature) or float(temperature) <= 0.0:
        raise ValueError(f"temperature must be finite and > 0, got {temperature}")
    if int(batch_size) <= 0:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    if int(logit_tile_size) <= 0:
        raise ValueError(f"logit_tile_size must be >= 1, got {logit_tile_size}")
    if int(meta_block_size) <= 0:
        raise ValueError(f"meta_block_size must be >= 1, got {meta_block_size}")

    c_dir = Path(corpus_dir).resolve()
    out_dir = Path(cache_dir).resolve()
    src_ids_path = c_dir / "input_ids.int32"
    if not src_ids_path.is_file():
        raise FileNotFoundError(f"Source corpus input_ids.int32 not found: {src_ids_path}")
    if out_dir == c_dir:
        raise ValueError(
            f"cache_dir ({out_dir}) must not equal corpus_dir ({c_dir}); refusing to overwrite source corpus."
        )
    dst_ids_candidate = out_dir / "input_ids.int32"
    if dst_ids_candidate.exists() and dst_ids_candidate.samefile(src_ids_path):
        raise ValueError(
            f"Destination input_ids.int32 ({dst_ids_candidate}) aliases source ({src_ids_path})."
        )
    if out_dir.exists():
        if not out_dir.is_dir():
            raise FileExistsError(f"cache_dir exists and is not a directory: {out_dir}")
        if any(out_dir.iterdir()):
            raise FileExistsError(
                f"cache_dir ({out_dir}) is non-empty; refuse in-place overwrite to prevent mixed artifacts. "
                "Specify a fresh directory or remove the old cache explicitly."
            )

    corpus_meta = json.loads((c_dir / "corpus_meta.json").read_text(encoding="utf-8"))
    num_seqs = int(corpus_meta["num_sequences"])
    seq_len = int(corpus_meta["seq_len"])
    if num_seqs <= 0 or seq_len < 2:
        raise ValueError(f"Invalid corpus dimensions: num_sequences={num_seqs}, seq_len={seq_len}")
    expected_src_bytes = num_seqs * seq_len * 4
    actual_src_bytes = src_ids_path.stat().st_size
    if actual_src_bytes != expected_src_bytes:
        raise ValueError(
            f"Source corpus byte size mismatch: {actual_src_bytes} != expected {expected_src_bytes}"
        )

    t_aligned = seq_len - 1
    dev = torch.device(device)

    # Locate inner HF backbone + lm_head (works for HF Qwen3/LLaMA AND VanillaCausalLM).
    is_vanilla = hasattr(teacher, "embed_tokens") and hasattr(teacher, "model") and hasattr(teacher, "lm_head")
    if is_vanilla:
        inner = teacher.model
        embed_mod = teacher.embed_tokens
        lm_head = teacher.lm_head
        layers = inner.layers
        hidden_size = int(embed_mod.weight.shape[1])
        vocab_size = int(lm_head.weight.shape[0])
    else:
        inner = getattr(teacher, "model", teacher)
        if hasattr(inner, "language_model"):
            inner = inner.language_model
        embed_mod = inner.embed_tokens
        lm_head = teacher.lm_head
        layers = inner.layers
        hidden_size = int(embed_mod.weight.shape[1])
        vocab_size = int(lm_head.weight.shape[0])

    k_eff = min(int(top_k), vocab_size)
    num_blocks = seq_len // int(meta_block_size)
    save_boundary = boundary_layer_idx is not None and num_blocks > 0
    txt_cfg = getattr(getattr(teacher, "config", None), "text_config", getattr(teacher, "config", None))
    num_loops = int(getattr(txt_cfg, "num_loops", 1) or 1)
    num_logical_layers = len(layers) * num_loops
    if boundary_layer_idx is not None and not (0 <= int(boundary_layer_idx) < num_logical_layers):
        raise ValueError(
            f"boundary_layer_idx={boundary_layer_idx} out of range for {num_logical_layers} teacher layers "
            f"({len(layers)} physical x {num_loops} loop(s))"
        )
    boundary_phys_idx = (int(boundary_layer_idx) % len(layers)) if boundary_layer_idx is not None else 0
    boundary_loop_idx = (int(boundary_layer_idx) // len(layers)) if boundary_layer_idx is not None else 0

    src_ids = np.memmap(src_ids_path, dtype="<i4", mode="r", shape=(num_seqs, seq_len))

    # Validate source ID range before staging writes.
    if int(src_ids.min()) < 0 or int(src_ids.max()) >= vocab_size:
        raise ValueError(
            f"Source token IDs out of vocab range [0, {vocab_size}): "
            f"min={int(src_ids.min())}, max={int(src_ids.max())}"
        )

    use_v3 = int(schema_version) == CACHE_SCHEMA_VERSION_V3
    use_u18_ids = use_v3 and vocab_size <= (1 << 18)
    topk_ids_encoding = "u18" if use_u18_ids else "int32"
    k_hi_bytes = (k_eff + 3) // 4
    use_fp8_lp = use_v3 and topk_logprobs_dtype == "fp8_e4m3fn"
    use_int8_boundary = use_v3 and save_boundary and boundary_dtype == "int8_g64"
    eff_group_size = resolve_int8_group_size(hidden_size, preferred=boundary_group_size) if use_int8_boundary else 0
    num_boundary_groups = (hidden_size // eff_group_size) if use_int8_boundary else 0

    out_dir.parent.mkdir(parents=True, exist_ok=True)
    stage_dir = Path(tempfile.mkdtemp(prefix=f".{out_dir.name}.staging.", dir=out_dir.parent))
    hook_handle = None
    dst_ids = topk_ids_mm = topk_ids_lo_mm = topk_ids_hi_mm = topk_lp_mm = log_tail_mm = None
    boundary_mm = boundary_scales_mm = None

    try:
        # Copy input_ids reference cleanly into staging dir (explicit little-endian <i4).
        dst_ids = np.memmap(stage_dir / "input_ids.int32", dtype="<i4", mode="w+", shape=(num_seqs, seq_len))
        dst_ids[:] = src_ids[:]
        dst_ids.flush()

        if use_u18_ids:
            topk_ids_lo_mm = np.memmap(
                stage_dir / "topk_ids_low.u16", dtype="<u2", mode="w+", shape=(num_seqs, t_aligned, k_eff)
            )
            topk_ids_hi_mm = np.memmap(
                stage_dir / "topk_ids_hi2.u8", dtype="u1", mode="w+", shape=(num_seqs, t_aligned, k_hi_bytes)
            )
        else:
            topk_ids_mm = np.memmap(
                stage_dir / "topk_ids.int32", dtype="<i4", mode="w+", shape=(num_seqs, t_aligned, k_eff)
            )

        if use_fp8_lp:
            topk_lp_mm = np.memmap(
                stage_dir / "topk_logprobs.fp8", dtype="u1", mode="w+", shape=(num_seqs, t_aligned, k_eff)
            )
        else:
            topk_lp_mm = np.memmap(
                stage_dir / "topk_logprobs.fp16", dtype="<f2", mode="w+", shape=(num_seqs, t_aligned, k_eff)
            )
        log_tail_mm = np.memmap(
            stage_dir / "log_tail.fp32", dtype="<f4", mode="w+", shape=(num_seqs, t_aligned)
        )
        if save_boundary:
            if use_int8_boundary:
                boundary_mm = np.memmap(
                    stage_dir / "boundary_hiddens.i8",
                    dtype="<i1",
                    mode="w+",
                    shape=(num_seqs, num_blocks, hidden_size),
                )
                boundary_scales_mm = np.memmap(
                    stage_dir / "boundary_scales.fp16",
                    dtype="<f2",
                    mode="w+",
                    shape=(num_seqs, num_blocks, num_boundary_groups),
                )
            else:
                boundary_mm = np.memmap(
                    stage_dir / "boundary_hiddens.bf16",
                    dtype="<u2",
                    mode="w+",
                    shape=(num_seqs, num_blocks, hidden_size),
                )

        captured_boundary: list[torch.Tensor] = []
        if save_boundary:
            assert boundary_layer_idx is not None

            def _boundary_hook(_mod, _inp, output):
                h = output[0] if isinstance(output, tuple) else output
                end_indices = torch.arange(
                    meta_block_size - 1,
                    num_blocks * meta_block_size,
                    meta_block_size,
                    device=h.device,
                )
                captured_boundary.append(h.index_select(1, end_indices).detach())

            hook_handle = layers[boundary_phys_idx].register_forward_hook(_boundary_hook)

        teacher.eval()
        t0 = time.perf_counter()
        head_mass_samples: list[np.ndarray] = []
        embed_rms_samples: list[float] = []
        boundary_rms_samples: list[np.ndarray] = []

        rows_written = 0
        n_batches = math.ceil(num_seqs / float(batch_size))
        for b_idx, start in enumerate(range(0, num_seqs, batch_size)):
            end = min(num_seqs, start + batch_size)
            bsz = end - start
            batch_ids = torch.from_numpy(np.array(src_ids[start:end], dtype=np.int64)).to(dev)
            captured_boundary.clear()

            if len(embed_rms_samples) < 32:
                emb = embed_mod(batch_ids).float()
                e_rms = emb.pow(2).mean(dim=-1).sqrt().median().item()
                embed_rms_samples.append(float(e_rms))

            if is_vanilla:
                # Bypass full teacher lm_head(hidden) allocation; project only in tiles below!
                h_emb = embed_mod(batch_ids)
                hidden_full, _ = inner(h_emb, past_kv=None, use_cache=False)
                final_h = hidden_full[:, :-1, :]  # (bsz, T-1, D)
            else:
                out = inner(input_ids=batch_ids, use_cache=False, output_hidden_states=False, return_dict=True)
                final_h = out.last_hidden_state[:, :-1, :]  # (bsz, T-1, D)

            if save_boundary and boundary_mm is not None:
                if boundary_loop_idx >= len(captured_boundary):
                    raise RuntimeError(
                        f"Boundary hook captured {len(captured_boundary)} pass(es), need loop {boundary_loop_idx}"
                    )
                b_h = captured_boundary[boundary_loop_idx]  # (bsz, num_blocks, D)
                if len(boundary_rms_samples) < 32:
                    b_rms = b_h.float().pow(2).mean(dim=-1).sqrt().cpu().numpy().reshape(-1)
                    boundary_rms_samples.append(b_rms)
                if use_int8_boundary:
                    assert boundary_scales_mm is not None
                    q_np, s_np = pack_int8_groupwise(b_h, group_size=eff_group_size)
                    boundary_mm[start:end] = q_np
                    boundary_scales_mm[start:end] = s_np
                else:
                    b_bf16_u16 = (
                        b_h.to(torch.bfloat16).contiguous().cpu().view(torch.uint16).numpy().astype("<u2", copy=False)
                    )
                    boundary_mm[start:end] = b_bf16_u16

            # Tiled projection through teacher lm_head so (bsz, T-1, V) is never allocated at once.
            flat_h = final_h.reshape(bsz * t_aligned, hidden_size)
            n_toks = flat_h.shape[0]
            out_ids = np.empty((n_toks, k_eff), dtype="<i4")
            out_lp = np.empty((n_toks, k_eff), dtype=("u1" if use_fp8_lp else "<f2"))
            out_tail = np.empty((n_toks,), dtype="<f4")

            toks_written = 0
            for ts in range(0, n_toks, logit_tile_size):
                te = min(n_toks, ts + logit_tile_size)
                h_t = flat_h[ts:te]
                if h_t.dtype != lm_head.weight.dtype:
                    h_t = h_t.to(lm_head.weight.dtype)
                z_t = F.linear(h_t, lm_head.weight)
                tk_i, tk_lp, lt, hm = compute_teacher_topk_and_tail(
                    z_t, top_k=k_eff, temperature=temperature
                )
                tk_i_np = tk_i.cpu().numpy().astype("<i4", copy=False)
                if int(tk_i_np.min()) < 0 or int(tk_i_np.max()) >= vocab_size:
                    raise ValueError("Generated top-K IDs out of vocabulary range.")
                out_ids[ts:te] = tk_i_np
                if use_fp8_lp:
                    # Clamp to finite e4m3fn range [-448, 0] BEFORE cast because -inf casts to NaN in e4m3fn.
                    lp_u8 = (
                        tk_lp.float()
                        .clamp(min=-448.0, max=0.0)
                        .to(torch.float8_e4m3fn)
                        .contiguous()
                        .cpu()
                        .view(torch.uint8)
                        .numpy()
                    )
                    out_lp[ts:te] = lp_u8
                else:
                    out_lp[ts:te] = tk_lp.cpu().numpy().astype("<f2", copy=False)
                out_tail[ts:te] = lt.cpu().numpy().astype("<f4", copy=False)
                toks_written += te - ts
                if len(head_mass_samples) < 64:
                    head_mass_samples.append(hm.cpu().numpy())

            if toks_written != n_toks:
                raise RuntimeError(f"Incomplete tile write: {toks_written} != {n_toks}")

            ids_3d = out_ids.reshape(bsz, t_aligned, k_eff)
            if use_u18_ids:
                assert topk_ids_lo_mm is not None and topk_ids_hi_mm is not None
                lo_np, hi_np = pack_18bit_ids(ids_3d)
                topk_ids_lo_mm[start:end] = lo_np
                topk_ids_hi_mm[start:end] = hi_np
            else:
                assert topk_ids_mm is not None
                topk_ids_mm[start:end] = ids_3d
            topk_lp_mm[start:end] = out_lp.reshape(bsz, t_aligned, k_eff)
            log_tail_mm[start:end] = out_tail.reshape(bsz, t_aligned)
            rows_written += bsz

            if log_every > 0 and ((b_idx + 1) % log_every == 0 or (b_idx + 1) == n_batches):
                dt = max(time.perf_counter() - t0, 1e-6)
                tok_done = end * seq_len
                print(
                    f"[teacher-cache] {end}/{num_seqs} seqs ({tok_done/1e6:.2f}M tok) | "
                    f"{tok_done/dt:.0f} tok/s | {dt:.1f}s",
                    flush=True,
                )

        if rows_written != num_seqs:
            raise RuntimeError(f"Incomplete teacher cache build: wrote {rows_written} / {num_seqs} rows.")

        # Flush and close all memmaps before computing digests and renaming.
        for mm_obj in (
            dst_ids,
            topk_ids_mm,
            topk_ids_lo_mm,
            topk_ids_hi_mm,
            topk_lp_mm,
            log_tail_mm,
            boundary_mm,
            boundary_scales_mm,
        ):
            if mm_obj is not None:
                mm_obj.flush()
        dst_ids = topk_ids_mm = topk_ids_lo_mm = topk_ids_hi_mm = topk_lp_mm = log_tail_mm = None
        boundary_mm = boundary_scales_mm = None

        array_specs: list[tuple[str, str, list[int]]] = [
            ("input_ids.int32", "<i4", [num_seqs, seq_len]),
        ]
        if use_u18_ids:
            array_specs.append(("topk_ids_low.u16", "<u2", [num_seqs, t_aligned, k_eff]))
            array_specs.append(("topk_ids_hi2.u8", "u1", [num_seqs, t_aligned, k_hi_bytes]))
        else:
            array_specs.append(("topk_ids.int32", "<i4", [num_seqs, t_aligned, k_eff]))
        if use_fp8_lp:
            array_specs.append(("topk_logprobs.fp8", "u1", [num_seqs, t_aligned, k_eff]))
        else:
            array_specs.append(("topk_logprobs.fp16", "<f2", [num_seqs, t_aligned, k_eff]))
        array_specs.append(("log_tail.fp32", "<f4", [num_seqs, t_aligned]))
        if save_boundary:
            if use_int8_boundary:
                array_specs.append(("boundary_hiddens.i8", "<i1", [num_seqs, num_blocks, hidden_size]))
                array_specs.append(("boundary_scales.fp16", "<f2", [num_seqs, num_blocks, num_boundary_groups]))
            else:
                array_specs.append(("boundary_hiddens.bf16", "<u2", [num_seqs, num_blocks, hidden_size]))

        files_meta: dict[str, dict[str, Any]] = {}
        for fname, dtype_str, shape in array_specs:
            fpath = stage_dir / fname
            _fsync_file(fpath)
            digest, byte_len = _file_sha256_and_size(fpath)
            expected_len = int(math.prod(shape) * np.dtype(dtype_str).itemsize)
            if byte_len != expected_len:
                raise RuntimeError(f"Staged file {fname} byte length {byte_len} != expected {expected_len}")
            files_meta[fname] = {
                "dtype": dtype_str,
                "byteorder": "little",
                "shape": shape,
                "byte_length": byte_len,
                "sha256": digest,
            }

        hm_all = np.concatenate(head_mass_samples) if head_mass_samples else np.array([1.0], dtype=np.float32)
        b_rms_all = np.concatenate(boundary_rms_samples) if boundary_rms_samples else np.array([], dtype=np.float32)
        elapsed = time.perf_counter() - t0

        meta: dict[str, Any] = {
            "schema_version": int(schema_version),
            "byteorder": "little",
            "teacher_id": teacher_id or str(getattr(getattr(teacher, "config", None), "_name_or_path", "unknown")),
            "corpus_meta": corpus_meta,
            "num_sequences": num_seqs,
            "seq_len": seq_len,
            "top_k": k_eff,
            "temperature": float(temperature),
            "vocab_size": vocab_size,
            "hidden_size": hidden_size,
            "boundary_layer_idx": boundary_layer_idx,
            "meta_block_size": int(meta_block_size),
            "num_blocks": int(num_blocks) if save_boundary else 0,
            "has_boundary_hiddens": bool(save_boundary),
            "files": files_meta,
            "head_mass_median": float(np.median(hm_all)),
            "head_mass_p10": float(np.percentile(hm_all, 10)),
            "embed_rms_median": float(np.median(embed_rms_samples)) if embed_rms_samples else None,
            "boundary_rms_median": float(np.median(b_rms_all)) if b_rms_all.size > 0 else None,
            "boundary_rms_p10": float(np.percentile(b_rms_all, 10)) if b_rms_all.size > 0 else None,
            "boundary_rms_p90": float(np.percentile(b_rms_all, 90)) if b_rms_all.size > 0 else None,
            "build_wall_seconds": round(elapsed, 2),
            "build_tok_per_s": round((num_seqs * seq_len) / max(elapsed, 1e-6), 1),
        }
        if use_v3:
            meta["topk_ids_encoding"] = topk_ids_encoding
            meta["topk_logprobs_dtype"] = topk_logprobs_dtype
            meta["boundary_dtype"] = boundary_dtype if save_boundary else None
            meta["boundary_group_size"] = eff_group_size if use_int8_boundary else None
        meta_path = stage_dir / "cache_meta.json"
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        _fsync_file(meta_path)
        _fsync_dir(stage_dir)

        # Publish atomically: remove empty target dir if caller pre-created it, then rename staging dir.
        if out_dir.exists():
            out_dir.rmdir()
        os.rename(stage_dir, out_dir)
        _fsync_dir(out_dir.parent)
        stage_dir = None  # Published successfully; do not remove in finally.
        return meta
    finally:
        if hook_handle is not None:
            hook_handle.remove()
        del dst_ids, topk_ids_mm, topk_ids_lo_mm, topk_ids_hi_mm, topk_lp_mm, log_tail_mm, boundary_mm, boundary_scales_mm
        if stage_dir is not None and stage_dir.exists():
            shutil.rmtree(stage_dir, ignore_errors=True)


class CachedTeacherBatchIterator:
    """Resumable, schema-validated batch iterator over an offline memmap teacher cache shard."""

    def __init__(
        self,
        cache_dir: str | Path,
        batch_size: int = 4,
        shuffle: bool = True,
        seed: int = 42,
        start_cursor: int = 0,
        verify_digests: bool = True,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        meta_path = self.cache_dir / "cache_meta.json"
        raw_meta = meta_path.read_bytes()
        self._meta_sha256 = hashlib.sha256(raw_meta).hexdigest()
        self.meta = json.loads(raw_meta.decode("utf-8"))

        schema_version = self.meta.get("schema_version")
        if schema_version not in SUPPORTED_SCHEMA_VERSIONS:
            raise ValueError(
                f"Unsupported teacher cache schema_version={schema_version!r} "
                f"(expected one of {SUPPORTED_SCHEMA_VERSIONS})."
            )
        if schema_version >= CACHE_SCHEMA_VERSION and self.meta.get("byteorder") != "little":
            raise ValueError(f"Unsupported cache byteorder={self.meta.get('byteorder')!r}")
        self.schema_version = int(schema_version)

        self.num_sequences = int(self.meta["num_sequences"])
        self.seq_len = int(self.meta["seq_len"])
        self.top_k = int(self.meta["top_k"])
        self.hidden_size = int(self.meta["hidden_size"])
        self.vocab_size = int(self.meta["vocab_size"])
        self.temperature = float(self.meta["temperature"])
        self.boundary_layer_idx = self.meta.get("boundary_layer_idx")
        self.meta_block_size = int(self.meta.get("meta_block_size", 4))
        self.teacher_id = self.meta.get("teacher_id")
        self.num_blocks = int(self.meta.get("num_blocks", 0))
        self.has_boundary = bool(self.meta.get("has_boundary_hiddens", False))

        if self.num_sequences <= 0 or self.seq_len < 2 or self.top_k <= 0 or self.vocab_size <= 0 or self.hidden_size <= 0:
            raise ValueError(
                f"Invalid cache dimensions in manifest: num_sequences={self.num_sequences}, "
                f"seq_len={self.seq_len}, top_k={self.top_k}, vocab_size={self.vocab_size}, hidden_size={self.hidden_size}"
            )
        if not math.isfinite(self.temperature) or self.temperature <= 0.0:
            raise ValueError(f"Invalid cache temperature={self.temperature}")
        if self.meta_block_size <= 0:
            raise ValueError(f"Invalid cache meta_block_size={self.meta_block_size}")
        if self.has_boundary and self.num_blocks <= 0:
            raise ValueError(f"Cache claims has_boundary_hiddens=True but num_blocks={self.num_blocks}")

        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self.cursor = int(start_cursor)

        if self.cursor < 0:
            raise ValueError(f"start_cursor must be >= 0, got {self.cursor}")
        if self.batch_size <= 0 or self.batch_size > self.num_sequences:
            raise ValueError(
                f"batch_size ({self.batch_size}) must be in [1, num_sequences={self.num_sequences}]"
            )

        t_aligned = self.seq_len - 1
        files_meta = self.meta.get("files") if isinstance(self.meta.get("files"), dict) else None

        def _open_validated(fname: str, expected_dtype: str, expected_shape: tuple[int, ...]) -> np.memmap:
            fpath = self.cache_dir / fname
            if not fpath.is_file():
                raise FileNotFoundError(f"Missing cache array file: {fpath}")
            expected_bytes = int(math.prod(expected_shape) * np.dtype(expected_dtype).itemsize)
            actual_bytes = fpath.stat().st_size
            if actual_bytes != expected_bytes:
                raise ValueError(
                    f"Cache file {fname} byte length mismatch: actual={actual_bytes} != expected={expected_bytes}"
                )
            if files_meta is not None:
                finfo = files_meta.get(fname)
                if not isinstance(finfo, dict):
                    raise ValueError(f"Cache manifest missing file metadata entry for {fname}")
                if finfo.get("dtype") != expected_dtype:
                    raise ValueError(
                        f"Cache file {fname} dtype mismatch: manifest={finfo.get('dtype')!r} != {expected_dtype!r}"
                    )
                if tuple(int(x) for x in finfo.get("shape", ())) != expected_shape:
                    raise ValueError(
                        f"Cache file {fname} shape mismatch: manifest={finfo.get('shape')} != {expected_shape}"
                    )
                if int(finfo.get("byte_length", -1)) != expected_bytes:
                    raise ValueError(
                        f"Cache file {fname} manifest byte_length mismatch: {finfo.get('byte_length')} != {expected_bytes}"
                    )
                if verify_digests and "sha256" in finfo:
                    actual_sha, _ = _file_sha256_and_size(fpath)
                    if actual_sha != finfo["sha256"]:
                        raise ValueError(
                            f"Cache file {fname} SHA-256 mismatch: actual={actual_sha} != manifest={finfo['sha256']}"
                        )
            elif schema_version >= CACHE_SCHEMA_VERSION:
                raise ValueError(
                    f"Schema v{schema_version} teacher cache manifest must include 'files' integrity metadata."
                )
            return np.memmap(fpath, dtype=expected_dtype, mode="r", shape=expected_shape)

        self._input_ids = _open_validated("input_ids.int32", "<i4", (self.num_sequences, self.seq_len))

        self._topk_ids_encoding = str(
            self.meta.get("topk_ids_encoding", "int32") if self.schema_version >= CACHE_SCHEMA_VERSION_V3 else "int32"
        )
        self._topk_ids: np.memmap | None = None
        self._topk_ids_lo: np.memmap | None = None
        self._topk_ids_hi: np.memmap | None = None
        if self._topk_ids_encoding == "u18":
            k_hi_bytes = (self.top_k + 3) // 4
            self._topk_ids_lo = _open_validated("topk_ids_low.u16", "<u2", (self.num_sequences, t_aligned, self.top_k))
            self._topk_ids_hi = _open_validated("topk_ids_hi2.u8", "u1", (self.num_sequences, t_aligned, k_hi_bytes))
        elif self._topk_ids_encoding == "int32":
            self._topk_ids = _open_validated("topk_ids.int32", "<i4", (self.num_sequences, t_aligned, self.top_k))
        else:
            raise ValueError(f"Unsupported topk_ids_encoding={self._topk_ids_encoding!r}")

        self._topk_lp_dtype = str(
            self.meta.get("topk_logprobs_dtype", "fp16") if self.schema_version >= CACHE_SCHEMA_VERSION_V3 else "fp16"
        )
        if self._topk_lp_dtype == "fp8_e4m3fn":
            self._topk_lp = _open_validated("topk_logprobs.fp8", "u1", (self.num_sequences, t_aligned, self.top_k))
        elif self._topk_lp_dtype == "fp16":
            self._topk_lp = _open_validated("topk_logprobs.fp16", "<f2", (self.num_sequences, t_aligned, self.top_k))
        else:
            raise ValueError(f"Unsupported topk_logprobs_dtype={self._topk_lp_dtype!r}")

        self._log_tail = _open_validated("log_tail.fp32", "<f4", (self.num_sequences, t_aligned))

        self._boundary_dtype = str(
            self.meta.get("boundary_dtype", "bf16") if self.schema_version >= CACHE_SCHEMA_VERSION_V3 else "bf16"
        )
        self._boundary_group_size = int(self.meta.get("boundary_group_size") or 64)
        self._boundary: np.memmap | None = None
        self._boundary_scales: np.memmap | None = None
        if self.has_boundary:
            if self._boundary_dtype == "int8_g64":
                if self._boundary_group_size <= 0 or (self.hidden_size % self._boundary_group_size) != 0:
                    raise ValueError(
                        f"Invalid boundary_group_size={self._boundary_group_size} for hidden_size={self.hidden_size}"
                    )
                n_groups = self.hidden_size // self._boundary_group_size
                self._boundary = _open_validated(
                    "boundary_hiddens.i8", "<i1", (self.num_sequences, self.num_blocks, self.hidden_size)
                )
                self._boundary_scales = _open_validated(
                    "boundary_scales.fp16", "<f2", (self.num_sequences, self.num_blocks, n_groups)
                )
            elif self._boundary_dtype == "bf16":
                self._boundary = _open_validated(
                    "boundary_hiddens.bf16",
                    "<u2",
                    (self.num_sequences, self.num_blocks, self.hidden_size),
                )
            else:
                raise ValueError(f"Unsupported boundary_dtype={self._boundary_dtype!r}")
        self._epoch = self.cursor // self.num_sequences
        self._order = self._make_order(self._epoch)

    def _make_order(self, epoch: int) -> np.ndarray:
        idx = np.arange(self.num_sequences, dtype=np.int64)
        if self.shuffle:
            rng = np.random.default_rng(self.seed + epoch * 1009)
            rng.shuffle(idx)
        return idx

    def state_dict(self) -> dict[str, Any]:
        return {
            "cursor": self.cursor,
            "seed": self.seed,
            "shuffle": self.shuffle,
            "batch_size": self.batch_size,
            "num_sequences": self.num_sequences,
            "cache_meta_sha256": self._meta_sha256,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        cursor = int(state.get("cursor", 0))
        if cursor < 0:
            raise ValueError(f"Iterator checkpoint cursor must be >= 0, got {cursor}")
        if "shuffle" in state and bool(state["shuffle"]) != self.shuffle:
            raise ValueError(
                f"Iterator checkpoint shuffle mismatch: saved={state['shuffle']} vs current={self.shuffle}"
            )
        if "num_sequences" in state and int(state["num_sequences"]) != self.num_sequences:
            raise ValueError(
                f"Iterator checkpoint num_sequences mismatch: saved={state['num_sequences']} vs current={self.num_sequences}"
            )
        if "batch_size" in state and int(state["batch_size"]) != self.batch_size:
            raise ValueError(
                f"Iterator checkpoint batch_size mismatch: saved={state['batch_size']} vs current={self.batch_size}"
            )
        if "cache_meta_sha256" in state and str(state["cache_meta_sha256"]) != self._meta_sha256:
            raise ValueError("Iterator checkpoint cache_meta_sha256 does not match loaded teacher cache.")
        if "seed" in state:
            self.seed = int(state["seed"])
        self.cursor = cursor
        self._epoch = self.cursor // self.num_sequences
        self._order = self._make_order(self._epoch)

    def __iter__(self) -> "CachedTeacherBatchIterator":
        return self

    def __next__(self) -> CachedTeacherBatch:
        indices: list[int] = []
        for _ in range(self.batch_size):
            ep = self.cursor // self.num_sequences
            if ep != self._epoch:
                self._epoch = ep
                self._order = self._make_order(ep)
            indices.append(int(self._order[self.cursor % self.num_sequences]))
            self.cursor += 1

        idx_arr = np.asarray(indices, dtype=np.int64)
        # Convert explicit little-endian wire views to native byte order before Torch reinterpretation.
        input_ids = torch.from_numpy(np.asarray(self._input_ids[idx_arr], dtype=np.int64).copy())
        if self._topk_ids_encoding == "u18":
            assert self._topk_ids_lo is not None and self._topk_ids_hi is not None
            lo_np = np.asarray(self._topk_ids_lo[idx_arr], dtype=np.uint16).copy()
            hi_np = np.asarray(self._topk_ids_hi[idx_arr], dtype=np.uint8).copy()
            topk_ids = torch.from_numpy(unpack_18bit_ids(lo_np, hi_np))
        else:
            assert self._topk_ids is not None
            topk_ids = torch.from_numpy(np.asarray(self._topk_ids[idx_arr], dtype=np.int32).copy())

        if self._topk_lp_dtype == "fp8_e4m3fn":
            lp_u8 = torch.from_numpy(np.asarray(self._topk_lp[idx_arr], dtype=np.uint8).copy())
            topk_lp = lp_u8.view(torch.float8_e4m3fn).to(torch.float16)
        else:
            topk_lp = torch.from_numpy(np.asarray(self._topk_lp[idx_arr], dtype=np.float16).copy())
        log_tail = torch.from_numpy(np.asarray(self._log_tail[idx_arr], dtype=np.float32).copy())

        boundary = None
        if self._boundary is not None:
            if self._boundary_dtype == "int8_g64":
                assert self._boundary_scales is not None
                boundary = unpack_int8_groupwise(
                    self._boundary[idx_arr],
                    self._boundary_scales[idx_arr],
                    group_size=self._boundary_group_size,
                    dtype=torch.bfloat16,
                )
            else:
                b_u16 = torch.from_numpy(np.asarray(self._boundary[idx_arr], dtype=np.uint16).copy())
                boundary = b_u16.view(torch.bfloat16)

        return CachedTeacherBatch(
            input_ids=input_ids,
            topk_ids=topk_ids,
            topk_logprobs=topk_lp,
            log_tail=log_tail,
            boundary_hiddens=boundary,
            temperature=self.temperature,
            boundary_layer_idx=self.boundary_layer_idx,
            meta_block_size=self.meta_block_size,
            vocab_size=self.vocab_size,
            hidden_size=self.hidden_size,
            teacher_id=self.teacher_id,
        )
