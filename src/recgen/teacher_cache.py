"""Pre-tokenized int32 memmap corpora & offline top-K + causal-boundary teacher cache."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from queue import Queue
from threading import Thread
import gzip
import hashlib
import json
import math
import os
import shutil
import tempfile
import time
from dataclasses import dataclass, replace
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


def _quantize_groups(x: torch.Tensor, group_size: int):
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
    return q.reshape(x.shape).contiguous(), scales_fp16.squeeze(-1).contiguous()


def pack_int8_groupwise(x: torch.Tensor, group_size: int = 64) -> tuple[np.ndarray, np.ndarray]:
    q, s = _quantize_groups(x, group_size)
    return q.cpu().numpy().astype("<i1", copy=False), s.cpu().numpy().astype("<f2", copy=False)


def _pack_ids(ids):
    hi = F.pad((ids >> 16).byte(), (0, -ids.size(-1) % 4))
    return ids.to(torch.uint16), (hi[..., ::4] | (hi[..., 1::4] << 2)
                                    | (hi[..., 2::4] << 4) | (hi[..., 3::4] << 6))


def prepend_bos_tokens(ids: torch.Tensor, bos_token_id: int | None):
    """Keep the original chunk-aligned row length."""
    if bos_token_id is None:
        raise ValueError("--prepend-bos requires a tokenizer with bos_token_id")
    return F.pad(ids[..., :-1], (1, 0), value=bos_token_id)


def tap_projection(hidden_size, dim=512, seed=42):
    """Generate on CPU with a private RNG so teacher and student share the same basis."""
    if dim <= 0:
        raise ValueError("tap_jl_dim must be positive")
    gen = torch.Generator(device="cpu").manual_seed(seed)
    q, r = torch.linalg.qr(torch.randn(hidden_size, min(dim, hidden_size), generator=gen,
                                       device="cpu", dtype=torch.float64), mode="reduced")
    return (q * r.diagonal().sign()).float().contiguous()


@contextmanager
def capture_teacher_taps(layers, indices, block_size=4):
    """Count passes per physical layer to disambiguate looped teacher stacks."""
    outputs = {}
    counts = {}
    handles = []

    def hook(physical):
        def capture(_, inputs, output):
            logical = physical + counts.get(physical, 0) * len(layers)
            counts[physical] = counts.get(physical, 0) + 1
            if logical in indices:
                h = output[0] if isinstance(output, tuple) else output
                outputs[logical] = h[:, block_size - 1::block_size].detach().contiguous()
        return capture

    @contextmanager
    def batch():
        counts.clear()
        outputs.clear()
        yield outputs
        if set(outputs) != set(indices):
            raise RuntimeError(f"Missing teacher taps {set(indices) - set(outputs)}")

    try:
        for i in sorted({i % len(layers) for i in indices}):
            handles.append(layers[i].register_forward_hook(hook(i)))
        yield batch
    finally:
        for handle in handles:
            handle.remove()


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
    topk_ids: torch.Tensor | None  # (B, T-1, K) int32
    topk_logprobs: torch.Tensor | None  # (B, T-1, K) float16
    log_tail: torch.Tensor | None  # (B, T-1) float32
    boundary_hiddens: torch.Tensor | None = None  # (B, T // meta_B, D) bfloat16/float32
    labels: torch.Tensor | None = None  # optional (B, T) int64 with -100 masks
    # Provenance fields populated by CachedTeacherBatchIterator for strict training-time validation.
    temperature: float | None = None
    boundary_layer_idx: int | None = None
    meta_block_size: int | None = None
    vocab_size: int | None = None
    hidden_size: int | None = None
    teacher_id: str | None = None

    tap_hiddens: dict[int, torch.Tensor] | None = None
    is_selfgen: torch.Tensor | None = None  # optional (B,) bool mask for dual-mode KD

    def to(self, device: torch.device, non_blocking: bool = True) -> "CachedTeacherBatch":
        def move(t):
            return t.to(device, non_blocking=non_blocking) if t is not None else None
        return replace(self, input_ids=move(self.input_ids), topk_ids=move(self.topk_ids),
                       topk_logprobs=move(self.topk_logprobs), log_tail=move(self.log_tail),
                       boundary_hiddens=move(self.boundary_hiddens), labels=move(self.labels),
                       tap_hiddens={i: move(t) for i, t in self.tap_hiddens.items()} if self.tap_hiddens else None,
                       is_selfgen=move(self.is_selfgen))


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

    topk_z, topk_idx = torch.topk(logits, k=k, dim=-1)
    z_max = topk_z[..., :1].float()
    valid = torch.isfinite(z_max).all()
    if logits.is_cuda:
        torch._assert_async(valid, "Nonfinite teacher logits")
    elif not valid:
        raise ValueError("Teacher logits contain a row with no finite values.")
    z = (logits.float() - z_max) / temperature
    lse = z.logsumexp(-1, keepdim=True)
    topk_lp = (topk_z.float() - z_max) / temperature - lse
    head_mass = topk_lp.exp().sum(dim=-1).clamp(0.0, 1.0)
    # Mask in place after computing the normalizer. This also handles K == V.
    z.scatter_(-1, topk_idx, -torch.inf)
    log_tail = z.logsumexp(-1) - lse.squeeze(-1)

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


def _batch_writer(start, end, arrays):
    """Stage a single byte buffer and let the writer wait for the copy event."""
    flat = torch.cat([t.contiguous().view(torch.uint8).flatten() for _, t in arrays])
    host = torch.empty_like(flat, device="cpu", pin_memory=flat.is_cuda)
    host.copy_(flat, non_blocking=True)
    event = torch.cuda.current_stream(flat.device).record_event() if flat.is_cuda else None
    destinations = [mm for mm, _ in arrays]

    def write():
        if event is not None:
            event.synchronize()
        data = host.numpy()
        offset = 0
        for mm in destinations:
            target = mm[start:end]
            part = data[offset:offset + target.nbytes]
            target[:] = part.view(mm.dtype.newbyteorder("=")).reshape(target.shape)
            offset += target.nbytes
        if offset != data.size:
            raise RuntimeError("Cache batch byte count mismatch")
    return write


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
    prepend_bos: bool = False,
    bos_token_id: int | None = None,
    cache_all_taps: bool = False,
    tap_layers: tuple[int, ...] = (),
    tap_jl_dim: int = 512,
    tap_jl_seed: int = 42,
    self_gen_file: str | Path | None = None,
    self_gen_fraction: float = 0.15,
    self_gen_seed: int = 42,
) -> dict[str, Any]:
    """Run one batched teacher prepass over a pre-tokenized int32 corpus to create offline KD + boundary targets.

    Schema versions:
      - schema_version=2 (default): int32 topk_ids, fp16 topk_logprobs, fp32 log_tail, bf16 boundary_hiddens.
      - schema_version=3 (compact): lossless 18-bit split topk_ids (uint16 low + 2-bit packed high for V<=262,144;
        auto int32 fallback for larger V), fp16 or fp8_e4m3fn topk_logprobs, fp32 log_tail, and bf16 or
        per-group int8 (int8_g64) boundary_hiddens (~1.9-2.5x smaller on disk with near-zero loss).

    Optionally mix pre-tokenized teacher continuations from a separate little-endian int32
    file with the same sequence length and tokenizer, without modifying either corpus.

    Atomic & immutable publication guarantees:
      - Rejects aliasing `cache_dir == corpus_dir` or any non-empty existing `cache_dir`.
      - Validates all parameters and layer indices BEFORE opening any output file.
      - Builds all little-endian wire arrays inside a unique sibling staging directory,
        validates row completion, computes per-array SHA-256 & byte lengths, fsyncs, and
        atomically publishes to `cache_dir`. On failure, cleans up staging with zero partial artifacts.
      - For `VanillaCausalLM` teachers, calls the inner backbone directly without projecting full (B, T, V) logits.
    """
    if cache_all_taps:
        tap_layers = tuple(tap_layers or (10, 21, 26, 33))
        if tuple(sorted(set(tap_layers))) != tap_layers or tap_layers[0] < 0:
            raise ValueError("tap_layers must be strictly increasing and non-negative")
        if boundary_layer_idx is not None and boundary_layer_idx != tap_layers[-1]:
            raise ValueError("boundary_layer_idx must equal the last tap")
        boundary_layer_idx = tap_layers[-1]
        schema_version, boundary_dtype = 3, "int8_g64"
    elif tap_layers:
        raise ValueError("tap_layers requires cache_all_taps")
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
    if prepend_bos and (bos_token_id is None or not 0 <= bos_token_id < vocab_size):
        raise ValueError("--prepend-bos requires a valid bos_token_id")
    if cache_all_taps and not save_boundary:
        raise ValueError("No complete blocks for tap caching")
    taps = tap_layers or ((boundary_layer_idx,) if save_boundary else ())
    projection = tap_projection(hidden_size, tap_jl_dim, tap_jl_seed).to(dev) if len(taps) > 1 else None
    jl_dim = min(hidden_size, tap_jl_dim)
    jl_group = resolve_int8_group_size(jl_dim, boundary_group_size) if projection is not None else 0

    src_ids = np.memmap(src_ids_path, dtype="<i4", mode="r", shape=(num_seqs, seq_len))

    # Validate source ID range before staging writes.
    if int(src_ids.min()) < 0 or int(src_ids.max()) >= vocab_size:
        raise ValueError(
            f"Source token IDs out of vocab range [0, {vocab_size}): "
            f"min={int(src_ids.min())}, max={int(src_ids.max())}"
        )

    generated = None
    mix_count = 0
    if self_gen_file is not None:
        if not 0 <= self_gen_fraction <= 1:
            raise ValueError("self_gen_fraction must be between zero and one")
        mix_count = round(num_seqs * self_gen_fraction)
        row_bytes = seq_len * np.dtype("<i4").itemsize
        available, remainder = divmod(Path(self_gen_file).stat().st_size, row_bytes)
        if remainder or available < mix_count:
            raise ValueError("Expected enough complete int32 continuation rows for the requested fraction")
        if mix_count:
            generated = np.memmap(self_gen_file, dtype="<i4", mode="r", shape=(available, seq_len))
            if generated.min() < 0 or generated.max() >= vocab_size:
                raise ValueError("Teacher continuation IDs out of vocabulary range")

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
    writer = ThreadPoolExecutor(max_workers=1)
    pending = None
    dst_ids = topk_ids_mm = topk_ids_lo_mm = topk_ids_hi_mm = topk_lp_mm = log_tail_mm = None
    boundary_mm = boundary_scales_mm = None

    try:
        # Copy input_ids reference cleanly into staging dir (explicit little-endian <i4).
        dst_ids = np.memmap(stage_dir / "input_ids.int32", dtype="<i4", mode="w+", shape=(num_seqs, seq_len))
        if prepend_bos:
            dst_ids[:, 0] = bos_token_id
            dst_ids[:, 1:] = src_ids[:, :-1]
        else:
            dst_ids[:] = src_ids[:]
        if generated is not None:
            rng = np.random.default_rng(self_gen_seed)
            destinations = np.sort(rng.choice(num_seqs, mix_count, replace=False))
            sources = rng.choice(len(generated), mix_count, replace=False)
            prefix = int(prepend_bos)
            for start in range(0, mix_count, 1024):
                part = slice(start, start + 1024)
                dst_ids[destinations[part], prefix:] = generated[sources[part], :seq_len - prefix]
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

        extra_maps = {}
        extra_specs = []
        for i in taps[:-1]:
            shape = (num_seqs, num_blocks, jl_dim)
            scale_shape = (num_seqs, num_blocks, jl_dim // jl_group)
            files = [(f"tap_{i}.i8", "<i1", list(shape)), (f"tap_{i}_scales.fp16", "<f2", list(scale_shape))]
            extra_specs.extend(files)
            extra_maps[i] = tuple(np.memmap(stage_dir / f, dtype=d, mode="w+", shape=tuple(s)) for f, d, s in files)

        teacher.eval()
        t0 = time.perf_counter()
        head_mass_samples, embed_rms_samples, boundary_rms_samples = [], [], []
        rows_written = 0
        n_batches = math.ceil(num_seqs / float(batch_size))
        with capture_teacher_taps(layers, taps, meta_block_size) as capture_batch:
            for b_idx, start in enumerate(range(0, num_seqs, batch_size)):
                end = min(num_seqs, start + batch_size)
                bsz = end - start
                batch_ids = torch.from_numpy(np.array(dst_ids[start:end], dtype=np.int64)).to(dev)
                if b_idx < 32:
                    embed_rms_samples.append(embed_mod(batch_ids).float().square().mean(-1).sqrt().median())
                with capture_batch() as captured:
                    if is_vanilla:
                        hidden, _ = inner(embed_mod(batch_ids), past_kv=None, use_cache=False)
                    else:
                        hidden = inner(input_ids=batch_ids, use_cache=False, output_hidden_states=False,
                                       return_dict=True).last_hidden_state

                arrays = []
                if save_boundary:
                    boundary = captured[boundary_layer_idx]
                    if b_idx < 32:
                        boundary_rms_samples.append(boundary.float().square().mean(-1).sqrt().flatten())
                    if use_int8_boundary:
                        arrays.extend(zip((boundary_mm, boundary_scales_mm), _quantize_groups(boundary, eff_group_size)))
                    else:
                        arrays.append((boundary_mm, boundary.bfloat16()))
                    for i, maps in extra_maps.items():
                        projected = captured[i].float() @ projection
                        arrays.extend(zip(maps, _quantize_groups(projected, jl_group)))

                flat = hidden[:, :-1].reshape(-1, hidden_size)
                parts = []
                for tile in flat.split(logit_tile_size):
                    logits = F.linear(tile.to(lm_head.weight.dtype), lm_head.weight)
                    ids, lp, tail, mass = compute_teacher_topk_and_tail(logits, k_eff, temperature)
                    parts.append((ids, lp, tail))
                    if len(head_mass_samples) < 64:
                        head_mass_samples.append(mass)
                    del logits
                ids, lp, tail = (torch.cat(tensors) for tensors in zip(*parts))
                if use_u18_ids:
                    arrays.extend(zip((topk_ids_lo_mm, topk_ids_hi_mm), _pack_ids(ids)))
                else:
                    arrays.append((topk_ids_mm, ids))
                if use_fp8_lp:
                    lp = lp.clamp(-448., 0.).to(torch.float8_e4m3fn).view(torch.uint8)
                arrays.extend(((topk_lp_mm, lp), (log_tail_mm, tail)))
                write = _batch_writer(start, end, arrays)
                if pending is not None:
                    pending.result()
                pending = writer.submit(write)
                rows_written += bsz

                if log_every > 0 and ((b_idx + 1) % log_every == 0 or (b_idx + 1) == n_batches):
                    dt = max(time.perf_counter() - t0, 1e-6)
                    tok_done = end * seq_len
                    print(
                        f"[teacher-cache] {end}/{num_seqs} seqs ({tok_done/1e6:.2f}M tok) | "
                        f"{tok_done/dt:.0f} tok/s | {dt:.1f}s",
                        flush=True,
                    )

        if pending is not None:
            pending.result()
        for maps in extra_maps.values():
            for mm in maps:
                mm.flush()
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
        for fname, dtype_str, shape in array_specs + extra_specs:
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

        hm_all = torch.cat(head_mass_samples).cpu().numpy()
        embed_rms_samples = torch.stack(embed_rms_samples).cpu().tolist()
        b_rms_all = torch.cat(boundary_rms_samples).cpu().numpy() if boundary_rms_samples else np.array([])
        elapsed = time.perf_counter() - t0

        meta: dict[str, Any] = {
            "schema_version": int(schema_version),
            "prepend_bos": prepend_bos,
            "self_gen_rows": mix_count,
            "self_gen_seed": self_gen_seed if mix_count else None,
            "bos_token_id": bos_token_id if prepend_bos else None,
            "tap_layers": list(tap_layers),
            "tap_jl_dim": jl_dim if cache_all_taps else None,
            "tap_jl_seed": tap_jl_seed if cache_all_taps else None,
            "tap_group_size": jl_group or None,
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
        writer.shutdown(wait=True)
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
        need_topk: bool = True,
    ) -> None:
        self.need_topk = need_topk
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

        files_meta = self.meta.get("files") if isinstance(self.meta.get("files"), dict) else None

        self._verify_digests = verify_digests
        self._files_meta = files_meta
        _open_validated = self._open_validated
        self._input_ids = _open_validated("input_ids.int32", "<i4", (self.num_sequences, self.seq_len))

        self._topk_ids_encoding = str(
            self.meta.get("topk_ids_encoding", "int32") if self.schema_version >= CACHE_SCHEMA_VERSION_V3 else "int32"
        )
        self._topk_lp_dtype = str(
            self.meta.get("topk_logprobs_dtype", "fp16") if self.schema_version >= CACHE_SCHEMA_VERSION_V3 else "fp16"
        )
        self._topk_ids = self._topk_ids_lo = self._topk_ids_hi = None
        self._topk_lp = self._log_tail = None
        if need_topk:
            self._open_topk()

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
        self.tap_layers = tuple(self.meta.get("tap_layers", ()))
        self._extra_maps = {}
        if self.tap_layers:
            if self.tap_layers[-1] != self.boundary_layer_idx or not self.has_boundary:
                raise ValueError("Cache tap metadata does not match final boundary")
            dim = int(self.meta["tap_jl_dim"])
            group = int(self.meta.get("tap_group_size") or 1)
            if not 0 < dim <= self.hidden_size or group <= 0 or dim % group:
                raise ValueError("Invalid projected tap shape")
            for i in self.tap_layers[:-1]:
                shape = (self.num_sequences, self.num_blocks)
                self._extra_maps[i] = (
                    _open_validated(f"tap_{i}.i8", "<i1", (*shape, dim)),
                    _open_validated(f"tap_{i}_scales.fp16", "<f2", (*shape, dim // group)),
                )
        self._is_selfgen: np.ndarray | None = None
        sg_rows = int(self.meta.get("self_gen_rows") or 0)
        sg_seed = self.meta.get("self_gen_seed")
        if sg_rows > 0 and sg_seed is not None:
            mask = np.zeros(self.num_sequences, dtype=np.bool_)
            rng = np.random.default_rng(int(sg_seed))
            destinations = rng.choice(self.num_sequences, min(sg_rows, self.num_sequences), replace=False)
            mask[destinations] = True
            self._is_selfgen = mask
        self._epoch = self.cursor // self.num_sequences
        self._order = self._make_order(self._epoch)

    def _open_validated(self, fname: str, expected_dtype: str, expected_shape: tuple[int, ...]) -> np.memmap:
        files_meta = self._files_meta
        schema_version = self.schema_version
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
            if self._verify_digests and "sha256" in finfo:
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

    def _open_topk(self):
        t_aligned = self.seq_len - 1
        _open_validated = self._open_validated
        if self._topk_ids_encoding == "u18":
            k_hi_bytes = (self.top_k + 3) // 4
            self._topk_ids_lo = _open_validated("topk_ids_low.u16", "<u2", (self.num_sequences, t_aligned, self.top_k))
            self._topk_ids_hi = _open_validated("topk_ids_hi2.u8", "u1", (self.num_sequences, t_aligned, k_hi_bytes))
        elif self._topk_ids_encoding == "int32":
            self._topk_ids = _open_validated("topk_ids.int32", "<i4", (self.num_sequences, t_aligned, self.top_k))
        else:
            raise ValueError(f"Unsupported topk_ids_encoding={self._topk_ids_encoding!r}")

        if self._topk_lp_dtype == "fp8_e4m3fn":
            self._topk_lp = _open_validated("topk_logprobs.fp8", "u1", (self.num_sequences, t_aligned, self.top_k))
        elif self._topk_lp_dtype == "fp16":
            self._topk_lp = _open_validated("topk_logprobs.fp16", "<f2", (self.num_sequences, t_aligned, self.top_k))
        else:
            raise ValueError(f"Unsupported topk_logprobs_dtype={self._topk_lp_dtype!r}")

        self._log_tail = _open_validated("log_tail.fp32", "<f4", (self.num_sequences, t_aligned))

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
        self._is_selfgen: np.ndarray | None = None
        sg_rows = int(self.meta.get("self_gen_rows") or 0)
        sg_seed = self.meta.get("self_gen_seed")
        if sg_rows > 0 and sg_seed is not None:
            mask = np.zeros(self.num_sequences, dtype=np.bool_)
            rng = np.random.default_rng(int(sg_seed))
            destinations = rng.choice(self.num_sequences, min(sg_rows, self.num_sequences), replace=False)
            mask[destinations] = True
            self._is_selfgen = mask
        self._epoch = self.cursor // self.num_sequences
        self._order = self._make_order(self._epoch)

    def __iter__(self) -> "CachedTeacherBatchIterator":
        return self

    def __next__(self) -> CachedTeacherBatch:
        return self.next_batch(self.need_topk)

    def next_batch(self, need_topk: bool = True, device="cpu") -> CachedTeacherBatch:
        return unpack_v3_batch_on_device(self.raw_batch(need_topk), device)

    def raw_batch(self, need_topk: bool = True, *, slot=None):
        indices: list[int] = []
        for _ in range(self.batch_size):
            ep = self.cursor // self.num_sequences
            if ep != self._epoch:
                self._epoch = ep
                self._order = self._make_order(ep)
            indices.append(int(self._order[self.cursor % self.num_sequences]))
            self.cursor += 1

        idx_arr = np.asarray(indices, dtype=np.int64)
        raw = {}

        def read(name, mm):
            if mm is None:
                return
            arr = mm[idx_arr]
            t = torch.from_numpy(arr.astype(arr.dtype.newbyteorder("="), copy=False))
            if slot is not None:
                if name == "tail" and self.schema_version == 3:
                    t = t.half()
                if name not in slot:
                    slot[name] = torch.empty_like(t, pin_memory=True)
                t = slot[name].copy_(t)
            raw[name] = t

        read("ids", self._input_ids)
        if need_topk:
            if self._log_tail is None:
                self._open_topk()
            read("top", self._topk_ids)
            read("low", self._topk_ids_lo)
            read("hi", self._topk_ids_hi)
            read("lp", self._topk_lp)
            read("tail", self._log_tail)
        read("boundary", self._boundary)
        read("scales", self._boundary_scales)
        for i, (q, scales) in self._extra_maps.items():
            read(f"tap_{i}", q)
            read(f"scale_{i}", scales)
        if self._is_selfgen is not None:
            read("is_selfgen", self._is_selfgen)
        return raw, self.meta


TeacherCacheReader = CachedTeacherBatchIterator


def _decode_fp8(bits):
    try:
        return bits.view(torch.float8_e4m3fn).half()
    except (AttributeError, RuntimeError, TypeError):
        exponent = ((bits >> 3) & 15).int()
        mantissa = (bits & 7).float() / 8
        value = torch.ldexp(mantissa + (exponent != 0), exponent.clamp_min(1) - 7)
        return torch.where(bits >= 128, -value, value).masked_fill((bits & 127) == 127, torch.nan).half()


def unpack_v3_batch_on_device(batch, device="cpu") -> CachedTeacherBatch:
    """Copy only wire arrays, then expand on the destination. Also accepts legacy shards."""
    arrays, meta = batch
    raw = {k: t.to(device, non_blocking=True) for k, t in arrays.items()}
    top = raw.get("top")
    if "low" in raw:
        lo, hi = raw["low"], raw["hi"]
        high = torch.stack([hi >> n for n in (0, 2, 4, 6)], -1).flatten(-2)[..., :lo.size(-1)]
        top = ((high.int() & 3) << 16) | lo.int()
    lp = raw.get("lp")
    if lp is not None and lp.dtype == torch.uint8:
        lp = _decode_fp8(lp)

    def boundary(q, scales):
        if scales is None:
            return q.view(torch.bfloat16)
        grouped = q.unflatten(-1, (scales.size(-1), -1))
        return (grouped.float() * scales.float().unsqueeze(-1)).flatten(-2).bfloat16()

    last = boundary(raw["boundary"], raw.get("scales")) if "boundary" in raw else None
    layers = meta.get("tap_layers", ())
    taps = {i: boundary(raw[f"tap_{i}"], raw[f"scale_{i}"]) for i in layers[:-1]}
    if layers:
        taps[layers[-1]] = last
    return CachedTeacherBatch(
        input_ids=raw["ids"].long(), topk_ids=top, topk_logprobs=lp,
        log_tail=raw["tail"].float() if "tail" in raw else None,
        boundary_hiddens=last, tap_hiddens=taps or None,
        is_selfgen=raw.get("is_selfgen"),
        temperature=meta["temperature"], boundary_layer_idx=meta.get("boundary_layer_idx"),
        meta_block_size=meta.get("meta_block_size", 4), vocab_size=meta["vocab_size"],
        hidden_size=meta["hidden_size"], teacher_id=meta.get("teacher_id"))


class AsyncTeacherCachePrefetcher:
    """Two outstanding batches. Rewind speculative reads on close or a phase change."""

    def __init__(self, reader, device, need_topk=None):
        self.reader = reader
        self.device = torch.device(device)
        self.need_topk = reader.need_topk if need_topk is None else need_topk
        self._cursor = reader.cursor
        self._stream = torch.cuda.Stream(device=self.device) if self.device.type == "cuda" else None
        self._free, self._ready = Queue(), Queue()
        for _ in range(2):
            self._free.put(({} if self._stream is not None else None, None))
        self._thread = Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        try:
            while (entry := self._free.get()) is not None:
                slot, done = entry
                if done is not None:
                    done.synchronize()  # No overwrite while DMA still reads this slot.
                raw = self.reader.raw_batch(self.need_topk, slot=slot)
                if self._stream is None:
                    batch = unpack_v3_batch_on_device(raw)
                else:
                    with torch.cuda.stream(self._stream):
                        batch = unpack_v3_batch_on_device(raw, self.device)
                        done = self._stream.record_event()
                self._ready.put((batch, slot, done))
        except BaseException as error:
            self._ready.put(error)

    def __iter__(self):
        return self

    def __next__(self):
        if self._thread is None:
            raise StopIteration
        entry = self._ready.get()
        if isinstance(entry, BaseException):
            self.close()
            raise entry
        batch, slot, done = entry
        if done is not None:
            stream = torch.cuda.current_stream(self.device)
            stream.wait_event(done)
            for value in (*vars(batch).values(), *(batch.tap_hiddens or {}).values()):
                if isinstance(value, torch.Tensor):
                    value.record_stream(stream)
        self._cursor += self.reader.batch_size
        self._free.put((slot, done))
        return batch

    def close(self):
        if self._thread is not None:
            self._free.put(None)
            self._thread.join()
            self._thread = None
            if self._stream is not None:
                self._stream.synchronize()
            self.reader.load_state_dict({"cursor": self._cursor})
            self._ready = Queue()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
