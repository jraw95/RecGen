"""Pre-tokenized int32 memmap corpora & offline top-K + causal-boundary teacher cache."""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class CachedTeacherBatch:
    """One microbatch from an offline teacher cache shard."""

    input_ids: torch.Tensor  # (B, T) int64
    topk_ids: torch.Tensor  # (B, T-1, K) int32
    topk_logprobs: torch.Tensor  # (B, T-1, K) float16
    log_tail: torch.Tensor  # (B, T-1) float32
    boundary_hiddens: torch.Tensor | None = None  # (B, T // meta_B, D) bfloat16/float32
    labels: torch.Tensor | None = None  # optional (B, T) int64 with -100 masks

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
        )


def compute_teacher_topk_and_tail(
    logits: torch.Tensor,
    top_k: int = 64,
    temperature: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute exact FP32 top-K IDs, FP16 log-probs, FP32 log tail mass, and head mass.

    Args:
        logits: (..., V) teacher logits.
        top_k: number of retained classes (clamped to V).
        temperature: positive distillation temperature.
    Returns:
        topk_ids: (..., K) int32
        topk_logprobs_fp16: (..., K) float16
        log_tail_fp32: (...,) float32  (-inf when K == V)
        head_mass_fp32: (...,) float32
    """
    if temperature <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    vocab = logits.shape[-1]
    k = min(int(top_k), vocab)
    if k <= 0:
        raise ValueError(f"top_k must be >= 1, got {top_k}")

    z = logits.float()
    if temperature != 1.0:
        z = z / float(temperature)
    lse = torch.logsumexp(z, dim=-1, keepdim=True)
    log_p = z - lse

    topk_lp, topk_idx = torch.topk(log_p, k=k, dim=-1)
    head_mass = topk_lp.exp().sum(dim=-1).clamp(0.0, 1.0)

    if k < vocab:
        # Exact complement logsumexp over non-top-K indices before FP16 rounding (zero cancellation).
        z_masked = z.clone()
        z_masked.scatter_(-1, topk_idx, float("-inf"))
        lse_tail = torch.logsumexp(z_masked, dim=-1)
        log_tail = lse_tail - lse.squeeze(-1)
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

    mm = np.memmap(tmp_path, dtype=np.int32, mode="w+", shape=(target_seqs, seq_len))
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
            arr = np.asarray(buf[:seq_len], dtype=np.int32)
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
        full = np.memmap(tmp_path, dtype=np.int32, mode="r", shape=(target_seqs, seq_len))
        trimmed = np.memmap(ids_path, dtype=np.int32, mode="w+", shape=(seq_idx, seq_len))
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
) -> dict[str, Any]:
    """Run one batched teacher prepass over a pre-tokenized int32 corpus to create offline KD + boundary targets.

    Writes memmap arrays to `cache_dir`:
      - `input_ids.int32`:        (N, T)
      - `topk_ids.int32`:         (N, T-1, K)
      - `topk_logprobs.fp16`:     (N, T-1, K)
      - `log_tail.fp32`:          (N, T-1)
      - `boundary_hiddens.bf16`:  (N, T // B, D)  (optional, when `boundary_layer_idx` is not None)
      - `cache_meta.json`:        full provenance + teacher residual RMS calibration stats.
    """
    c_dir = Path(corpus_dir)
    out_dir = Path(cache_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    corpus_meta = json.loads((c_dir / "corpus_meta.json").read_text(encoding="utf-8"))
    num_seqs = int(corpus_meta["num_sequences"])
    seq_len = int(corpus_meta["seq_len"])
    t_aligned = seq_len - 1
    dev = torch.device(device)

    src_ids = np.memmap(c_dir / "input_ids.int32", dtype=np.int32, mode="r", shape=(num_seqs, seq_len))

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

    # Copy input_ids reference cleanly into cache_dir so cache_dir is self-contained.
    dst_ids = np.memmap(out_dir / "input_ids.int32", dtype=np.int32, mode="w+", shape=(num_seqs, seq_len))
    dst_ids[:] = src_ids[:]
    dst_ids.flush()

    topk_ids_mm = np.memmap(
        out_dir / "topk_ids.int32", dtype=np.int32, mode="w+", shape=(num_seqs, t_aligned, k_eff)
    )
    topk_lp_mm = np.memmap(
        out_dir / "topk_logprobs.fp16", dtype=np.float16, mode="w+", shape=(num_seqs, t_aligned, k_eff)
    )
    log_tail_mm = np.memmap(
        out_dir / "log_tail.fp32", dtype=np.float32, mode="w+", shape=(num_seqs, t_aligned)
    )

    save_boundary = boundary_layer_idx is not None and num_blocks > 0
    boundary_mm = (
        np.memmap(
            out_dir / "boundary_hiddens.bf16",
            dtype=np.uint16,
            mode="w+",
            shape=(num_seqs, num_blocks, hidden_size),
        )
        if save_boundary
        else None
    )

    captured_boundary: list[torch.Tensor] = []
    hook_handle = None
    if save_boundary:
        assert boundary_layer_idx is not None
        if not (0 <= boundary_layer_idx < len(layers)):
            raise ValueError(
                f"boundary_layer_idx={boundary_layer_idx} out of range for {len(layers)} teacher layers"
            )

        def _boundary_hook(_mod, _inp, output):
            h = output[0] if isinstance(output, tuple) else output
            # Slice ONLY causal block endpoints n = (g+1)*B - 1 immediately to keep hook memory tiny!
            end_indices = torch.arange(
                meta_block_size - 1,
                num_blocks * meta_block_size,
                meta_block_size,
                device=h.device,
            )
            captured_boundary.append(h.index_select(1, end_indices).detach())

        hook_handle = layers[boundary_layer_idx].register_forward_hook(_boundary_hook)

    teacher.eval()
    t0 = time.perf_counter()
    head_mass_samples: list[np.ndarray] = []
    embed_rms_samples: list[float] = []
    boundary_rms_samples: list[np.ndarray] = []

    try:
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
                out = teacher(batch_ids, use_cache=False, return_hidden_states=True)
                final_h = out["hidden_states"][:, :-1, :]  # (bsz, T-1, D)
            else:
                out = inner(input_ids=batch_ids, use_cache=False, output_hidden_states=False, return_dict=True)
                final_h = out.last_hidden_state[:, :-1, :]  # (bsz, T-1, D)

            if save_boundary and boundary_mm is not None:
                assert len(captured_boundary) == 1, "Boundary hook did not fire exactly once"
                b_h = captured_boundary[0]  # (bsz, num_blocks, D)
                if len(boundary_rms_samples) < 32:
                    b_rms = b_h.float().pow(2).mean(dim=-1).sqrt().cpu().numpy().reshape(-1)
                    boundary_rms_samples.append(b_rms)
                b_bf16_u16 = b_h.to(torch.bfloat16).contiguous().cpu().view(torch.uint16).numpy()
                boundary_mm[start:end] = b_bf16_u16

            # Tiled projection through teacher lm_head so (bsz, T-1, V) is never allocated at once.
            flat_h = final_h.reshape(bsz * t_aligned, hidden_size)
            n_toks = flat_h.shape[0]
            out_ids = np.empty((n_toks, k_eff), dtype=np.int32)
            out_lp = np.empty((n_toks, k_eff), dtype=np.float16)
            out_tail = np.empty((n_toks,), dtype=np.float32)

            for ts in range(0, n_toks, logit_tile_size):
                te = min(n_toks, ts + logit_tile_size)
                h_t = flat_h[ts:te]
                if h_t.dtype != lm_head.weight.dtype:
                    h_t = h_t.to(lm_head.weight.dtype)
                z_t = F.linear(h_t, lm_head.weight)
                tk_i, tk_lp, lt, hm = compute_teacher_topk_and_tail(
                    z_t, top_k=k_eff, temperature=temperature
                )
                out_ids[ts:te] = tk_i.cpu().numpy()
                out_lp[ts:te] = tk_lp.cpu().numpy()
                out_tail[ts:te] = lt.cpu().numpy()
                if len(head_mass_samples) < 64:
                    head_mass_samples.append(hm.cpu().numpy())

            topk_ids_mm[start:end] = out_ids.reshape(bsz, t_aligned, k_eff)
            topk_lp_mm[start:end] = out_lp.reshape(bsz, t_aligned, k_eff)
            log_tail_mm[start:end] = out_tail.reshape(bsz, t_aligned)

            if log_every > 0 and ((b_idx + 1) % log_every == 0 or (b_idx + 1) == n_batches):
                dt = max(time.perf_counter() - t0, 1e-6)
                tok_done = end * seq_len
                print(
                    f"[teacher-cache] {end}/{num_seqs} seqs ({tok_done/1e6:.2f}M tok) | "
                    f"{tok_done/dt:.0f} tok/s | {dt:.1f}s",
                    flush=True,
                )
    finally:
        if hook_handle is not None:
            hook_handle.remove()

    topk_ids_mm.flush()
    topk_lp_mm.flush()
    log_tail_mm.flush()
    if boundary_mm is not None:
        boundary_mm.flush()

    hm_all = np.concatenate(head_mass_samples) if head_mass_samples else np.array([1.0], dtype=np.float32)
    b_rms_all = np.concatenate(boundary_rms_samples) if boundary_rms_samples else np.array([], dtype=np.float32)
    elapsed = time.perf_counter() - t0

    meta: dict[str, Any] = {
        "schema_version": 1,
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
        "head_mass_median": float(np.median(hm_all)),
        "head_mass_p10": float(np.percentile(hm_all, 10)),
        "embed_rms_median": float(np.median(embed_rms_samples)) if embed_rms_samples else None,
        "boundary_rms_median": float(np.median(b_rms_all)) if b_rms_all.size > 0 else None,
        "boundary_rms_p10": float(np.percentile(b_rms_all, 10)) if b_rms_all.size > 0 else None,
        "boundary_rms_p90": float(np.percentile(b_rms_all, 90)) if b_rms_all.size > 0 else None,
        "build_wall_seconds": round(elapsed, 2),
        "build_tok_per_s": round((num_seqs * seq_len) / max(elapsed, 1e-6), 1),
    }
    (out_dir / "cache_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


class CachedTeacherBatchIterator:
    """Resumable batch iterator over an offline memmap teacher cache shard."""

    def __init__(
        self,
        cache_dir: str | Path,
        batch_size: int = 4,
        shuffle: bool = True,
        seed: int = 42,
        start_cursor: int = 0,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.meta = json.loads((self.cache_dir / "cache_meta.json").read_text(encoding="utf-8"))
        self.num_sequences = int(self.meta["num_sequences"])
        self.seq_len = int(self.meta["seq_len"])
        self.top_k = int(self.meta["top_k"])
        self.hidden_size = int(self.meta["hidden_size"])
        self.num_blocks = int(self.meta.get("num_blocks", 0))
        self.has_boundary = bool(self.meta.get("has_boundary_hiddens", False))
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self.cursor = int(start_cursor)

        if self.batch_size <= 0 or self.batch_size > self.num_sequences:
            raise ValueError(
                f"batch_size ({self.batch_size}) must be in [1, num_sequences={self.num_sequences}]"
            )

        t_aligned = self.seq_len - 1
        self._input_ids = np.memmap(
            self.cache_dir / "input_ids.int32", dtype=np.int32, mode="r", shape=(self.num_sequences, self.seq_len)
        )
        self._topk_ids = np.memmap(
            self.cache_dir / "topk_ids.int32", dtype=np.int32, mode="r", shape=(self.num_sequences, t_aligned, self.top_k)
        )
        self._topk_lp = np.memmap(
            self.cache_dir / "topk_logprobs.fp16", dtype=np.float16, mode="r", shape=(self.num_sequences, t_aligned, self.top_k)
        )
        self._log_tail = np.memmap(
            self.cache_dir / "log_tail.fp32", dtype=np.float32, mode="r", shape=(self.num_sequences, t_aligned)
        )
        self._boundary = (
            np.memmap(
                self.cache_dir / "boundary_hiddens.bf16",
                dtype=np.uint16,
                mode="r",
                shape=(self.num_sequences, self.num_blocks, self.hidden_size),
            )
            if self.has_boundary
            else None
        )
        self._epoch = self.cursor // self.num_sequences
        self._order = self._make_order(self._epoch)

    def _make_order(self, epoch: int) -> np.ndarray:
        idx = np.arange(self.num_sequences, dtype=np.int64)
        if self.shuffle:
            rng = np.random.default_rng(self.seed + epoch * 1009)
            rng.shuffle(idx)
        return idx

    def state_dict(self) -> dict[str, int]:
        return {"cursor": self.cursor, "seed": self.seed}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.cursor = int(state.get("cursor", 0))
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
        input_ids = torch.from_numpy(np.array(self._input_ids[idx_arr], dtype=np.int64))
        topk_ids = torch.from_numpy(np.array(self._topk_ids[idx_arr], dtype=np.int32))
        topk_lp = torch.from_numpy(np.array(self._topk_lp[idx_arr], dtype=np.float16))
        log_tail = torch.from_numpy(np.array(self._log_tail[idx_arr], dtype=np.float32))

        boundary = None
        if self._boundary is not None:
            b_u16 = torch.from_numpy(np.array(self._boundary[idx_arr], dtype=np.uint16))
            boundary = b_u16.view(torch.bfloat16)

        return CachedTeacherBatch(
            input_ids=input_ids,
            topk_ids=topk_ids,
            topk_logprobs=topk_lp,
            log_tail=log_tail,
            boundary_hiddens=boundary,
        )
