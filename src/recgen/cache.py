"""KV-cache management and exact byte-level accounting for RecGen."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import torch

from recgen.config import TransformerBlockConfig


def _unique_tensors_nbytes(obj: Any) -> int:
    """Count logical bytes across tensors in an HF cache object without double-counting aliases."""
    seen_ids: set[int] = set()
    seen_views: set[tuple[int, int, tuple[int, ...], torch.dtype]] = set()
    total = 0

    def _visit(x: Any) -> None:
        nonlocal total
        if x is None:
            return
        if isinstance(x, torch.Tensor):
            oid = id(x)
            if oid in seen_ids:
                return
            seen_ids.add(oid)
            try:
                key = (int(x.data_ptr()), int(x.numel()), tuple(x.shape), x.dtype)
                if key in seen_views:
                    return
                seen_views.add(key)
            except RuntimeError:
                pass
            total += int(x.numel() * x.element_size())
            return
        if isinstance(x, (list, tuple)):
            for item in x:
                _visit(item)
            return
        if isinstance(x, dict):
            for item in x.values():
                _visit(item)
            return
        for attr in (
            "layers",
            "keys",
            "values",
            "key_cache",
            "value_cache",
            "conv_states",
            "recurrent_states",
            "ssm_states",
            "mamba_states",
        ):
            if hasattr(x, attr):
                _visit(getattr(x, attr))

    _visit(obj)
    return total


@dataclass
class LayerKVCache:
    """Key-Value cache for a single causal attention layer.

    Uses a geometrically grown static buffer during inference (`not torch.is_grad_enabled()`)
    to eliminate O(T) `torch.cat` full-history copies per decode step, while using functional
    `torch.cat` whenever autograd is enabled so frozen-KV / trainable-Q backward never hits
    in-place version errors.

    Active slice shapes:
      k, v: (batch, num_kv_heads, seq_len, head_dim)
    """

    k: torch.Tensor | None = None
    v: torch.Tensor | None = None
    window_size: int | None = None
    _total_seen: int = field(default=0, init=False)
    _k_buf: torch.Tensor | None = field(default=None, init=False, repr=False)
    _v_buf: torch.Tensor | None = field(default=None, init=False, repr=False)
    _len: int = field(default=0, init=False)
    _mode: Literal["empty", "functional", "static"] = field(default="empty", init=False)

    def __post_init__(self) -> None:
        if self.window_size is not None and (type(self.window_size) is not int or self.window_size < 1):
            raise ValueError("window_size must be a positive integer")
        if (self.k is None) != (self.v is None):
            raise ValueError("LayerKVCache requires both k and v to be None or both Tensors.")
        if self.k is not None and self.v is not None:
            self._validate_pair(self.k, self.v)
            self._total_seen = int(self.k.shape[2])
            if self.window_size is not None and self._total_seen > self.window_size:
                self.k = self.k[:, :, -self.window_size:].clone()
                self.v = self.v[:, :, -self.window_size:].clone()
            self._len = int(self.k.shape[2])
            self._mode = "functional"

    @staticmethod
    def _validate_pair(new_k: torch.Tensor, new_v: torch.Tensor) -> None:
        if new_k.ndim != 4 or new_v.ndim != 4:
            raise ValueError(
                f"KV tensors must be 4D (batch, kv_heads, seq_len, head_dim), "
                f"got k={tuple(new_k.shape)}, v={tuple(new_v.shape)}"
            )
        if new_k.shape != new_v.shape:
            raise ValueError(f"K and V shapes must match: k={tuple(new_k.shape)} vs v={tuple(new_v.shape)}")
        if new_k.dtype != new_v.dtype or new_k.device != new_v.device:
            raise ValueError(
                f"K and V dtype/device must match: k={new_k.dtype}/{new_k.device} vs v={new_v.dtype}/{new_v.device}"
            )

    def _validate_against_existing(self, new_k: torch.Tensor) -> None:
        if self._len <= 0 or self.k is None:
            return
        ref = self.k
        if (
            ref.shape[0] != new_k.shape[0]
            or ref.shape[1] != new_k.shape[1]
            or ref.shape[3] != new_k.shape[3]
            or ref.dtype != new_k.dtype
            or ref.device != new_k.device
        ):
            raise ValueError(
                f"KV cache shape/dtype/device mismatch: existing={tuple(ref.shape)}/{ref.dtype}/{ref.device} "
                f"vs new={tuple(new_k.shape)}/{new_k.dtype}/{new_k.device}"
            )

    @property
    def seq_len(self) -> int:
        return self._total_seen

    @property
    def cached_len(self) -> int:
        return self._len

    def update(self, new_k: torch.Tensor, new_v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        self._validate_pair(new_k, new_v)
        self._validate_against_existing(new_k)
        s = int(new_k.shape[2])

        use_functional = torch.is_grad_enabled() or new_k.requires_grad or new_v.requires_grad
        self._total_seen += s
        if self.window_size is not None and self._len + s > self.window_size:
            # Materialize only the retained suffix. A slice of a long prefill would
            # otherwise pin the entire input storage, even with cached_len == W.
            keep = max(0, self.window_size - s)
            if keep:
                new_k = torch.cat((self.k[:, :, -keep:], new_k), dim=2)
                new_v = torch.cat((self.v[:, :, -keep:], new_v), dim=2)
            else:
                new_k = new_k[:, :, -self.window_size:]
                new_v = new_v[:, :, -self.window_size:]
                if use_functional:
                    new_k, new_v = new_k.clone(), new_v.clone()
            self._len = 0
            s = new_k.shape[2]
        if use_functional:
            # Autograd-safe functional path (also covers trainable Q with frozen K/V).
            if self.k is None or self._len == 0:
                self.k = new_k
                self.v = new_v
            else:
                assert self.v is not None
                # Detach static backing references so returning to static mode later never resurrects stale buffers.
                self.k = torch.cat([self.k, new_k], dim=2)
                self.v = torch.cat([self.v, new_v], dim=2)
            self._k_buf = None
            self._v_buf = None
            self._len = int(self.k.shape[2])
            self._mode = "functional"
            return self.k, self.v

        # Zero-copy slice-assigned inference buffer path.
        # Construct and mutate backing buffers under inference_mode(False) so crossing
        # torch.inference_mode() <-> torch.no_grad() boundaries never fails on immutable tensors.
        needed = self._len + s
        with torch.inference_mode(False), torch.no_grad():
            need_alloc = self._k_buf is None or self._k_buf.shape[2] < needed
            if need_alloc:
                bsz, n_kv, _, head_dim = new_k.shape
                old_cap = 0 if self._k_buf is None else int(self._k_buf.shape[2])
                new_cap = max(needed, old_cap * 2, s + 64 if s >= 16 else s + 8)
                if self.window_size is not None:
                    new_cap = min(new_cap, self.window_size)
                new_k_buf = torch.empty(
                    (bsz, n_kv, new_cap, head_dim), dtype=new_k.dtype, device=new_k.device
                )
                new_v_buf = torch.empty(
                    (bsz, n_kv, new_cap, head_dim), dtype=new_v.dtype, device=new_v.device
                )
                if self._len > 0:
                    if self._k_buf is not None and self._v_buf is not None:
                        new_k_buf[:, :, : self._len, :].copy_(self._k_buf[:, :, : self._len, :])
                        new_v_buf[:, :, : self._len, :].copy_(self._v_buf[:, :, : self._len, :])
                    elif self.k is not None and self.v is not None:
                        # Seed static storage from previous functional history.
                        new_k_buf[:, :, : self._len, :].copy_(self.k.detach())
                        new_v_buf[:, :, : self._len, :].copy_(self.v.detach())
                self._k_buf = new_k_buf
                self._v_buf = new_v_buf

            assert self._k_buf is not None and self._v_buf is not None
            self._k_buf[:, :, self._len : needed, :].copy_(new_k.detach())
            self._v_buf[:, :, self._len : needed, :].copy_(new_v.detach())
            self._len = needed
            self.k = self._k_buf[:, :, :needed, :]
            self.v = self._v_buf[:, :, :needed, :]
            self._mode = "static"
        return self.k, self.v

    def nbytes(self) -> int:
        if self.k is None or self.v is None:
            return 0
        return int(self.k.numel() * self.k.element_size() + self.v.numel() * self.v.element_size())

    def allocated_nbytes(self) -> int:
        if self._k_buf is not None and self._v_buf is not None:
            return int(
                self._k_buf.numel() * self._k_buf.element_size()
                + self._v_buf.numel() * self._v_buf.element_size()
            )
        return self.nbytes()

    def _validate_truncate(self, new_len: int) -> None:
        if not 0 <= new_len <= self.seq_len:
            raise ValueError(f"Cannot truncate cache of length {self.seq_len} to {new_len}")
        if 0 < new_len < self.seq_len and self.cached_len < self.seq_len:
            raise ValueError("Cannot roll back a sliding window after its previous keys were evicted")

    def truncate(self, new_len: int) -> None:
        self._validate_truncate(new_len)
        if new_len == self.seq_len:
            return
        if new_len == 0:
            self.reset()
            return
        self.k = self.k[:, :, :new_len]
        self.v = self.v[:, :, :new_len]
        self._len = self._total_seen = new_len

    def reset(self) -> None:
        self.k = None
        self.v = None
        self._k_buf = None
        self._v_buf = None
        self._len = 0
        self._total_seen = 0
        self._mode = "empty"


@dataclass
class StackKVCache:
    """KV cache for a multi-layer causal Transformer stack."""

    layers: list[LayerKVCache]

    @classmethod
    def empty(cls, num_layers: int) -> "StackKVCache":
        return cls(layers=[LayerKVCache() for _ in range(num_layers)])

    @classmethod
    def empty_from_config(cls, cfg: TransformerBlockConfig) -> "StackKVCache":
        return cls([LayerKVCache(window_size=cfg.window_for_layer(i)) for i in range(cfg.num_layers)])

    def truncate(self, new_len: int) -> None:
        for layer in self.layers:
            layer._validate_truncate(new_len)
        for layer in self.layers:
            layer.truncate(new_len)

    @property
    def seq_len(self) -> int:
        return self.layers[0].seq_len if self.layers else 0

    def nbytes(self) -> int:
        return sum(layer.nbytes() for layer in self.layers)

    def allocated_nbytes(self) -> int:
        return sum(layer.allocated_nbytes() for layer in self.layers)

    def reset(self) -> None:
        for layer in self.layers:
            layer.reset()


@dataclass
class HFHybridCacheAdapter:
    """RecGen cache protocol adapter wrapping a Hugging Face hybrid/SSM+Attention cache.

    Starts with `inner=None` (so HF creates its native hybrid/dynamic cache on the first call),
    stores the returned HF cache object, and implements RecGen's `seq_len`, `nbytes()`, and
    `reset()` contract including recurrent/conv states.
    """

    inner: Any = None
    _seq_len: int = 0

    @property
    def seq_len(self) -> int:
        if self.inner is not None and hasattr(self.inner, "get_seq_length"):
            try:
                val = self.inner.get_seq_length()
                if val is not None:
                    return int(val)
            except Exception:
                pass
        return self._seq_len

    def update_from_hf(self, hf_cache: Any, added_tokens: int) -> None:
        self.inner = hf_cache
        self._seq_len += int(added_tokens)

    def nbytes(self) -> int:
        return _unique_tensors_nbytes(self.inner)

    def allocated_nbytes(self) -> int:
        return self.nbytes()

    def reset(self) -> None:
        self.inner = None
        self._seq_len = 0


EncoderCacheType = StackKVCache | HFHybridCacheAdapter | None


@dataclass
class RecGenKVCache:
    """Hierarchical KV-cache manager for RecGen (HierGen & RecGen).

    In RecGen mode:
      - `encoder_caches[0 .. L-2]` are explicitly discarded (None -> 0 bytes) immediately after
        prompt prefill.
      - Only `encoder_caches[L-1]` (top-level coarsest stream KV^(L)) persists and grows at
        rate O(T / B).
      - All top-down decoder caches are chunk-local, bounded by R_l + C_l - 1, and reset after
        each chunk (`active_local_bytes` tracks current active bytes, `peak_local_bytes` tracks
        high-water mark across chunks).
    """

    num_levels: int
    mode: Literal["recgen", "hiergen"] = "recgen"
    encoder_caches: list[EncoderCacheType] = field(default_factory=list)
    active_local_bytes: int = 0
    peak_local_bytes: int = 0
    peak_global_bytes: int = 0
    peak_simultaneous_bytes: int = 0

    @classmethod
    def create(
        cls,
        encoder_layer_counts: tuple[int, ...],
        mode: Literal["recgen", "hiergen"] = "recgen",
        encoder_caches: list[EncoderCacheType] | None = None,
    ) -> "RecGenKVCache":
        if encoder_caches is not None:
            caches: list[EncoderCacheType] = list(encoder_caches)
        else:
            caches = [StackKVCache.empty(n_layers) for n_layers in encoder_layer_counts]
        return cls(num_levels=len(caches), mode=mode, encoder_caches=caches)

    def discard_lower_encoder_caches(self) -> None:
        """Enforce RecGen invariant: discard encoder KV caches at levels 1..L-1."""
        for lvl_idx in range(self.num_levels - 1):
            if self.encoder_caches[lvl_idx] is not None:
                self.encoder_caches[lvl_idx].reset()
            self.encoder_caches[lvl_idx] = None
        self.update_peaks()

    def record_local_bytes(self, local_bytes: int) -> None:
        self.active_local_bytes = int(local_bytes)
        if self.active_local_bytes > self.peak_local_bytes:
            self.peak_local_bytes = self.active_local_bytes
        sim = self.global_kv_bytes() + self.active_local_bytes
        if sim > self.peak_simultaneous_bytes:
            self.peak_simultaneous_bytes = sim

    def clear_local_bytes(self) -> None:
        self.active_local_bytes = 0

    def update_peaks(self) -> None:
        gb = self.global_kv_bytes()
        if gb > self.peak_global_bytes:
            self.peak_global_bytes = gb
        sim = gb + self.active_local_bytes
        if sim > self.peak_simultaneous_bytes:
            self.peak_simultaneous_bytes = sim

    def encoder_level_bytes(self, level_idx_0based: int) -> int:
        cache = self.encoder_caches[level_idx_0based]
        return 0 if cache is None else cache.nbytes()

    def global_kv_bytes(self) -> int:
        return sum(0 if c is None else c.nbytes() for c in self.encoder_caches)

    def global_allocated_bytes(self) -> int:
        return sum(0 if c is None else c.allocated_nbytes() for c in self.encoder_caches)

    def top_level_seq_len(self) -> int:
        top = self.encoder_caches[-1]
        return 0 if top is None else top.seq_len

    def total_kv_bytes(self) -> int:
        return self.global_kv_bytes() + self.active_local_bytes

    def peak_total_kv_bytes(self) -> int:
        return self.peak_simultaneous_bytes

    def bytes_per_token(self, total_tokens: int) -> float:
        if total_tokens <= 0:
            return 0.0
        return self.total_kv_bytes() / float(total_tokens)

    def summary(self, total_tokens: int) -> dict[str, float | int | str]:
        return {
            "mode": self.mode,
            "total_tokens": total_tokens,
            "top_level_units": self.top_level_seq_len(),
            "global_kv_bytes": self.global_kv_bytes(),
            "global_allocated_bytes": self.global_allocated_bytes(),
            "lower_encoder_kv_bytes": sum(
                self.encoder_level_bytes(i) for i in range(self.num_levels - 1)
            ),
            "active_local_kv_bytes": self.active_local_bytes,
            "peak_local_kv_bytes": self.peak_local_bytes,
            "peak_total_kv_bytes": self.peak_total_kv_bytes(),
            "peak_simultaneous_kv_bytes": self.peak_simultaneous_bytes,
            "global_bytes_per_token": self.global_kv_bytes() / max(total_tokens, 1),
        }
