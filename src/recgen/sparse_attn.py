"""Opt-in inference-only symmetric int4 KV storage and Quest page routing."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


class QuantizedSparseLayerKVCache:
    """Grouped signed int4 (two nibbles per byte), fp16 scales and key AABBs.

    Shapes are (batch, KV heads, tokens, head dimension). Only selected
    positions are unpacked. Page summaries use the incoming key dtype.
    """
    window_size = None

    def __init__(self, page_size: int = 16, group_size: int = 16, top_k: int = 512):
        if page_size < 1 or group_size < 1 or top_k < 1:
            raise ValueError("page_size, group_size and top_k must be positive")
        self.page_size, self.group_size, self.top_k = page_size, group_size, top_k
        self.reset()

    def reset(self):
        self.seq_len = self.capacity = 0
        self.k_packed = self.v_packed = self.k_scale = self.v_scale = None
        self.k_min = self.k_max = None

    @property
    def cached_len(self):
        return self.seq_len

    def _pack(self, x):
        dim = x.size(-1)
        g = min(self.group_size, dim)
        groups = F.pad(x.float(), (0, -dim % g)).unflatten(-1, (-1, g))
        scale = (groups.abs().amax(-1) / 7).clamp_min(2**-24).half()
        codes = (groups / scale.unsqueeze(-1)).round().clamp_(-7, 7).flatten(-2)[..., :dim]
        codes = F.pad(codes.to(torch.uint8), (0, dim % 2))
        return (codes[..., ::2] & 15) | (codes[..., 1::2] << 4), scale

    def _unpack(self, codes, scales):
        values = torch.stack((codes & 15, codes >> 4), -1).flatten(-2)[..., :self.dim]
        signed = ((values ^ 8).to(torch.int8) - 8)
        return (signed * scales.float().repeat_interleave(self.group_size, -1)[..., :self.dim]).to(self.k_min.dtype)

    @torch.no_grad()
    def update(self, k, v):
        if k.ndim != 4 or k.shape != v.shape or k.device != v.device or k.dtype != v.dtype:
            raise ValueError("expected matching 4-D K and V")
        if not k.is_floating_point() or not k.size(2) or not k.size(3):
            raise ValueError("expected non-empty floating point K and V")
        if self.capacity and (k.shape[:2] != self.k_min.shape[:2] or k.size(-1) != self.dim
                              or k.dtype != self.k_min.dtype or k.device != self.k_min.device):
            raise ValueError("KV geometry or dtype changed")
        self.dim = k.size(-1)
        kp, ks = self._pack(k)
        vp, vs = self._pack(v)
        start, end = self.seq_len, self.seq_len + k.size(2)
        p = self.page_size
        data = dict(k_packed=kp, v_packed=vp, k_scale=ks, v_scale=vs)
        if end > self.capacity:
            self.capacity = max(2 * self.capacity, math.ceil(end / p) * p)
            for name, src in dict(**data, k_min=k, k_max=k).items():
                old = getattr(self, name)
                length = self.capacity if name in data else self.capacity // p
                with torch.inference_mode(False):
                    buf = src.new_empty((*src.shape[:2], length, src.size(-1)))
                if old is not None:
                    buf[:, :, :old.size(2)].copy_(old)
                setattr(self, name, buf)
        for name, src in data.items():
            getattr(self, name)[:, :, start:end].copy_(src)
        # Update the partial page at the boundary, then reduce whole new
        # pages in parallel. Padding duplicates a real key for exact bounds.
        first = min(p - start % p, k.size(2)) if start % p else 0
        if first:
            page = start // p
            lo, hi = k[:, :, :first].aminmax(dim=2)
            self.k_min[:, :, page] = torch.minimum(self.k_min[:, :, page], lo)
            self.k_max[:, :, page] = torch.maximum(self.k_max[:, :, page], hi)
        if first < k.size(2):
            tail = k[:, :, first:]
            if end % p:
                tail = torch.cat((tail, tail[:, :, -1:].expand(-1, -1, p - end % p, -1)), 2)
            pages = slice((start + first) // p, math.ceil(end / p))
            lo, hi = tail.unflatten(2, (-1, p)).aminmax(dim=3)
            self.k_min[:, :, pages], self.k_max[:, :, pages] = lo, hi
        self.seq_len = end

    def nbytes(self):
        if not self.seq_len:
            return 0
        tokens = (self.k_packed, self.v_packed, self.k_scale, self.v_scale)
        return (sum(t[:, :, :self.seq_len].nbytes for t in tokens)
                + 2 * self.k_min[:, :, :math.ceil(self.seq_len / self.page_size)].nbytes)

    def allocated_nbytes(self):
        return sum(t.nbytes for t in (self.k_packed, self.v_packed, self.k_scale,
                                      self.v_scale, self.k_min, self.k_max) if t is not None)


@torch.no_grad()
def quest_topk_sparse_attention(
    q: torch.Tensor, cache: QuantizedSparseLayerKVCache, top_k: int | None = None,
    *, return_indices: bool = False,
):
    """Causal GQA over the highest-bound pages; top_k is a latent-token budget.

    The queries correspond to the final Q cached positions. Round the budget
    up to whole pages, always keeping the current page. No partially visible
    page can affect the ranking of earlier pages. Invalid slots return -1.
    """
    budget = cache.top_k if top_k is None else top_k
    b, heads, length, dim = q.shape
    if budget < 1 or not 0 < length <= cache.seq_len or dim != cache.dim:
        raise ValueError("invalid budget or query geometry")
    kv_heads = cache.k_min.size(1)
    if heads % kv_heads or b != cache.k_min.size(0):
        raise ValueError("incompatible batch or head count")
    g = heads // kv_heads
    p = cache.page_size
    pages = math.ceil(cache.seq_len / p)
    count = min(pages, math.ceil(budget / p))
    device = q.device
    batch = torch.arange(b, device=device)[:, None, None, None]
    head = (torch.arange(heads, device=device) // g)[None, :, None, None]
    page_ids = torch.arange(pages, device=device)
    offsets = torch.arange(p, device=device)
    outputs, indices = [], []
    # Bound temporary expanded GQA storage; never unpack the entire history.
    step = max(1, min(64, (1 << 22) // (b * heads * max(pages, count * p * dim))))
    lo = cache.k_min[:, :, :pages].float().transpose(-1, -2)
    hi = cache.k_max[:, :, :pages].float().transpose(-1, -2)
    for start in range(0, length, step):
        query = q[:, :, start:start+step]
        n = query.size(2)
        pos = torch.arange(n, device=device) + cache.seq_len - length + start
        grouped = query.float().reshape(b, kv_heads, g * n, dim)
        bounds = (grouped.clamp_min(0) @ hi + grouped.clamp_max(0) @ lo).view(b, heads, n, pages)
        current = pos[:, None] // p
        bounds.masked_fill_(page_ids > current, -torch.inf)
        bounds.masked_fill_(page_ids == current, torch.inf)
        selected = bounds.topk(count, dim=-1).indices
        ids = (selected[..., None] * p + offsets).flatten(-2)
        valid = ids <= pos[:, None]
        gather = (batch, head, ids.masked_fill(~valid, 0))
        keys = cache._unpack(cache.k_packed[gather], cache.k_scale[gather])
        values = cache._unpack(cache.v_packed[gather], cache.v_scale[gather])
        scores = (query.float().unsqueeze(-2) * keys.float()).sum(-1) / math.sqrt(dim)
        probs = scores.masked_fill_(~valid, -torch.inf).softmax(-1)
        outputs.append((probs.unsqueeze(-1) * values).sum(-2).to(q.dtype))
        if return_indices:
            indices.append(ids.masked_fill(~valid, -1))
    output = torch.cat(outputs, dim=2)
    return (output, torch.cat(indices, dim=2)) if return_indices else output
