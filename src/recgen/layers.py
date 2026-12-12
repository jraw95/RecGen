"""Core neural network building blocks for RecGen (arXiv:2512.20687)."""

from __future__ import annotations

import math
from importlib import import_module
from functools import lru_cache
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from recgen.cache import LayerKVCache, StackKVCache
from recgen.config import LoRAConfig, TransformerBlockConfig
from recgen.sparse_attn import QuantizedSparseLayerKVCache, quest_topk_sparse_attention


_FUSED_KERNELS = False


@lru_cache(None)
def _liger_op(name: str):
    symbol = {"rms_norm": "LigerRMSNormFunction", "swiglu": "LigerSiLUMulFunction",
              "rope": "LigerRopeFunction"}[name]
    try:
        return getattr(import_module(f"liger_kernel.ops.{name}"), symbol)
    except (ImportError, AttributeError, OSError):
        return None


def set_fused_kernels(enabled: bool) -> None:
    """Process-wide opt-in. CPU forwards never import Triton."""
    global _FUSED_KERNELS
    _FUSED_KERNELS = enabled


def get_fused_kernel_status() -> dict[str, bool]:
    return {"enabled": _FUSED_KERNELS, **{
        name: torch.cuda.is_available() and _liger_op(name) is not None
        for name in ("rms_norm", "swiglu", "rope")
    }}


def _load_window_flash():
    for package in ("flash_attn_interface", "flash_attn"):
        try:
            return import_module(package).flash_attn_func
        except (ImportError, OSError, AttributeError):
            continue
    return None


_WINDOW_FLASH = _load_window_flash()


def _window_flash():
    return _WINDOW_FLASH


def _window_attention(q, k, v, window):
    flash = _window_flash()
    if flash is not None:
        try:
            out = flash(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                        causal=True, window_size=(window - 1, 0))
            return out.transpose(1, 2)
        except (TypeError, RuntimeError, AssertionError, ValueError) as exc:
            if isinstance(exc, torch.OutOfMemoryError):
                raise
    return None


@lru_cache(maxsize=8)
def _is_hopper_cuda(device_index: int) -> bool:
    if getattr(torch.version, "hip", None) is not None or not torch.cuda.is_available():
        return False
    return torch.cuda.get_device_capability(device_index)[0] >= 9


@lru_cache(maxsize=1)
def _scaled_mm_supports_fast_accum() -> bool:
    if not hasattr(torch, "_scaled_mm"):
        return False
    try:
        from inspect import signature
        return "use_fast_accum" in signature(torch._scaled_mm).parameters
    except (TypeError, ValueError):
        return True


def _scaled_mm_call(a: torch.Tensor, b: torch.Tensor, scale_a: torch.Tensor, scale_b: torch.Tensor, out_dtype: torch.dtype):
    if _scaled_mm_supports_fast_accum():
        try:
            result = torch._scaled_mm(
                a, b, scale_a=scale_a, scale_b=scale_b, out_dtype=out_dtype, use_fast_accum=True
            )
            return result[0] if isinstance(result, tuple) else result
        except TypeError:
            pass
    result = torch._scaled_mm(a, b, scale_a=scale_a, scale_b=scale_b, out_dtype=out_dtype)
    return result[0] if isinstance(result, tuple) else result


@lru_cache(maxsize=8)
def _supports_rowwise_scaled_mm(device_index: int) -> bool:
    """Probe once on CUDA SM90+ whether torch._scaled_mm supports rowwise (M, 1) x (1, N) scales."""
    if not _is_hopper_cuda(device_index) or not hasattr(torch, "_scaled_mm"):
        return False
    try:
        dev = torch.device("cuda", device_index)
        a = torch.zeros((16, 16), device=dev, dtype=torch.float8_e4m3fn)
        b = torch.zeros((16, 16), device=dev, dtype=torch.float8_e4m3fn).t()
        sa = torch.ones((16, 1), device=dev, dtype=torch.float32)
        sb = torch.ones((1, 16), device=dev, dtype=torch.float32)
        _scaled_mm_call(a, b, sa, sb, torch.bfloat16)
        return True
    except (TypeError, RuntimeError):
        return False


@lru_cache(maxsize=32)
def _ones_row_scale(width: int, device_type: str, device_index: int | None) -> torch.Tensor:
    dev = torch.device(device_type, device_index) if device_index is not None else torch.device(device_type)
    return torch.ones((1, width), device=dev, dtype=torch.float32)


def _quantize_fp8_tensorwise(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    scale = x.detach().abs().amax().float().clamp_min(1e-12) / 448.0
    return (x.float() / scale).clamp_(-448.0, 448.0).to(torch.float8_e4m3fn), scale


def _quantize_fp8_rowwise(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    scale = x.detach().abs().amax(dim=-1, keepdim=True).float().clamp_min(1e-12) / 448.0
    return (x.float() / scale).clamp_(-448.0, 448.0).to(torch.float8_e4m3fn), scale


def _quantize_fp8(x: torch.Tensor, rowwise: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    return _quantize_fp8_rowwise(x) if rowwise else _quantize_fp8_tensorwise(x)


def _can_use_scaled_mm(flat: torch.Tensor, rows: int, cols: int) -> bool:
    if not flat.is_cuda or not hasattr(torch, "_scaled_mm"):
        return False
    dev_idx = flat.device.index if flat.device.index is not None else 0
    return (
        _is_hopper_cuda(dev_idx)
        and rows % 16 == 0
        and cols % 16 == 0
        and len(flat) % 16 == 0
    )


def _frozen_mm_fwd(x: torch.Tensor, weight_fp8: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    flat = x.reshape(-1, x.size(-1))
    out_features, in_features = weight_fp8.shape
    if _can_use_scaled_mm(flat, out_features, in_features):
        try:
            mat_b = weight_fp8.t()  # (in, out) col-major view, zero copy
            if scale.ndim == 2:
                quant, sx = _quantize_fp8_rowwise(flat.contiguous())
                result = _scaled_mm_call(quant, mat_b, sx, scale.view(1, -1), x.dtype)
            else:
                quant, sx = _quantize_fp8_tensorwise(flat.contiguous())
                result = _scaled_mm_call(quant, mat_b, sx.view(1), scale.view(1), x.dtype)
            return result.view(*x.shape[:-1], out_features)
        except (TypeError, RuntimeError) as exc:
            if isinstance(exc, torch.OutOfMemoryError):
                raise
    return F.linear(x, (weight_fp8.float() * scale).to(x.dtype))


def _frozen_mm_bwd(grad: torch.Tensor, weight_fp8_t: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Compute dX = grad @ W using pre-stored transposed weight_fp8_t (in, out) with zero transpose copy."""
    flat = grad.reshape(-1, grad.size(-1))
    in_features, out_features = weight_fp8_t.shape
    if _can_use_scaled_mm(flat, in_features, out_features):
        try:
            mat_b = weight_fp8_t.t()  # (out, in) col-major view, zero copy
            if scale.ndim == 2:
                # Absorb per-output-channel weight scale into grad along the reduction axis.
                flat_scaled = flat.float() * scale.view(1, -1)
                qg, sg = _quantize_fp8_rowwise(flat_scaled)
                sb = _ones_row_scale(in_features, grad.device.type, grad.device.index)
                result = _scaled_mm_call(qg, mat_b, sg, sb, grad.dtype)
            else:
                qg, sg = _quantize_fp8_tensorwise(flat.contiguous())
                result = _scaled_mm_call(qg, mat_b, sg.view(1), scale.view(1), grad.dtype)
            return result.view(*grad.shape[:-1], in_features)
        except (TypeError, RuntimeError) as exc:
            if isinstance(exc, torch.OutOfMemoryError):
                raise
    w_t = weight_fp8_t.float() * (scale.view(1, -1) if scale.ndim == 2 else scale)
    return F.linear(grad, w_t.to(grad.dtype))


class _FrozenMM(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight_fp8, weight_fp8_t, scale):
        ctx.save_for_backward(weight_fp8_t, scale)
        return _frozen_mm_fwd(x, weight_fp8, scale)

    @staticmethod
    def backward(ctx, grad):
        weight_fp8_t, scale = ctx.saved_tensors
        return _frozen_mm_bwd(grad, weight_fp8_t, scale), None, None, None


class FrozenFP8Linear(nn.Module):
    """Static E4M3 FP8 frozen linear (per-channel rowwise by default) with lossless CPU BF16 master."""

    def __init__(self, layer: nn.Linear, *, rowwise: bool = True):
        super().__init__()
        self.in_features, self.out_features = layer.in_features, layer.out_features
        self.input_dtype = layer.weight.dtype
        raw = layer.weight.detach()
        use_rowwise = bool(rowwise)
        if use_rowwise and raw.is_cuda:
            dev_idx = raw.device.index if raw.device.index is not None else 0
            if _is_hopper_cuda(dev_idx) and not _supports_rowwise_scaled_mm(dev_idx):
                use_rowwise = False
        self.rowwise = use_rowwise
        # Preserve a lossless CPU BF16 master outside GPU VRAM and outside state_dict().
        self._master_weight_cpu: torch.Tensor | None = (
            raw.to(device="cpu", dtype=torch.bfloat16, copy=True) if raw.device.type != "meta" else None
        )
        w, scale = _quantize_fp8(raw, rowwise=self.rowwise)
        self.register_buffer("weight_fp8", w.contiguous())
        self.register_buffer("scale", scale.contiguous())
        # Pre-stored contiguous transposed FP8 weights avoid multi-GB backward transpose copies.
        self.register_buffer("weight_fp8_t", self.weight_fp8.t().contiguous(), persistent=False)
        self.register_buffer("bias", None if layer.bias is None else layer.bias.detach())
        self.train(layer.training)

    def _load_from_state_dict(self, state_dict, prefix, *args):
        if prefix + "weight" in state_dict:
            raw = state_dict.pop(prefix + "weight")
            self._master_weight_cpu = (
                raw.detach().to(device="cpu", dtype=torch.bfloat16, copy=True)
                if raw.device.type != "meta"
                else None
            )
            w, scale = _quantize_fp8(raw, rowwise=self.rowwise)
            state_dict[prefix + "weight_fp8"] = w.contiguous()
            state_dict[prefix + "scale"] = scale.contiguous()
        elif prefix + "weight_fp8" in state_dict:
            # Pure FP8 reload has no lossless BF16 source; clear stale CPU master.
            self._master_weight_cpu = None
        if prefix + "scale" in state_dict:
            incoming_scale = state_dict[prefix + "scale"]
            if incoming_scale.shape != self.scale.shape:
                self.scale = torch.empty(
                    incoming_scale.shape, dtype=self.scale.dtype, device=self.scale.device
                )
            self.rowwise = incoming_scale.ndim == 2
        super()._load_from_state_dict(state_dict, prefix, *args)
        if self.weight_fp8.device.type != "meta":
            self.weight_fp8_t = self.weight_fp8.t().contiguous()

    @property
    def row_scale(self) -> torch.Tensor | None:
        return self.scale if self.scale.ndim == 2 else None

    @property
    def weight(self) -> torch.Tensor:
        """Dequantized FP8 weight matching forward/backward compute."""
        return (self.weight_fp8.float() * self.scale).to(self.input_dtype)

    def master_weight(
        self,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        """Lossless CPU BF16 master copy for adapter merging and BF16 checkpoint export."""
        target_device = self.weight_fp8.device if device is None else device
        target_dtype = self.input_dtype if dtype is None else dtype
        if self._master_weight_cpu is not None:
            return self._master_weight_cpu.to(device=target_device, dtype=target_dtype)
        return self.weight.to(device=target_device, dtype=target_dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.is_cuda and torch.is_autocast_enabled():
            x = x.to(torch.get_autocast_dtype("cuda"))
        y = _FrozenMM.apply(x, self.weight_fp8, self.weight_fp8_t, self.scale)
        return y if self.bias is None else y + self.bias.to(y.dtype)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={self.bias is not None}, rowwise={self.rowwise}"
        )


def freeze_fp8_linears(model: nn.Module, *, rowwise: bool = True) -> int:
    """Replace frozen backbone projections, including the bases of LoRA wrappers."""
    count = 0
    # Keep names only so each replaced full-precision weight can be reclaimed immediately.
    names = [name for name, layer in model.named_modules(remove_duplicate=False)
             if type(layer) is nn.Linear and not any(p.requires_grad for p in layer.parameters())
             and ("layers" in name.split(".") or name.split(".")[-1] == "base")
             and not any(t in name for t in ("lm_head", "embed", "chunker", "converter", "adapter", "mtp"))]
    for name in names:
        layer = model.get_submodule(name)
        if type(layer) is nn.Linear:
            model.set_submodule(name, FrozenFP8Linear(layer, rowwise=rowwise))
            count += 1
    return count


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (LLaMA / Qwen2 / Qwen3 style)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if _FUSED_KERNELS and x.is_cuda and (op := _liger_op("rms_norm")):
            return op.apply(x, self.weight.to(x.dtype), self.eps, 0.0, "gemma", False)
        orig_dtype = x.dtype
        x_f32 = x.float()
        inv_rms = torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_f32 * inv_rms * self.weight.float()).to(orig_dtype)


class RotaryEmbedding(nn.Module):
    """Rotary Positional Embedding (RoPE) with partial-rotary and offset support."""

    def __init__(
        self,
        rotary_dim: int,
        max_position_embeddings: int = 131_072,
        base: float = 10_000.0,
    ) -> None:
        super().__init__()
        self.rotary_dim = rotary_dim
        self.base = float(base)
        inv_freq = 1.0 / (
            self.base ** (torch.arange(0, rotary_dim, 2, dtype=torch.float32) / rotary_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._max_seq_len_cached = 0
        self.register_buffer("_cos_cached", torch.empty(0), persistent=False)
        self.register_buffer("_sin_cached", torch.empty(0), persistent=False)
        self._build_cache(min(max_position_embeddings, 16_384))

    def _apply(self, fn):
        # Astra-8 P2 #7: keep RoPE master trig tables in FP32 across module .bfloat16()/.half() casts.
        # Apply `fn` normally so device transfers happen, then restore FP32 if a floating downcast occurred.
        super()._apply(fn)
        dev = self.inv_freq.device
        if self.inv_freq.dtype != torch.float32 or (self._cos_cached.numel() > 0 and self._cos_cached.dtype != torch.float32):
            with torch.inference_mode(False), torch.no_grad(), torch.amp.autocast(device_type=dev.type, enabled=False):
                self.inv_freq = (
                    1.0 / (self.base ** (torch.arange(0, self.rotary_dim, 2, device=dev, dtype=torch.float32) / self.rotary_dim))
                )
                cached_len = self._max_seq_len_cached
                self._max_seq_len_cached = 0
                if cached_len > 0:
                    self._build_cache(cached_len, device=dev)
        return self

    def _build_cache(self, seq_len: int, device: torch.device | None = None) -> None:
        target_dev = device if device is not None else self.inv_freq.device
        same_dev = self._cos_cached.numel() > 0 and self._cos_cached.device == target_dev
        if seq_len <= self._max_seq_len_cached and same_dev:
            return
        old_len = self._max_seq_len_cached if same_dev else 0
        new_len = max(seq_len, old_len * 2, 64)
        # Always compute inv_freq & trig tables in FP32 outside inference_mode/autocast so
        # model.to(bfloat16) or inference_mode growth can never corrupt phases or break autograd.
        with torch.inference_mode(False), torch.no_grad(), torch.amp.autocast(
            device_type=target_dev.type, enabled=False
        ):
            inv_freq_f32 = 1.0 / (
                self.base
                ** (
                    torch.arange(0, self.rotary_dim, 2, device=target_dev, dtype=torch.float32)
                    / self.rotary_dim
                )
            )
            positions = torch.arange(new_len, device=target_dev, dtype=torch.float32)
            freqs = torch.outer(positions, inv_freq_f32)
            emb = torch.cat([freqs, freqs], dim=-1)
            self._cos_cached = emb.cos()
            self._sin_cached = emb.sin()
        self._max_seq_len_cached = new_len

    def get_cos_sin(
        self,
        seq_len: int,
        offset: int,
        dtype: torch.dtype,
        device: torch.device,
        position_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if position_ids is not None:
            if position_ids.ndim not in (1, 2) or position_ids.shape[-1] != seq_len:
                raise ValueError("position_ids must have shape (T,) or (B, T)")
            # Compute only requested phases, even for sparse, very large positions.
            with torch.amp.autocast(device_type=device.type, enabled=False):
                pos = position_ids.to(device=device, dtype=torch.float32).reshape(-1, 1, seq_len, 1)
                phase = pos * self.inv_freq.to(device=device, dtype=torch.float32)
                phase = torch.cat((phase, phase), dim=-1)
                return phase.cos().to(dtype), phase.sin().to(dtype)
        needed = offset + seq_len
        if needed > self._max_seq_len_cached or self._cos_cached.device != device:
            self._build_cache(needed, device=device)
        cos = self._cos_cached[offset:needed].to(dtype=dtype, device=device)
        sin = self._sin_cached[offset:needed].to(dtype=dtype, device=device)
        return cos.unsqueeze(0).unsqueeze(0), sin.unsqueeze(0).unsqueeze(0)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat([-x[..., half:], x[..., :half]], dim=-1)


def apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    rotary_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    if rotary_dim == q.shape[-1]:
        if _FUSED_KERNELS and q.is_cuda and (op := _liger_op("rope")):
            return op.apply(q, k, cos.squeeze(1), sin.squeeze(1))
        return (q * cos) + (_rotate_half(q) * sin), (k * cos) + (_rotate_half(k) * sin)
    q_rot, q_pass = q[..., :rotary_dim], q[..., rotary_dim:]
    k_rot, k_pass = k[..., :rotary_dim], k[..., rotary_dim:]
    q_rot = (q_rot * cos) + (_rotate_half(q_rot) * sin)
    k_rot = (k_rot * cos) + (_rotate_half(k_rot) * sin)
    return torch.cat([q_rot, q_pass], dim=-1), torch.cat([k_rot, k_pass], dim=-1)


class LoRALinear(nn.Module):
    """Drop-in LoRA wrapper around an nn.Linear with zero-initialized delta at step 0."""

    def __init__(
        self,
        base: nn.Linear,
        rank: int,
        alpha: float = 32.0,
        dropout: float = 0.0,
        freeze_base: bool = True,
    ) -> None:
        super().__init__()
        self.base = base
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / float(rank)
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        if freeze_base:
            for p in self.base.parameters():
                p.requires_grad_(False)

        factory_kwargs = {"device": base.weight.device, "dtype": base.weight.dtype}
        self.lora_a = nn.Parameter(torch.empty((rank, base.in_features), **factory_kwargs))
        self.lora_b = nn.Parameter(torch.zeros((base.out_features, rank), **factory_kwargs))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    @property
    def in_features(self) -> int:
        return self.base.in_features

    @property
    def out_features(self) -> int:
        return self.base.out_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Pure BF16 adapters must round once, at the same point as a BF16 export.
        # Mixed-precision training keeps FP32 masters and the low-rank GEMMs below.
        base_dtype = self.base.input_dtype if isinstance(self.base, FrozenFP8Linear) else self.base.weight.dtype
        pure_bf16 = base_dtype == self.lora_a.dtype == self.lora_b.dtype == torch.bfloat16
        if not self.training and pure_bf16 and not isinstance(self.base, FrozenFP8Linear):
            return F.linear(x.bfloat16(), self.merged_weight(), self.base.bias)
        if (pure_bf16 and x.device.type == "cpu" and isinstance(self.dropout, nn.Identity)
                and isinstance(self.base, nn.Linear)):
            # Match CPU BF16 export rounding with bounded output stripes.
            width = max(1, min(32, self.out_features // 2))
            parts = []
            for start in range(0, self.out_features, width):
                sl = slice(start, start + width)
                delta = (self.lora_b[sl].float() @ self.lora_a.float()) * self.scaling
                bias = self.base.bias[sl] if self.base.bias is not None else None
                parts.append(F.linear(x.bfloat16(), (self.base.weight[sl].float() + delta).bfloat16(), bias))
            return torch.cat(parts, -1)
        out = self.base(x.to(base_dtype))
        dx = self.dropout(x)
        # Astra-8 P2 #6: only FP16 risks pre-scaling overflow (max 65504); BF16 shares FP32's
        # exponent range, so running BF16 directly keeps LoRA on Tensor Cores without FP32 casts.
        if out.dtype == torch.bfloat16:
            dx_bf16 = dx if dx.dtype == torch.bfloat16 else dx.to(torch.bfloat16)
            la_bf16 = self.lora_a if self.lora_a.dtype == torch.bfloat16 else self.lora_a.to(torch.bfloat16)
            lb_bf16 = self.lora_b if self.lora_b.dtype == torch.bfloat16 else self.lora_b.to(torch.bfloat16)
            delta = F.linear(F.linear(dx_bf16, la_bf16), lb_bf16) * float(self.scaling)
            return out + delta
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            delta = F.linear(F.linear(dx.float(), self.lora_a.float()), self.lora_b.float()) * float(self.scaling)
        return out + delta.to(out.dtype)

    def merged_weight(self) -> torch.Tensor:
        weight = self.base.master_weight() if isinstance(self.base, FrozenFP8Linear) else self.base.weight
        dtype = torch.float64 if weight.dtype == torch.float64 else torch.float32
        with torch.amp.autocast(device_type=weight.device.type, enabled=False):
            delta = (self.lora_b.to(dtype) @ self.lora_a.to(dtype)) * self.scaling
            return (weight.to(dtype) + delta).to(weight.dtype)

    @torch.no_grad()
    def merge_to_linear(self) -> nn.Linear:
        # Avoid allocating and initializing a second full projection before the merge.
        merged = nn.Linear(self.in_features, self.out_features, bias=self.base.bias is not None, device="meta")
        merged.weight = nn.Parameter(self.merged_weight())
        if self.base.bias is not None:
            merged.bias = nn.Parameter(self.base.bias.detach().clone())
        return merged.train(self.training)


class _Adapter(nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.lora_a, self.lora_b = layer.lora_a, layer.lora_b
        self.dropout, self.scaling = layer.dropout, layer.scaling

    def forward(self, x):
        return F.linear(F.linear(self.dropout(x).to(self.lora_a.dtype), self.lora_a), self.lora_b) * self.scaling


class PackedLoRA(nn.Module):
    """One base GEMM, preserving each projection's independent low-rank factors."""

    def __init__(self, base, layers):
        super().__init__()
        self.base = base
        self.adapters = nn.ModuleList(_Adapter(layer) for layer in layers)

    def forward(self, x):
        dtype = self.base.input_dtype if isinstance(self.base, FrozenFP8Linear) else self.base.weight.dtype
        out = self.base(x.to(dtype))
        return out + torch.cat([a(x) for a in self.adapters], -1).to(out.dtype)

    def merged_weight(self):
        weight = self.base.master_weight() if isinstance(self.base, FrozenFP8Linear) else self.base.weight
        delta = torch.cat([(a.lora_b.float() @ a.lora_a.float()) * a.scaling for a in self.adapters])
        return (weight.float() + delta).to(weight.dtype)

    @property
    def in_features(self):
        return self.base.in_features

    @property
    def out_features(self):
        return self.base.out_features

    def merge_to_linear(self):
        return LoRALinear.merge_to_linear(self)


@torch.no_grad()
def pack_projections(module):
    """Physically pack once, before optimizer construction and FP8 conversion."""
    if isinstance(module, CausalSelfAttention):
        name, keys = "qkv_proj", ("q_proj", "k_proj", "v_proj")
    else:
        name, keys = "gate_up_proj", ("gate_proj", "up_proj")
    if hasattr(module, name):
        return
    layers = [getattr(module, key) for key in keys]
    lora = all(isinstance(layer, LoRALinear) for layer in layers)
    bases = [layer.base for layer in layers] if lora else layers
    if not all(type(layer) is nn.Linear for layer in bases):
        return  # Partial LoRA targeting keeps independent projections.
    first = bases[0]
    if any((b.bias is None) != (first.bias is None) or b.weight.requires_grad != first.weight.requires_grad
           for b in bases):
        return
    packed = nn.Linear(first.in_features, sum(b.out_features for b in bases),
                       bias=first.bias is not None, device="meta")
    packed.weight = nn.Parameter(torch.cat([b.weight for b in bases]), first.weight.requires_grad)
    if first.bias is not None:
        packed.bias = nn.Parameter(torch.cat([b.bias for b in bases]), first.bias.requires_grad)
    setattr(module, name, (PackedLoRA(packed, layers) if lora else packed).train(module.training))
    for key in keys:
        setattr(module, key, nn.Identity())


def _split_flash_attention(q, k, v):
    """Merge independent softmaxes over the history and a causal square slab.

    Only used in inference. The public SDPA API doesn't expose log-normalizers.
    Return None on backends without a compatible Flash kernel.
    """
    past = k.size(2) - q.size(2)
    if q.device.type not in ("cpu", "cuda") or past <= 0:
        return None
    try:
        if q.is_cuda:
            flash = torch.ops.aten._scaled_dot_product_flash_attention
        else:
            flash = torch.ops.aten._scaled_dot_product_flash_attention_for_cpu
            groups = q.size(1) // k.size(1)
            if groups > 1:
                # The CPU kernel requires matching head counts. Never expand
                # the long history to query-head width.
                parts = [_split_flash_attention(q[:, i::groups], k, v) for i in range(groups)]
                if any(part is None for part in parts):
                    return None
                return torch.stack(parts, dim=2).flatten(1, 2)
        left, log_l = flash(q, k[:, :, :past], v[:, :, :past], 0., False)[:2]
        right, log_r = flash(q, k[:, :, past:], v[:, :, past:], 0., True)[:2]
    except (AttributeError, NotImplementedError, RuntimeError) as exc:
        if isinstance(exc, torch.OutOfMemoryError):
            raise
        return None
    # Some kernels round up the LSE length to a tile boundary.
    weight = torch.sigmoid(log_r[..., :q.size(2)] - log_l[..., :q.size(2)])
    return torch.lerp(left.to(weight.dtype), right.to(weight.dtype), weight.unsqueeze(-1)).to(q.dtype)


@lru_cache(maxsize=1)
def _compiled_flex():
    from torch.nn.attention.flex_attention import flex_attention
    return torch.compile(flex_attention, dynamic=True)


def _block_mask_supports_compute_q_blocks() -> bool:
    try:
        from inspect import signature
        from torch.nn.attention.flex_attention import BlockMask

        return "compute_q_blocks" in signature(BlockMask.from_kv_blocks).parameters
    except (ImportError, AttributeError, ValueError, TypeError):
        return False


_BLOCK_MASK_HAS_COMPUTE_Q_BLOCKS = _block_mask_supports_compute_q_blocks()


@lru_cache(maxsize=32)
def _band_mask(n, m, window, device, for_backward: bool = False):
    from torch.nn.attention.flex_attention import BlockMask

    def allowed(b, h, i, j):
        delta = i + (m - n) - j
        return (delta >= 0) & (delta < window)

    # Construct only the intersecting tiles, without a dense per-token mask.
    tile = 128
    kv_blocks = (m + tile - 1) // tile
    start = torch.arange(0, n, tile, dtype=torch.int32, device=device) + (m - n)
    first = (start - window + 1).clamp_min(0) // tile
    last = (start + tile - 1).clamp_max(m - 1) // tile
    count = (last - first + 1)[None, None]
    # Backward q-block transpose expects indices width == kv_blocks; forward-only needs only the band width.
    width = kv_blocks if for_backward else (2 + math.ceil(window / tile))
    offsets = torch.arange(width, device=device, dtype=torch.int32)
    indices = (first[:, None] + offsets).clamp_max(kv_blocks - 1)[None, None]
    kwargs = {"BLOCK_SIZE": tile, "mask_mod": allowed, "seq_lengths": (n, m)}
    if _BLOCK_MASK_HAS_COMPUTE_Q_BLOCKS:
        kwargs["compute_q_blocks"] = bool(for_backward)
    return BlockMask.from_kv_blocks(count, indices, **kwargs)


def _continuation_attention(q, k, v, window, dropout, enable_gqa: bool | None = None):
    n, m = q.size(2), k.size(2)
    gqa = bool(q.size(1) != k.size(1)) if enable_gqa is None else bool(enable_gqa)
    grad_enabled = torch.is_grad_enabled()
    if not dropout:
        if not grad_enabled and (window is None or m <= window):
            out = _split_flash_attention(q, k, v)
            if out is not None:
                return out
        # Allow FlexAttention during inference AND during CUDA sliding-window training when
        # flash_attn is unavailable and we are not inside an outer torch.compile trace.
        if (
            q.is_cuda
            and not torch.compiler.is_compiling()
            and (not grad_enabled or window is not None)
        ):
            try:
                mask = _band_mask(n, m, min(window or m, m), q.device, for_backward=grad_enabled)
                return _compiled_flex()(q, k, v, block_mask=mask, enable_gqa=gqa)
            except (ImportError, AttributeError, RuntimeError, TypeError, AssertionError) as exc:
                if isinstance(exc, torch.OutOfMemoryError):
                    raise
    # Portable exact fallback, including training with dropout. Limit mask
    # allocation for large windows and unsupported Flash backends.
    pieces = []
    step = max(1, min(n, (1 << 22) // m))
    for lo in range(0, n, step):
        hi = min(n, lo + step)
        end = m - n + hi
        start = max(0, m - n + lo - window + 1) if window else 0
        i = torch.arange(m - n + lo, end, device=q.device)[:, None]
        j = torch.arange(start, end, device=q.device)
        allowed = j <= i
        if window is not None:
            allowed &= j > i - window
        pieces.append(F.scaled_dot_product_attention(
            q[:, :, lo:hi], k[:, :, start:end], v[:, :, start:end],
            attn_mask=allowed, dropout_p=dropout, enable_gqa=gqa,
        ))
    return pieces[0] if len(pieces) == 1 else torch.cat(pieces, dim=2)


class CausalSelfAttention(nn.Module):
    """Multi-Head / Grouped-Query Causal Self-Attention with optional QK-Norm & KV Cache."""

    def __init__(self, cfg: TransformerBlockConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.num_heads = cfg.num_attention_heads
        self.num_kv_heads = cfg.num_key_value_heads
        self.num_kv_groups = self.num_heads // self.num_kv_heads
        assert cfg.head_dim is not None
        self.head_dim = cfg.head_dim
        self.rotary_dim = cfg.rotary_dim

        self.q_proj: nn.Module = nn.Linear(
            cfg.hidden_size, self.num_heads * self.head_dim, bias=cfg.attention_bias
        )
        self.k_proj: nn.Module = nn.Linear(
            cfg.hidden_size, self.num_kv_heads * self.head_dim, bias=cfg.attention_bias
        )
        self.v_proj: nn.Module = nn.Linear(
            cfg.hidden_size, self.num_kv_heads * self.head_dim, bias=cfg.attention_bias
        )
        self.o_proj: nn.Module = nn.Linear(
            self.num_heads * self.head_dim, cfg.hidden_size, bias=cfg.o_proj_bias
        )

        self.q_norm = RMSNorm(self.head_dim, eps=cfg.rms_norm_eps) if cfg.qk_norm else None
        self.k_norm = RMSNorm(self.head_dim, eps=cfg.rms_norm_eps) if cfg.qk_norm else None
        self.enable_packed_projections = False
        self._qkv_packed: nn.Linear | None = None
        self._qkv_dims = (
            self.num_heads * self.head_dim,
            self.num_kv_heads * self.head_dim,
            self.num_kv_heads * self.head_dim,
        )

    @torch.no_grad()
    def pack_inference_projections(self) -> bool:
        """Fuse Q/K/V projections into one contiguous linear GEMM for inference (Astra-7 Row #7)."""
        if self._qkv_packed is not None:
            return False
        if not (isinstance(self.q_proj, nn.Linear) and isinstance(self.k_proj, nn.Linear) and isinstance(self.v_proj, nn.Linear)):
            return False
        has_bias = (self.q_proj.bias is not None) or (self.k_proj.bias is not None) or (self.v_proj.bias is not None)
        dev = self.q_proj.weight.device
        dtype = self.q_proj.weight.dtype
        packed = nn.Linear(self.cfg.hidden_size, sum(self._qkv_dims), bias=has_bias, device=dev, dtype=dtype)
        packed.weight.copy_(torch.cat([self.q_proj.weight, self.k_proj.weight, self.v_proj.weight], dim=0))
        if has_bias and packed.bias is not None:
            qb = self.q_proj.bias if self.q_proj.bias is not None else torch.zeros(self._qkv_dims[0], device=dev, dtype=dtype)
            kb = self.k_proj.bias if self.k_proj.bias is not None else torch.zeros(self._qkv_dims[1], device=dev, dtype=dtype)
            vb = self.v_proj.bias if self.v_proj.bias is not None else torch.zeros(self._qkv_dims[2], device=dev, dtype=dtype)
            packed.bias.copy_(torch.cat([qb, kb, vb], dim=0))
        packed.requires_grad_(False)
        self._qkv_packed = packed
        # Release redundant separate weight storage during inference.
        self.q_proj = nn.Identity()
        self.k_proj = nn.Identity()
        self.v_proj = nn.Identity()
        return True

    def _repeat_kv(self, x: torch.Tensor) -> torch.Tensor:
        if self.num_kv_groups == 1:
            return x
        bsz, n_kv, seq_len, head_dim = x.shape
        return (
            x.unsqueeze(2)
            .expand(bsz, n_kv, self.num_kv_groups, seq_len, head_dim)
            .reshape(bsz, self.num_heads, seq_len, head_dim)
        )

    def forward(
        self,
        x: torch.Tensor,
        rope: RotaryEmbedding,
        layer_cache: LayerKVCache | None = None,
        use_cache: bool = False,
        sliding_window: int | None = None,
        position_ids: torch.Tensor | None = None,
        rope_cache: dict | None = None,
        query_slice: slice | None = None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        past_len = layer_cache.seq_len if (use_cache and layer_cache is not None) else 0

        packed = None
        if self._qkv_packed is not None:
            packed = self._qkv_packed(x)
        elif hasattr(self, "qkv_proj"):
            packed = self.qkv_proj(x)
        if packed is not None:
            q_flat, k_flat, v_flat = packed.split(self._qkv_dims, dim=-1)
            q = q_flat.view(bsz, seq_len, self.num_heads, self.head_dim)
            k = k_flat.view(bsz, seq_len, self.num_kv_heads, self.head_dim)
            v = v_flat.view(bsz, seq_len, self.num_kv_heads, self.head_dim)
        else:
            q = self.q_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim)
            k = self.k_proj(x).view(bsz, seq_len, self.num_kv_heads, self.head_dim)
            v = self.v_proj(x).view(bsz, seq_len, self.num_kv_heads, self.head_dim)

        if self.q_norm is not None:
            q = self.q_norm(q)
        if self.k_norm is not None:
            k = self.k_norm(k)

        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        if use_cache and torch.compiler.is_compiling():
            rope_cache = None
        key = (past_len, seq_len, q.dtype, q.device)
        if rope_cache is not None and key in rope_cache:
            cos, sin = rope_cache[key]
        else:
            cos, sin = rope.get_cos_sin(seq_len, past_len, q.dtype, q.device, position_ids)
            if rope_cache is not None:
                rope_cache[key] = (cos, sin)
        q, k = apply_rotary_pos_emb(q, k, cos, sin, self.rotary_dim)

        if use_cache and isinstance(layer_cache, QuantizedSparseLayerKVCache):
            if torch.is_grad_enabled() or sliding_window is not None:
                raise ValueError("sparse KV requires inference on a global layer")
            layer_cache.update(k, v)
            out = quest_topk_sparse_attention(q, layer_cache)
            return self.o_proj(out.transpose(1, 2).reshape(bsz, seq_len, -1))

        if use_cache and layer_cache is not None and sliding_window is not None and seq_len > 1:
            # The first query in a continuation still needs its preceding W-1 keys.
            # Save that span before update evicts keys needed by earlier queries.
            keep = min(layer_cache.cached_len, sliding_window - 1)
            if keep:
                k_full = torch.cat((layer_cache.k[:, :, -keep:], k), dim=2)
                v_full = torch.cat((layer_cache.v[:, :, -keep:], v), dim=2)
            else:
                k_full, v_full = k, v
            layer_cache.update(k, v, ordered=False)
        elif use_cache and layer_cache is not None:
            k_full, v_full = layer_cache.update(k, v, ordered=False)
        else:
            k_full, v_full = k, v

        total_kv_len = k_full.shape[2]
        use_gqa = self.num_kv_groups > 1
        dropout_p = self.cfg.dropout if self.training else 0.0

        if seq_len == 1:
            if sliding_window is not None:
                k_full, v_full = k_full[:, :, -sliding_window:], v_full[:, :, -sliding_window:]
            # Single query attends causally to all past + current KV positions without expanding KV heads.
            attn_out = F.scaled_dot_product_attention(
                q, k_full, v_full, attn_mask=None, dropout_p=dropout_p, is_causal=False, enable_gqa=use_gqa
            )
        elif past_len == 0 and (sliding_window is None or total_kv_len <= sliding_window):
            attn_out = F.scaled_dot_product_attention(
                q, k_full, v_full, attn_mask=None, dropout_p=dropout_p, is_causal=True, enable_gqa=use_gqa
            )
        else:
            attn_out = None
            if (self.training and not use_cache and sliding_window and not dropout_p
                    and q.is_cuda and q.dtype in (torch.float16, torch.bfloat16)):
                attn_out = _window_attention(q, k_full, v_full, sliding_window)
            if attn_out is None:
                attn_out = _continuation_attention(
                    q, k_full, v_full, sliding_window, dropout_p, enable_gqa=use_gqa
                )

        # Keep all keys/values and causal attention, but skip discarded rows
        # before the output projection, residual, MLP and final normalization.
        if query_slice is not None:
            attn_out = attn_out[:, :, query_slice]
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, attn_out.size(2), self.num_heads * self.head_dim)
        return self.o_proj(attn_out)


class SwiGLUMLP(nn.Module):
    """LLaMA / Qwen SwiGLU feed-forward network."""

    def __init__(self, cfg: TransformerBlockConfig) -> None:
        super().__init__()
        self.intermediate_size = cfg.intermediate_size
        self.gate_proj: nn.Module = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=cfg.mlp_bias)
        self.up_proj: nn.Module = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=cfg.mlp_bias)
        self.down_proj: nn.Module = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=cfg.mlp_bias)
        self.enable_packed_projections = False
        self._gate_up_packed: nn.Linear | None = None

    @torch.no_grad()
    def pack_inference_projections(self) -> bool:
        """Fuse gate_proj + up_proj into one contiguous linear GEMM for inference (Astra-7 Row #7)."""
        if self._gate_up_packed is not None:
            return False
        if not (isinstance(self.gate_proj, nn.Linear) and isinstance(self.up_proj, nn.Linear)):
            return False
        has_bias = (self.gate_proj.bias is not None) or (self.up_proj.bias is not None)
        dev = self.gate_proj.weight.device
        dtype = self.gate_proj.weight.dtype
        packed = nn.Linear(self.gate_proj.in_features, 2 * self.intermediate_size, bias=has_bias, device=dev, dtype=dtype)
        packed.weight.copy_(torch.cat([self.gate_proj.weight, self.up_proj.weight], dim=0))
        if has_bias and packed.bias is not None:
            gb = self.gate_proj.bias if self.gate_proj.bias is not None else torch.zeros(self.intermediate_size, device=dev, dtype=dtype)
            ub = self.up_proj.bias if self.up_proj.bias is not None else torch.zeros(self.intermediate_size, device=dev, dtype=dtype)
            packed.bias.copy_(torch.cat([gb, ub], dim=0))
        packed.requires_grad_(False)
        self._gate_up_packed = packed
        self.gate_proj = nn.Identity()
        self.up_proj = nn.Identity()
        return True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        packed = None
        if self._gate_up_packed is not None:
            packed = self._gate_up_packed(x)
        elif hasattr(self, "gate_up_proj"):
            packed = self.gate_up_proj(x)
        g, u = packed.chunk(2, dim=-1) if packed is not None else (self.gate_proj(x), self.up_proj(x))
        if _FUSED_KERNELS and x.is_cuda and (op := _liger_op("swiglu")):
            return self.down_proj(op.apply(g, u))
        return self.down_proj(F.silu(g) * u)


_UNSET_WINDOW: int = -1


class TransformerBlock(nn.Module):
    """Pre-RMSNorm causal Transformer decoder block."""

    def __init__(self, cfg: TransformerBlockConfig, sliding_window: int | None = None) -> None:
        super().__init__()
        self.sliding_window = sliding_window
        self.input_layernorm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.self_attn = CausalSelfAttention(cfg)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.mlp = SwiGLUMLP(cfg)

    def forward(
        self,
        x: torch.Tensor,
        rope: RotaryEmbedding,
        layer_cache: LayerKVCache | None = None,
        use_cache: bool = False,
        sliding_window: int | None = _UNSET_WINDOW,
        position_ids: torch.Tensor | None = None,
        rope_cache: dict | None = None,
        query_slice: slice | None = None,
    ) -> torch.Tensor:
        win = self.sliding_window if sliding_window == _UNSET_WINDOW else sliding_window
        residual = x if query_slice is None else x[:, query_slice]
        h = residual + self.self_attn(
            self.input_layernorm(x), rope=rope, layer_cache=layer_cache, use_cache=use_cache,
            sliding_window=win, position_ids=position_ids, rope_cache=rope_cache, query_slice=query_slice,
        )
        return h + self.mlp(self.post_attention_layernorm(h))


class CausalTransformerStack(nn.Module):
    """Causal Transformer stack used for RecGen Context Encoders F^(l) & Decoders G^(l)."""

    def __init__(self, cfg: TransformerBlockConfig, with_final_norm: bool = True) -> None:
        super().__init__()
        self.cfg = cfg
        phys = cfg.effective_physical_layers
        self.layers = nn.ModuleList([TransformerBlock(cfg, cfg.window_for_layer(i)) for i in range(phys)])
        self.loop_norm = (
            RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
            if cfg.loop_norm_every is not None
            else None
        )
        self.norm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps) if with_final_norm else nn.Identity()
        self.rope = RotaryEmbedding(
            rotary_dim=cfg.rotary_dim,
            max_position_embeddings=cfg.max_position_embeddings,
            base=cfg.rope_theta,
        )
        self.gradient_checkpointing: bool = False

    def create_cache(self) -> StackKVCache:
        return StackKVCache.empty_from_config(self.cfg)

    def pack_inference_projections(self) -> int:
        """Pack QKV and gate/up projections across all blocks for inference (returns count packed)."""
        packed = 0
        for blk in self.layers:
            if blk.self_attn.pack_inference_projections():
                packed += 1
            if blk.mlp.pack_inference_projections():
                packed += 1
        return packed

    def inject_lora(self, lora_cfg: LoRAConfig, freeze_base: bool = True) -> int:
        """Wrap configured target linear projections with LoRALinear. Returns count wrapped."""
        if not lora_cfg.enabled:
            return 0
        if lora_cfg.rank <= 0:
            raise ValueError(f"LoRAConfig.rank must be > 0 when enabled, got {lora_cfg.rank}")

        targets = set(lora_cfg.target_modules)
        to_wrap: list[tuple[nn.Module, str, nn.Linear]] = []
        existing_lora: list[LoRALinear] = []
        for block in self.layers:
            for parent in (block.self_attn, block.mlp):
                for name in targets:
                    mod = getattr(parent, name, None)
                    if isinstance(mod, nn.Linear):
                        to_wrap.append((parent, name, mod))
                    elif isinstance(mod, LoRALinear):
                        existing_lora.append(mod)

        if not to_wrap and not existing_lora:
            raise ValueError(
                f"LoRA target_modules {tuple(lora_cfg.target_modules)} matched zero Linear projections."
            )

        if freeze_base:
            lora_param_ids = {
                id(p) for m in existing_lora for p in (m.lora_a, m.lora_b)
            }
            for p in self.parameters():
                if id(p) not in lora_param_ids:
                    p.requires_grad_(False)

        wrapped = 0
        for parent, name, mod in to_wrap:
            setattr(
                parent,
                name,
                LoRALinear(
                    base=mod,
                    rank=lora_cfg.rank,
                    alpha=lora_cfg.alpha,
                    dropout=lora_cfg.dropout,
                    freeze_base=freeze_base,
                ),
            )
            wrapped += 1
        return wrapped

    @torch.no_grad()
    def merge_lora(self) -> int:
        """Merge all LoRALinear adapters into plain nn.Linear weights (removes 2x GEMM dispatch overhead)."""
        merged_count = 0
        for block in self.layers:
            for parent in (block.self_attn, block.mlp):
                for name in list(parent._modules.keys()):
                    mod = parent._modules[name]
                    if isinstance(mod, (LoRALinear, PackedLoRA)):
                        parent._modules[name] = mod.merge_to_linear()
                        merged_count += 1
        return merged_count

    def forward(
        self,
        x: torch.Tensor,
        past_kv: StackKVCache | None = None,
        use_cache: bool = False,
        tap_layers: tuple[int, ...] = (),
        return_taps: bool = False,
        position_ids: torch.Tensor | None = None,
        query_slice: slice | None = None,
    ) -> tuple:
        if query_slice is not None and use_cache:
            raise ValueError("query_slice only applies to uncached output")
        if position_ids is not None and position_ids.ndim == 2 and position_ids.size(0) not in (1, x.size(0)):
            raise ValueError("position_ids batch mismatch")
        rope_cache = {}
        cache = past_kv
        if use_cache and cache is None:
            cache = self.create_cache()

        h = x
        taps = {}
        phys = self.cfg.effective_physical_layers
        loop_every = self.cfg.loop_norm_every
        for idx in range(self.cfg.num_layers):
            layer = self.layers[idx % phys]
            win = self.cfg.window_for_layer(idx)
            layer_cache = cache.layers[idx] if (use_cache and cache is not None) else None
            trim = query_slice if idx == self.cfg.num_layers - 1 else None
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled() and not use_cache:
                h = checkpoint(
                    lambda inp, _layer=layer, _win=win, _trim=trim: _layer(
                        inp, self.rope, None, False, sliding_window=_win,
                        position_ids=position_ids, rope_cache=None, query_slice=_trim
                    ),
                    h,
                    use_reentrant=False,
                )
            else:
                h = layer(
                    h, rope=self.rope, layer_cache=layer_cache, use_cache=use_cache, sliding_window=win,
                    position_ids=position_ids, rope_cache=rope_cache, query_slice=trim,
                )
            if self.loop_norm is not None and loop_every is not None:
                if (idx + 1) % loop_every == 0 and (idx + 1) < self.cfg.num_layers:
                    h = self.loop_norm(h)
            if return_taps and idx in tap_layers:
                taps[idx] = h

        h = self.norm(h)
        if return_taps and tap_layers:
            last_idx = self.cfg.num_layers - 1
            if last_idx in tap_layers:
                taps[last_idx] = h
            return h, (cache if use_cache else None), [taps[i] for i in tap_layers]
        return h, (cache if use_cache else None)


class ContextChunker(nn.Module):
    """RecGen Context Chunker C^(l): compresses C_l vectors of dim D_{l-1} into 1 vector of dim D_l.

    Modes:
      - "concat": zero-parameter concatenation (requires C_l * D_{l-1} == D_l), as in paper l=1.
      - "linear": RMSNorm(C_l * D_{l-1}) -> Linear(C_l * D_{l-1}, D_l, bias=False) -> RMSNorm(D_l),
        matching exact parameter counts in paper Tables 9-11.
    """

    def __init__(
        self,
        chunk_size: int,
        in_dim: int,
        out_dim: int,
        mode: Literal["concat", "linear"] = "linear",
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.chunk_size = chunk_size
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.mode = mode

        if mode == "concat":
            if chunk_size * in_dim != out_dim:
                raise ValueError(
                    f"concat chunker requires chunk_size * in_dim == out_dim "
                    f"({chunk_size} * {in_dim} != {out_dim})"
                )
            self.in_norm: nn.Module | None = None
            self.proj: nn.Linear | None = None
            self.out_norm: nn.Module | None = None
        elif mode == "linear":
            self.in_norm = RMSNorm(chunk_size * in_dim, eps=eps)
            self.proj = nn.Linear(chunk_size * in_dim, out_dim, bias=False)
            self.out_norm = RMSNorm(out_dim, eps=eps)
        else:
            raise ValueError(f"Unsupported chunker mode: {mode}")

    @torch.no_grad()
    def init_manifold_preserving(
        self, noise_std: float = 1e-3, boundary_biased: bool = False
    ) -> None:
        """Initialize linear chunker as block-mean or boundary-biased pooling when in_dim == out_dim."""
        if self.mode != "linear" or self.proj is None:
            return
        if self.in_dim == self.out_dim:
            eye = torch.eye(self.in_dim, device=self.proj.weight.device, dtype=self.proj.weight.dtype)
            if boundary_biased and self.chunk_size > 1:
                denom = float(self.chunk_size * (self.chunk_size + 1) // 2)
                weights = [float(j + 1) / denom for j in range(self.chunk_size)]
            else:
                weights = [1.0 / float(self.chunk_size) for _ in range(self.chunk_size)]
            blocks = [eye * w_j for w_j in weights]
            w = torch.cat(blocks, dim=1)
            if noise_std > 0:
                w = w + torch.randn_like(w) * noise_std
            self.proj.weight.copy_(w)
        if self.in_norm is not None:
            nn.init.ones_(self.in_norm.weight)
        if self.out_norm is not None:
            nn.init.ones_(self.out_norm.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map (batch, num_units, in_dim) -> (batch, num_units // C_l, out_dim)."""
        bsz, length, dim = x.shape
        if length % self.chunk_size != 0:
            raise ValueError(
                f"Input length ({length}) must be divisible by chunk_size ({self.chunk_size})"
            )
        if dim != self.in_dim:
            raise ValueError(f"Expected last dim {self.in_dim}, got {dim}")
        grouped = x.reshape(bsz, length // self.chunk_size, self.chunk_size * self.in_dim)
        if self.mode == "concat":
            return grouped
        assert self.in_norm is not None and self.proj is not None and self.out_norm is not None
        return self.out_norm(self.proj(self.in_norm(grouped)))


class ContextConverter(nn.Module):
    """RecGen Context Converter U^(l): expands 1 latent vector (D_l) into R_l prefix vectors (D_{l-1}).

    Equivalent to a kernel_size=1 Conv1d mapping D_l -> R_l * D_{l-1} with bias, matching exact
    parameter counts in paper Tables 9-11 (R_l = 2).
    """

    def __init__(self, in_dim: int, out_dim: int, prefix_len: int = 2) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.prefix_len = prefix_len
        self.proj = nn.Linear(in_dim, prefix_len * out_dim, bias=True)

    @torch.no_grad()
    def init_manifold_preserving(self, slot_bias_std: float = 0.02) -> None:
        """Initialize converter as identity replication + small learned per-slot offset."""
        if self.in_dim == self.out_dim:
            eye = torch.eye(self.in_dim, device=self.proj.weight.device, dtype=self.proj.weight.dtype)
            self.proj.weight.copy_(eye.repeat(self.prefix_len, 1))
            if self.proj.bias is not None:
                nn.init.normal_(self.proj.bias, mean=0.0, std=slot_bias_std)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map (..., in_dim) -> (..., prefix_len, out_dim)."""
        out = self.proj(x)
        return out.reshape(*x.shape[:-1], self.prefix_len, self.out_dim)


class MultiTapContextConverter(nn.Module):
    """Multi-tap Context Converter U^(1): maps K encoder layer taps into R prefix vectors.

    Distributes `prefix_len = R` slots evenly across `num_taps = K` encoder taps (`R % K == 0`).
    Each tap passes through its own `RMSNorm(in_dim)` + `Linear(in_dim, (R // K) * out_dim)` and
    the resulting `(..., R // K, out_dim)` slices are concatenated along the prefix-slot axis.
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        prefix_len: int,
        num_taps: int,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if num_taps < 1 or prefix_len < 1 or prefix_len % num_taps != 0:
            raise ValueError(
                f"MultiTapContextConverter requires prefix_len ({prefix_len}) "
                f"divisible by num_taps ({num_taps}) >= 1"
            )
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.prefix_len = prefix_len
        self.num_taps = num_taps
        self.slots_per_tap = prefix_len // num_taps
        self.tap_norms = nn.ModuleList([RMSNorm(in_dim, eps=eps) for _ in range(num_taps)])
        self.tap_projs = nn.ModuleList(
            [nn.Linear(in_dim, self.slots_per_tap * out_dim, bias=True) for _ in range(num_taps)]
        )

    @torch.no_grad()
    def init_manifold_preserving(self, slot_bias_std: float = 0.02) -> None:
        """Initialize each tap as identity replication + small learned per-slot bias."""
        for norm, proj in zip(self.tap_norms, self.tap_projs):
            nn.init.ones_(norm.weight)
            if self.in_dim == self.out_dim:
                eye = torch.eye(self.in_dim, device=proj.weight.device, dtype=proj.weight.dtype)
                proj.weight.copy_(eye.repeat(self.slots_per_tap, 1))
                if proj.bias is not None:
                    nn.init.normal_(proj.bias, mean=0.0, std=slot_bias_std)

    def forward(self, taps: list[torch.Tensor] | tuple[torch.Tensor, ...]) -> torch.Tensor:
        """Map K tensors of shape (..., in_dim) -> (..., prefix_len, out_dim)."""
        if len(taps) != self.num_taps:
            raise ValueError(f"Expected {self.num_taps} taps, got {len(taps)}")
        slots = []
        for tap, norm, proj in zip(taps, self.tap_norms, self.tap_projs):
            out = proj(norm(tap))
            slots.append(out.reshape(*tap.shape[:-1], self.slots_per_tap, self.out_dim))
        return torch.cat(slots, dim=-2)


class _MTPDraftHead(nn.Module):
    """Residual RMSNorm + SwiGLU projection head: cat([base_norm(h), emb_norm(e)]) -> D."""

    def __init__(
        self,
        base_dim: int,
        emb_dim: int,
        out_dim: int,
        hidden_dim: int,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.base_norm = RMSNorm(base_dim, eps=eps)
        self.emb_norm = RMSNorm(emb_dim, eps=eps)
        self.base_proj: nn.Module = (
            nn.Identity() if base_dim == out_dim else nn.Linear(base_dim, out_dim, bias=False)
        )
        in_dim = base_dim + emb_dim
        self.gate_proj = nn.Linear(in_dim, hidden_dim, bias=False)
        self.up_proj = nn.Linear(in_dim, hidden_dim, bias=False)
        self.down_proj = nn.Linear(hidden_dim, out_dim, bias=False)
        nn.init.zeros_(self.down_proj.weight)

    def forward(self, base_h: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        fused = torch.cat([self.base_norm(base_h), self.emb_norm(emb)], dim=-1)
        delta = self.down_proj(F.silu(self.gate_proj(fused)) * self.up_proj(fused))
        return self.base_proj(base_h) + delta


class RecGenMTPDrafter(nn.Module):
    """Lightweight parallel MTP drafter for lossless in-block speculative decoding (KL = 0.0).

    Produces K future hidden states in ONE parallel step so `lm_head` executes as ONE batched
    M=K GEMM rather than K sequential M=1 reads:
      1. `draft_from_h0(h0, tok0_emb)` -> (..., K_h0, dec_dim) predicting [s_1, ..., s_{K_h0}]
         (for C=4, K_h0=2: predicts y_1, y_2; verifying [y_0, y_1_hat, y_2_hat] gives y_3 free).
      2. `draft_from_boundary(z_top, overlap_emb)` -> (..., K_bnd, dec_dim) predicting
         [s_0, ..., s_{K_bnd-1}] (for C=4, K_bnd=3: predicts y_0, y_1, y_2; a single parallel
         local decoder pass verifies all 3 and yields y_3 for free).
    """

    def __init__(
        self,
        dec_dim: int,
        top_dim: int,
        chunk_size: int,
        draft_steps: int,
        hidden_dim: int | None = None,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if draft_steps < 1 or draft_steps >= chunk_size:
            raise ValueError(
                f"draft_steps ({draft_steps}) must be in [1, chunk_size - 1={chunk_size - 1}]"
            )
        self.dec_dim = dec_dim
        self.top_dim = top_dim
        self.chunk_size = chunk_size
        self.draft_steps = draft_steps
        self.num_boundary_steps = min(draft_steps, chunk_size - 1)
        self.num_h0_steps = min(draft_steps, max(0, chunk_size - 2))
        self.hidden_dim = max(1, dec_dim // 2) if hidden_dim is None else int(hidden_dim)

        self.start_emb = nn.Parameter(torch.zeros(dec_dim))
        self.h0_heads = nn.ModuleList(
            [
                _MTPDraftHead(dec_dim, dec_dim, dec_dim, self.hidden_dim, eps=eps)
                for _ in range(self.num_h0_steps)
            ]
        )
        self.boundary_heads = nn.ModuleList(
            [
                _MTPDraftHead(top_dim, dec_dim, dec_dim, self.hidden_dim, eps=eps)
                for _ in range(self.num_boundary_steps)
            ]
        )

    def draft_from_h0(self, h0: torch.Tensor, tok0_emb: torch.Tensor) -> torch.Tensor:
        """Predict K_h0 future hidden states [s_1, ..., s_{K_h0}] in parallel."""
        if self.num_h0_steps == 0:
            return h0.new_empty((*h0.shape[:-1], 0, self.dec_dim))
        return torch.stack([head(h0, tok0_emb) for head in self.h0_heads], dim=-2)

    def draft_from_boundary(
        self,
        z_top: torch.Tensor,
        overlap_emb: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Predict K_boundary future hidden states [s_0, ..., s_{K_bnd-1}] in parallel."""
        if overlap_emb is None:
            overlap_emb = self.start_emb.to(dtype=z_top.dtype, device=z_top.device).expand(
                *z_top.shape[:-1], self.dec_dim
            )
        return torch.stack([head(z_top, overlap_emb) for head in self.boundary_heads], dim=-2)


class TokenEmbeddingAdapter(nn.Module):
    """Bridges raw token embeddings into the residual-stream norm/subspace of transplanted deep layers.

    Modes:
      - ``"linear"``: ``proj(norm(x))``
      - ``"swiglu_residual"``: ``proj(norm(x)) + down_proj(SiLU(gate_proj(u)) * up_proj(u))``
        where ``u`` is unit-RMS-normalized ``x`` (invariant to boundary gain calibration on ``norm``),
        hidden width is ``hidden_dim`` (default ``max(1, dim // 2)``), and ``down_proj`` is
        zero-initialized so step-0 behavior nests the calibrated linear baseline exactly.
    """

    def __init__(
        self,
        dim: int,
        eps: float = 1e-6,
        adapter_type: Literal["linear", "swiglu_residual"] = "linear",
        hidden_dim: int | None = None,
    ) -> None:
        super().__init__()
        if adapter_type not in ("linear", "swiglu_residual"):
            raise ValueError(f"Unsupported adapter_type: {adapter_type!r}")
        self.dim = dim
        self.eps = eps
        self.adapter_type = adapter_type
        self.norm = RMSNorm(dim, eps=eps)
        self.proj = nn.Linear(dim, dim, bias=True)
        if adapter_type == "swiglu_residual":
            h = max(1, dim // 2) if hidden_dim is None else int(hidden_dim)
            if h <= 0:
                raise ValueError(f"hidden_dim must be positive, got {h}")
            self.hidden_dim: int | None = h
            self.gate_proj: nn.Linear | None = nn.Linear(dim, h, bias=False)
            self.up_proj: nn.Linear | None = nn.Linear(dim, h, bias=False)
            self.down_proj: nn.Linear | None = nn.Linear(h, dim, bias=False)
        else:
            self.hidden_dim = None
            self.gate_proj = None
            self.up_proj = None
            self.down_proj = None
        self.init_identity()

    @torch.no_grad()
    def init_identity(self) -> None:
        nn.init.ones_(self.norm.weight)
        nn.init.eye_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)
        if self.down_proj is not None:
            nn.init.zeros_(self.down_proj.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.adapter_type == "linear":
            return self.proj(self.norm(x))
        assert self.gate_proj is not None and self.up_proj is not None and self.down_proj is not None
        orig_dtype = x.dtype
        x_f32 = x.float()
        inv_rms = torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + self.norm.eps)
        x_unit = x_f32 * inv_rms
        normed = (x_unit * self.norm.weight.float()).to(orig_dtype)
        u = x_unit.to(orig_dtype)
        base = self.proj(normed)
        residual = self.down_proj(F.silu(self.gate_proj(u)) * self.up_proj(u))
        return base + residual
