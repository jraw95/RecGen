"""Memory-efficient tiled linear Cross-Entropy + Top-K/Tail Bucket & Dense KD losses.

Avoids materializing full (N, V) FP32 vocabulary tensors (296 MiB/array at N=511, V=151,936;
7.58 GiB/array at N=8190, V=248,320). Processes `tile_size` positions at a time and computes
exact analytic gradients in the same pass, saving only the (N, D) hidden gradient tensor for
autograd backward.

Includes:
  - Numerically centered FP32 log-softmax for both student and teacher (safe for arbitrary offsets).
  - Positive-support KL masking (safe for zero teacher probabilities / -inf teacher logits).
  - Safe mixed-tail backward in bucket KD (no inf * 0 NaN poisoning).
  - Compiled T=1 dense CE+KL / KL-only fusion + joint-head projection for frozen identical heads.
"""

from __future__ import annotations

import math
from typing import Callable

import torch
import torch.nn.functional as F


def _dense_t1_ce_kl_eager(
    z: torch.Tensor,
    t_z: torch.Tensor,
    target: torch.Tensor,
    ce_w: torch.Tensor,
    kl_w: torch.Tensor,
    inv_n: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    zf = z.float()
    zf = zf - zf.amax(dim=-1, keepdim=True)
    log_q = F.log_softmax(zf, dim=-1)

    tzf = t_z.float()
    t_max = tzf.amax(dim=-1, keepdim=True)
    tzf = tzf - torch.where(torch.isfinite(t_max), t_max, torch.zeros_like(t_max))
    log_p = F.log_softmax(tzf, dim=-1)
    p = log_p.exp()

    idx = target.unsqueeze(1)
    ce = -log_q.gather(1, idx).sum()
    kl = torch.where(p > 0.0, p * (log_p - log_q), torch.zeros_like(p)).sum()
    q = log_q.exp()
    dz = (ce_w + kl_w) * q - kl_w * p
    dz = dz.scatter_add(1, idx, (-ce_w).expand(idx.shape))
    return ce, kl, (dz * inv_n).to(z.dtype)


def _dense_t1_kl_only_eager(
    z: torch.Tensor,
    t_z: torch.Tensor,
    kl_w: torch.Tensor,
    inv_n: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    zf = z.float()
    zf = zf - zf.amax(dim=-1, keepdim=True)
    log_q = F.log_softmax(zf, dim=-1)

    tzf = t_z.float()
    t_max = tzf.amax(dim=-1, keepdim=True)
    tzf = tzf - torch.where(torch.isfinite(t_max), t_max, torch.zeros_like(t_max))
    log_p = F.log_softmax(tzf, dim=-1)
    p = log_p.exp()

    kl = torch.where(p > 0.0, p * (log_p - log_q), torch.zeros_like(p)).sum()
    dz = kl_w * (log_q.exp() - p)
    return kl, (dz * inv_n).to(z.dtype)


_COMPILED_CACHE: dict[str, Callable | None] = {}


def _get_compiled_t1(kind: str, dynamic: bool) -> Callable | None:
    key = f"{kind}_{'dyn' if dynamic else 'static'}"
    if key in _COMPILED_CACHE:
        return _COMPILED_CACHE[key]
    fn = _dense_t1_ce_kl_eager if kind == "ce_kl" else _dense_t1_kl_only_eager
    try:
        compiled = torch.compile(fn, fullgraph=True, dynamic=dynamic)
    except Exception:
        compiled = None
    _COMPILED_CACHE[key] = compiled
    return compiled


def _empty_loss_result(
    hiddens: torch.Tensor,
    lm_head_weight: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return a graph-connected zero combined loss plus separate detached metric zeros for N=0."""
    combined = hiddens[:0].sum().float() + lm_head_weight[:0].sum().float()
    zero_ce = torch.zeros((), device=hiddens.device, dtype=torch.float32)
    zero_kl = torch.zeros((), device=hiddens.device, dtype=torch.float32)
    return combined, zero_ce, zero_kl


def _log1mexp_neg(x: torch.Tensor) -> torch.Tensor:
    """Compute log(1 - exp(x)) accurately in FP32 for x <= 0 (returns -inf at x >= 0)."""
    x_clamped = x.clamp(max=0.0)
    ln2 = 0.6931471805599453
    use_expm1 = x_clamped > -ln2
    branch_small = torch.log1p(-torch.where(use_expm1, torch.zeros_like(x_clamped), x_clamped).exp())
    neg_expm1 = -torch.expm1(torch.where(use_expm1, x_clamped, torch.full_like(x_clamped, -ln2)))
    branch_large = torch.where(
        neg_expm1 > 0.0,
        neg_expm1.clamp(min=1e-45).log(),
        torch.full_like(neg_expm1, float("-inf")),
    )
    return torch.where(use_expm1, branch_large, branch_small)


class _TiledLinearCEBucketKDFn(torch.autograd.Function):
    @staticmethod
    def forward(  # type: ignore[override]
        ctx,
        hiddens: torch.Tensor,  # (N, D)
        weight: torch.Tensor,  # (V, D)
        targets: torch.Tensor,  # (N,) int64 in [0, V)
        topk_ids: torch.Tensor | None,  # (N, K) int32/int64
        topk_logprobs: torch.Tensor | None,  # (N, K) fp16/fp32
        log_tail: torch.Tensor | None,  # (N,) fp32
        ce_weight: float,
        kl_weight: float,
        temperature: float,
        tile_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        n_rows, _d_dim = hiddens.shape
        device = hiddens.device
        need_h_grad = hiddens.requires_grad
        need_w_grad = weight.requires_grad
        need_grad = need_h_grad or need_w_grad

        if n_rows == 0:
            zero_c = torch.zeros((), device=device, dtype=torch.float32)
            zero_ce = torch.zeros((), device=device, dtype=torch.float32)
            zero_kl = torch.zeros((), device=device, dtype=torch.float32)
            ctx.save_for_backward(
                torch.empty_like(hiddens) if need_h_grad else None,
                torch.zeros_like(weight) if need_w_grad else None,
            )
            ctx.need_h_grad = need_h_grad
            ctx.need_w_grad = need_w_grad
            ctx.weight_dtype = weight.dtype
            ctx.mark_non_differentiable(zero_ce, zero_kl)
            return zero_c, zero_ce, zero_kl

        inv_n = 1.0 / float(n_rows)
        temp = float(temperature)
        use_kd = (
            (kl_weight > 0.0)
            and (topk_ids is not None)
            and (topk_logprobs is not None)
            and (log_tail is not None)
        )
        ce_sum = torch.zeros((), device=device, dtype=torch.float32)
        kl_sum = torch.zeros((), device=device, dtype=torch.float32)

        d_h = torch.empty_like(hiddens) if need_h_grad else None
        d_w = torch.zeros(weight.shape, device=device, dtype=torch.float32) if need_w_grad else None

        w_dtype = weight.dtype
        step = max(1, int(tile_size))

        with torch.no_grad():
            for start in range(0, n_rows, step):
                end = min(n_rows, start + step)
                m = end - start
                h_tile = hiddens[start:end]
                h_w = h_tile.to(w_dtype) if h_tile.dtype != w_dtype else h_tile
                z = F.linear(h_w, weight).float()  # (m, V)
                # Center student logits in FP32 to prevent catastrophic cancellation under large offsets.
                z.sub_(z.amax(dim=-1, keepdim=True))
                lse_1 = torch.logsumexp(z, dim=-1, keepdim=True)  # (m, 1)
                z.sub_(lse_1)  # z now holds log_q_1 in-place!
                t_tile = targets[start:end].long()
                if ce_weight > 0.0:
                    ce_sum.add_(-z.gather(1, t_tile.unsqueeze(1)).squeeze(1).sum())

                d_z: torch.Tensor | None = None

                if not use_kd:
                    if need_grad and ce_weight > 0.0:
                        z.exp_()
                        z.scatter_add_(
                            1,
                            t_tile.unsqueeze(1),
                            torch.full((m, 1), -1.0, device=device, dtype=torch.float32),
                        )
                        z.mul_(ce_weight * inv_n)
                        d_z = z
                else:
                    assert topk_ids is not None and topk_logprobs is not None and log_tail is not None
                    if temp == 1.0:
                        log_q = z
                    else:
                        log_q = z / temp
                        lse_t = torch.logsumexp(log_q, dim=-1, keepdim=True)
                        log_q.sub_(lse_t)

                    idx = topk_ids[start:end].long()  # (m, K)
                    k_dim = idx.shape[1]
                    vocab_dim = log_q.shape[1]
                    log_q_top = log_q.gather(1, idx)  # (m, K)

                    # O(K) exact tail log-mass via log1mexp on normal rows; exact masked fallback ONLY on
                    # ultra-confident rows (lse_top > -1e-3, where 1 - q_top loses FP32 bits or underflows).
                    if k_dim < vocab_dim:
                        lse_top = torch.logsumexp(log_q_top, dim=-1)  # (m,)
                        rare_mask = lse_top > -1e-3
                        has_rare = bool(rare_mask.any().item())
                        log_q_tail = _log1mexp_neg(lse_top)
                        if has_rare:
                            rare_idx = torch.nonzero(rare_mask, as_tuple=False).squeeze(-1)
                            log_q_rare = log_q.index_select(0, rare_idx)
                            idx_rare = idx.index_select(0, rare_idx)
                            z_masked_rare = log_q_rare.clone()
                            z_masked_rare.scatter_(1, idx_rare, float("-inf"))
                            lse_tail_rare = torch.logsumexp(z_masked_rare, dim=-1)
                            log_q_tail = log_q_tail.clone()
                            log_q_tail.index_copy_(0, rare_idx, lse_tail_rare)
                        else:
                            rare_idx = log_q_rare = idx_rare = z_masked_rare = lse_tail_rare = None
                    else:
                        rare_mask = torch.zeros((m,), device=device, dtype=torch.bool)
                        has_rare = False
                        rare_idx = log_q_rare = idx_rare = z_masked_rare = lse_tail_rare = None
                        log_q_tail = torch.full((m,), float("-inf"), device=device, dtype=torch.float32)

                    # Normalize cached teacher head+tail distribution in FP32 on read.
                    lp_top = topk_logprobs[start:end].float()
                    lp_tail = log_tail[start:end].float()
                    has_tail = (
                        (k_dim < vocab_dim)
                        & torch.isfinite(lp_tail)
                        & torch.isfinite(log_q_tail)
                    )
                    lp_tail_safe = torch.where(
                        has_tail, lp_tail, torch.full_like(lp_tail, float("-inf"))
                    )
                    lp_all = torch.cat([lp_top, lp_tail_safe.unsqueeze(1)], dim=1)  # (m, K+1)
                    lp_lse = torch.logsumexp(lp_all, dim=-1, keepdim=True)
                    if not bool(torch.isfinite(lp_lse).all().item()):
                        raise ValueError(
                            "Teacher distribution contains a row with zero total probability mass (non-finite logsumexp)."
                        )
                    lp_norm = lp_all - lp_lse
                    lp_top_n = lp_norm[:, :k_dim]
                    lp_tail_n = lp_norm[:, k_dim]
                    p_top = lp_top_n.exp()
                    p_tail = torch.where(has_tail, lp_tail_n.exp(), torch.zeros_like(lp_tail_n))

                    # Sum KL strictly over positive teacher support (eliminates 0 * (-inf) NaNs).
                    pos_head = p_top > 0.0
                    kl_head = torch.where(
                        pos_head,
                        p_top * (lp_top_n - log_q_top),
                        torch.zeros_like(p_top),
                    ).sum(dim=-1)
                    pos_tail = has_tail & (p_tail > 0.0)
                    kl_tail = torch.where(
                        pos_tail,
                        p_tail * (lp_tail_n - log_q_tail),
                        torch.zeros_like(p_tail),
                    )
                    kl_sum.add_((temp * temp) * (kl_head + kl_tail).sum())

                    if need_grad:
                        # Exact algebraic Bucket-KL identity:
                        # For m not in S: dL_kl/dz_m = T * (1 - p_tail / q_tail) * q_m = T * alpha * q_m
                        # For m in S:     dL_kl/dz_m = T * (q_m - p_m) = T * alpha * q_m + T * ((1 - alpha) * q_m - p_m)
                        # Reduces T=1 memory from 8 full (m, V) FP32 buffers + 3 exp() to 1 buffer + 1 exp()!
                        normal_tail = has_tail & (~rare_mask)
                        q_tail_safe = torch.where(
                            normal_tail,
                            log_q_tail.exp().clamp(min=1e-12),
                            torch.ones_like(log_q_tail),
                        )
                        tail_ratio = torch.where(
                            normal_tail,
                            p_tail / q_tail_safe,
                            torch.zeros_like(p_tail),
                        )
                        alpha = 1.0 - tail_ratio  # (m,)

                        log_q.exp_()  # in-place q_t (and q_1 when temp == 1.0)
                        q_top = log_q.gather(1, idx)
                        if temp == 1.0:
                            log_q.mul_(((ce_weight + kl_weight * alpha) * inv_n).unsqueeze(1))
                            head_corr = (kl_weight * inv_n) * (tail_ratio.unsqueeze(1) * q_top - p_top)
                            log_q.scatter_add_(1, idx, head_corr)
                            if ce_weight > 0.0:
                                log_q.scatter_add_(
                                    1,
                                    t_tile.unsqueeze(1),
                                    torch.full((m, 1), -ce_weight * inv_n, device=device, dtype=torch.float32),
                                )
                            if has_rare:
                                assert (
                                    rare_idx is not None
                                    and log_q_rare is not None
                                    and idx_rare is not None
                                    and z_masked_rare is not None
                                    and lse_tail_rare is not None
                                )
                                d_rare = log_q_rare.exp().mul_((ce_weight + kl_weight) * inv_n)
                                has_tail_r = has_tail.index_select(0, rare_idx)
                                p_tail_r = p_tail.index_select(0, rare_idx)
                                p_top_r = p_top.index_select(0, rare_idx)
                                safe_lse_r = torch.where(
                                    has_tail_r, lse_tail_rare, torch.zeros_like(lse_tail_rare)
                                ).unsqueeze(1)
                                z_tail_r = torch.where(
                                    has_tail_r.unsqueeze(1),
                                    z_masked_rare - safe_lse_r,
                                    torch.full_like(z_masked_rare, float("-inf")),
                                )
                                d_rare.sub_(z_tail_r.exp().mul_((p_tail_r * (kl_weight * inv_n)).unsqueeze(1)))
                                d_rare.scatter_add_(1, idx_rare, p_top_r * (-kl_weight * inv_n))
                                if ce_weight > 0.0:
                                    t_rare = t_tile.index_select(0, rare_idx).unsqueeze(1)
                                    d_rare.scatter_add_(
                                        1,
                                        t_rare,
                                        torch.full(
                                            (rare_idx.shape[0], 1),
                                            -ce_weight * inv_n,
                                            device=device,
                                            dtype=torch.float32,
                                        ),
                                    )
                                log_q.index_copy_(0, rare_idx, d_rare)
                                del d_rare, z_tail_r
                            d_z = log_q
                        else:
                            kl_scale = kl_weight * temp * inv_n
                            log_q.mul_((kl_scale * alpha).unsqueeze(1))
                            head_corr = kl_scale * (tail_ratio.unsqueeze(1) * q_top - p_top)
                            log_q.scatter_add_(1, idx, head_corr)
                            if has_rare:
                                assert (
                                    rare_idx is not None
                                    and log_q_rare is not None
                                    and idx_rare is not None
                                    and z_masked_rare is not None
                                    and lse_tail_rare is not None
                                )
                                d_rare = log_q_rare.exp().mul_(kl_scale)
                                has_tail_r = has_tail.index_select(0, rare_idx)
                                p_tail_r = p_tail.index_select(0, rare_idx)
                                p_top_r = p_top.index_select(0, rare_idx)
                                safe_lse_r = torch.where(
                                    has_tail_r, lse_tail_rare, torch.zeros_like(lse_tail_rare)
                                ).unsqueeze(1)
                                z_tail_r = torch.where(
                                    has_tail_r.unsqueeze(1),
                                    z_masked_rare - safe_lse_r,
                                    torch.full_like(z_masked_rare, float("-inf")),
                                )
                                d_rare.sub_(z_tail_r.exp().mul_((p_tail_r * kl_scale).unsqueeze(1)))
                                d_rare.scatter_add_(1, idx_rare, p_top_r * (-kl_scale))
                                log_q.index_copy_(0, rare_idx, d_rare)
                                del d_rare, z_tail_r
                            if ce_weight > 0.0:
                                z.exp_()
                                z.scatter_add_(
                                    1,
                                    t_tile.unsqueeze(1),
                                    torch.full((m, 1), -1.0, device=device, dtype=torch.float32),
                                )
                                log_q.add_(z, alpha=ce_weight * inv_n)
                            d_z = log_q
                        del q_top, head_corr
                    if z_masked_rare is not None:
                        del z_masked_rare, log_q_rare

                if d_z is not None:
                    d_z_w = d_z.to(w_dtype)
                    if d_h is not None:
                        d_h[start:end].copy_((d_z_w @ weight).to(d_h.dtype))
                    if d_w is not None:
                        d_w.add_((d_z_w.t() @ h_w).float())
                    del d_z, d_z_w
                elif need_grad:
                    if d_h is not None:
                        d_h[start:end].zero_()
                del z

        ce_mean = ce_sum * inv_n
        kl_mean = kl_sum * inv_n
        combined = ce_weight * ce_mean + kl_weight * kl_mean

        ctx.save_for_backward(d_h, d_w)
        ctx.need_h_grad = need_h_grad
        ctx.need_w_grad = need_w_grad
        ctx.weight_dtype = weight.dtype
        ce_det = ce_mean.detach()
        kl_det = kl_mean.detach()
        ctx.mark_non_differentiable(ce_det, kl_det)
        return combined, ce_det, kl_det

    @staticmethod
    def backward(ctx, grad_combined: torch.Tensor, _grad_ce: torch.Tensor, _grad_kl: torch.Tensor):  # type: ignore[override]
        d_h, d_w = ctx.saved_tensors
        grad_h = None
        grad_w = None
        if ctx.need_h_grad and d_h is not None:
            grad_h = d_h * grad_combined.to(d_h.dtype)
        if ctx.need_w_grad and d_w is not None:
            grad_w = (d_w * grad_combined.float()).to(dtype=ctx.weight_dtype)
        return grad_h, grad_w, None, None, None, None, None, None, None, None


class _TiledLinearDenseCEKDFn(torch.autograd.Function):
    """Tiled linear CE + exact dense forward KL when teacher logits (or teacher hiddens + head) are online."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx,
        hiddens: torch.Tensor,  # (N, D)
        weight: torch.Tensor,  # (V, D)
        targets: torch.Tensor,  # (N,) int64
        teacher_logits: torch.Tensor | None,  # (N, V) optional
        teacher_hiddens: torch.Tensor | None,  # (N, D_t) optional
        teacher_weight: torch.Tensor | None,  # (V, D_t) optional
        ce_weight: float,
        kl_weight: float,
        temperature: float,
        tile_size: int,
        shared_head: bool,
        compile_t1: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        n_rows = hiddens.shape[0]
        device = hiddens.device
        need_h_grad = hiddens.requires_grad
        need_w_grad = weight.requires_grad
        need_grad = need_h_grad or need_w_grad

        if n_rows == 0:
            zero_c = torch.zeros((), device=device, dtype=torch.float32)
            zero_ce = torch.zeros((), device=device, dtype=torch.float32)
            zero_kl = torch.zeros((), device=device, dtype=torch.float32)
            ctx.save_for_backward(
                torch.empty_like(hiddens) if need_h_grad else None,
                torch.zeros_like(weight) if need_w_grad else None,
            )
            ctx.need_h_grad = need_h_grad
            ctx.need_w_grad = need_w_grad
            ctx.weight_dtype = weight.dtype
            ctx.mark_non_differentiable(zero_ce, zero_kl)
            return zero_c, zero_ce, zero_kl

        inv_n = 1.0 / float(n_rows)
        temp = float(temperature)
        use_kd = (kl_weight > 0.0) and (
            teacher_logits is not None or (teacher_hiddens is not None and teacher_weight is not None)
        )
        ce_sum = torch.zeros((), device=device, dtype=torch.float32)
        kl_sum = torch.zeros((), device=device, dtype=torch.float32)

        d_h = torch.empty_like(hiddens) if need_h_grad else None
        d_w = torch.zeros(weight.shape, device=device, dtype=torch.float32) if need_w_grad else None
        w_dtype = weight.dtype
        step = max(1, int(tile_size))

        # Joint-head optimization (astra7 Patch 3): fuse student + teacher projection into one GEMM
        # when both use identical frozen head weights (verified once outside timed steps, or identical storage).
        use_joint_head = False
        if use_kd and teacher_logits is None and teacher_hiddens is not None and teacher_weight is not None:
            same_storage = (
                teacher_weight is weight
                or (
                    teacher_weight.data_ptr() == weight.data_ptr()
                    and teacher_weight.shape == weight.shape
                    and teacher_weight.stride() == weight.stride()
                    and teacher_weight.dtype == weight.dtype
                )
            )
            if shared_head and need_w_grad and not same_storage:
                raise ValueError(
                    "shared_head=True requires a frozen lm_head or teacher_lm_head_weight sharing exact storage."
                )
            if (shared_head or same_storage) and teacher_hiddens.shape[-1] == hiddens.shape[-1]:
                use_joint_head = True

        # Fast fused T=1 path (astra7 Patch 2): single student exp, centered logits, zero-prob-safe KL.
        can_fast_t1 = use_kd and (temp == 1.0) and need_grad
        use_compiled_t1 = can_fast_t1 and compile_t1 and (device.type == "cuda")
        if can_fast_t1:
            ce_w_t = torch.tensor(ce_weight, device=device, dtype=torch.float32)
            kl_w_t = torch.tensor(kl_weight, device=device, dtype=torch.float32)
            inv_n_t = torch.tensor(inv_n, device=device, dtype=torch.float32)
        else:
            ce_w_t = kl_w_t = inv_n_t = None

        with torch.no_grad():
            for start in range(0, n_rows, step):
                end = min(n_rows, start + step)
                m = end - start
                h_tile = hiddens[start:end]
                h_w = h_tile.to(w_dtype) if h_tile.dtype != w_dtype else h_tile
                t_tile = targets[start:end].long()

                if use_joint_head:
                    assert teacher_hiddens is not None
                    th = teacher_hiddens[start:end]
                    if th.dtype != w_dtype:
                        th = th.to(w_dtype)
                    z_all = F.linear(torch.cat([h_w, th], dim=0), weight)
                    z_raw, t_z_raw = z_all.split(m, dim=0)
                    del z_all
                else:
                    z_raw = F.linear(h_w, weight)
                    t_z_raw = None
                    if use_kd:
                        if teacher_logits is not None:
                            t_z_raw = teacher_logits[start:end]
                        else:
                            assert teacher_hiddens is not None and teacher_weight is not None
                            th = teacher_hiddens[start:end]
                            if th.dtype != teacher_weight.dtype:
                                th = th.to(teacher_weight.dtype)
                            t_z_raw = F.linear(th, teacher_weight)

                if can_fast_t1:
                    assert t_z_raw is not None and ce_w_t is not None and kl_w_t is not None and inv_n_t is not None
                    if teacher_logits is not None:
                        t_row_max = t_z_raw.float().amax(dim=-1)
                        if not bool(torch.isfinite(t_row_max).all().item()):
                            raise ValueError(
                                "Teacher logits contain a row with no finite entries (zero total probability mass)."
                            )
                    if ce_weight > 0.0:
                        fn = (
                            _get_compiled_t1("ce_kl", dynamic=(m != step))
                            if use_compiled_t1
                            else None
                        ) or _dense_t1_ce_kl_eager
                        ce_t, kl_t, d_z_w = fn(z_raw, t_z_raw, t_tile, ce_w_t, kl_w_t, inv_n_t)
                        ce_sum.add_(ce_t)
                        kl_sum.add_(kl_t)
                    else:
                        fn = (
                            _get_compiled_t1("kl_only", dynamic=(m != step))
                            if use_compiled_t1
                            else None
                        ) or _dense_t1_kl_only_eager
                        kl_t, d_z_w = fn(z_raw, t_z_raw, kl_w_t, inv_n_t)
                        kl_sum.add_(kl_t)
                    if d_h is not None:
                        d_h[start:end].copy_((d_z_w @ weight).to(d_h.dtype))
                    if d_w is not None:
                        d_w.add_((d_z_w.t() @ h_w).float())
                    del z_raw, t_z_raw, d_z_w
                    continue

                # Generic path: arbitrary temperature, CE-only, or no-grad evaluation.
                z = z_raw.float()
                del z_raw
                z.sub_(z.amax(dim=-1, keepdim=True))
                lse_1 = torch.logsumexp(z, dim=-1, keepdim=True)
                log_q_1 = z - lse_1
                if ce_weight > 0.0:
                    ce_sum.add_(-log_q_1.gather(1, t_tile.unsqueeze(1)).squeeze(1).sum())

                d_z = torch.zeros_like(z) if need_grad else None
                if ce_weight > 0.0 and d_z is not None:
                    prob_1 = log_q_1.exp()
                    prob_1.scatter_add_(
                        1,
                        t_tile.unsqueeze(1),
                        torch.full((m, 1), -1.0, device=device, dtype=torch.float32),
                    )
                    d_z.add_(prob_1, alpha=ce_weight * inv_n)
                    del prob_1

                if use_kd:
                    assert t_z_raw is not None
                    t_z = t_z_raw.float()
                    del t_z_raw
                    t_max = t_z.amax(dim=-1, keepdim=True)
                    if not bool(torch.isfinite(t_max).all().item()):
                        raise ValueError(
                            "Teacher logits contain a row with no finite entries (zero total probability mass)."
                        )
                    t_z = t_z - t_max

                    if temp == 1.0:
                        log_q = log_q_1
                        log_p = F.log_softmax(t_z, dim=-1)
                    else:
                        log_q = F.log_softmax(z / temp, dim=-1)
                        log_p = F.log_softmax(t_z / temp, dim=-1)
                    p = log_p.exp()
                    kl_terms = torch.where(p > 0.0, p * (log_p - log_q), torch.zeros_like(p))
                    kl_sum.add_((temp * temp) * kl_terms.sum())
                    if d_z is not None:
                        q = log_q.exp()
                        d_z.add_(q - p, alpha=kl_weight * temp * inv_n)
                        del q
                    del t_z, log_q, log_p, p, kl_terms

                if d_z is not None:
                    d_z_w = d_z.to(w_dtype)
                    if d_h is not None:
                        d_h[start:end].copy_((d_z_w @ weight).to(d_h.dtype))
                    if d_w is not None:
                        d_w.add_((d_z_w.t() @ h_w).float())
                    del d_z, d_z_w
                del z, log_q_1

        ce_mean = ce_sum * inv_n
        kl_mean = kl_sum * inv_n
        combined = ce_weight * ce_mean + kl_weight * kl_mean
        ctx.save_for_backward(d_h, d_w)
        ctx.need_h_grad = need_h_grad
        ctx.need_w_grad = need_w_grad
        ctx.weight_dtype = weight.dtype
        ce_det = ce_mean.detach()
        kl_det = kl_mean.detach()
        ctx.mark_non_differentiable(ce_det, kl_det)
        return combined, ce_det, kl_det

    @staticmethod
    def backward(ctx, grad_combined: torch.Tensor, _grad_ce: torch.Tensor, _grad_kl: torch.Tensor):  # type: ignore[override]
        d_h, d_w = ctx.saved_tensors
        grad_h = None
        grad_w = None
        if ctx.need_h_grad and d_h is not None:
            grad_h = d_h * grad_combined.to(d_h.dtype)
        if ctx.need_w_grad and d_w is not None:
            grad_w = (d_w * grad_combined.float()).to(dtype=ctx.weight_dtype)
        return grad_h, grad_w, None, None, None, None, None, None, None, None, None, None


class _IndexedLogits(torch.autograd.Function):
    """Bound temporary storage to a chunk of gathered weights, even during backward."""

    @staticmethod
    def forward(ctx, h, w, ids):
        ctx.save_for_backward(h, w, ids)
        ctx.rows = max(1, (4 << 20) // (ids.size(1) * w.size(1)))
        out = h.new_empty(ids.shape, dtype=torch.float32)
        for start in range(0, len(h), ctx.rows):
            sl = slice(start, start + ctx.rows)
            out[sl] = (w[ids[sl]].float() * h[sl, None].float()).sum(-1)
        return out

    @staticmethod
    def backward(ctx, grad):
        h, w, ids = ctx.saved_tensors
        dh = torch.empty_like(h) if ctx.needs_input_grad[0] else None
        dw = torch.zeros_like(w, dtype=torch.float32) if ctx.needs_input_grad[1] else None
        for start in range(0, len(h), ctx.rows):
            sl = slice(start, start + ctx.rows)
            g = grad[sl, :, None]
            if dh is not None:
                dh[sl] = (g * w[ids[sl]].float()).sum(1)
            if dw is not None:
                delta = g * h[sl, None].float()
                dw.index_add_(0, ids[sl].flatten(), delta.flatten(0, 1))
        return dh, None if dw is None else dw.to(w.dtype), None


def _cce_bucket_kd(h, w, targets, ids, lp, tail, ce_weight, kl_weight, tile_size, linear_ce):
    """Use CCE's differentiable LSE for the dense term and indexed dots for the rest."""
    ids = ids.long()
    x = h.to(w.dtype)
    from inspect import signature
    options = dict(reduction="none", filter_eps=None, impl="cce")
    if "return_lse" in signature(linear_ce).parameters:
        ce, lse = linear_ce(x, w, targets.long(), return_lse=True, **options)
    else:
        # Older CCE releases expose only CE = LSE - z_target.
        ce = linear_ce(x, w, targets.long(), **options)
        lse = ce + _IndexedLogits.apply(x, w, targets.long()[:, None]).squeeze(1)
    top = _IndexedLogits.apply(x, w, ids)
    with torch.no_grad():
        log_q = top - lse.float()[:, None]
        mass = torch.logsumexp(log_q, -1)
        rare = mass > -1e-3
        log_tail = _log1mexp_neg(mass.masked_fill(rare, -1.0))
        tail = tail.float().masked_fill(~torch.isfinite(tail), -torch.inf)
        teacher = torch.cat((lp.float(), tail[:, None]), -1)
        norm = torch.logsumexp(teacher, -1, keepdim=True)
        if not torch.isfinite(norm).all():
            raise ValueError("Teacher distribution contains a row with zero total probability mass.")
        log_p = teacher - norm
        p = log_p.exp()
        diff = log_p - torch.cat((log_q, log_tail[:, None]), -1)
        kl = torch.where(p > 0, p * diff, 0).sum(-1)
        ratio = p[:, -1] * (-log_tail).exp()
        alpha = (1 - ratio).masked_fill(rare, 0)
        correction = (ratio[:, None] * log_q.exp() - p[:, :-1]).masked_fill(rare[:, None], 0)
        kl.masked_fill_(rare, 0)

    # Supply dKL/dLSE = alpha and dKL/dz_top = (1-alpha)q_top - p_top.
    # Subtract before scaling to preserve the forward value even for large ratios.
    kd = kl + alpha * (lse - lse.detach()) + (correction * (top - top.detach())).sum(-1)
    ce = ce.masked_fill(rare, 0) if ce_weight > 0 else torch.zeros_like(ce)
    loss = (ce_weight * ce + kl_weight * kd).mean()
    ce_mean, kl_mean = ce.detach().mean(), kl.mean()
    if rare.any():
        idx = rare.nonzero().flatten()
        exact, exact_ce, exact_kl = _TiledLinearCEBucketKDFn.apply(
            h[idx], w, targets[idx], ids[idx], lp[idx], tail[idx],
            ce_weight, kl_weight, 1.0, tile_size,
        )
        fraction = len(idx) / len(h)
        loss = loss + fraction * exact
        ce_mean = ce_mean + fraction * exact_ce
        kl_mean = kl_mean + fraction * exact_kl
    return loss, ce_mean, kl_mean


def tiled_linear_ce_bucket_kd(
    hiddens: torch.Tensor,
    lm_head_weight: torch.Tensor,
    targets: torch.Tensor,
    topk_ids: torch.Tensor | None = None,
    topk_logprobs: torch.Tensor | None = None,
    log_tail: torch.Tensor | None = None,
    ce_weight: float = 1.0,
    kl_weight: float = 0.5,
    temperature: float = 1.0,
    tile_size: int = 32,
    use_cce: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute exact CE + top-K/tail bucket KD via tiled lm_head projection.

    Args:
        hiddens: (N, D) valid shifted student post-final-norm hiddens.
        lm_head_weight: (V, D) output projection weight.
        targets: (N,) valid target token IDs (no -100 entries).
        topk_ids: optional (N, K) cached teacher top-K token IDs.
        topk_logprobs: optional (N, K) cached teacher top-K log-probabilities at `temperature`.
        log_tail: optional (N,) cached FP32 log tail probability mass at `temperature`.
    Returns:
        (combined_loss, ce_loss_detached, kl_loss_detached)
    """
    if not math.isfinite(temperature) or temperature <= 0.0:
        raise ValueError(f"temperature must be finite and > 0, got {temperature}")
    if tile_size <= 0:
        raise ValueError(f"tile_size must be >= 1, got {tile_size}")
    if hiddens.shape[0] == 0:
        return _empty_loss_result(hiddens, lm_head_weight)
    if (use_cce and hiddens.is_cuda and temperature == 1 and kl_weight > 0
            and lm_head_weight.dtype in (torch.float16, torch.bfloat16)
            and topk_ids is not None and 0 < topk_ids.size(1) < len(lm_head_weight)
            and topk_logprobs is not None and log_tail is not None):
        try:
            from cut_cross_entropy import linear_cross_entropy
        except ImportError:
            pass
        else:
            return _cce_bucket_kd(
                hiddens, lm_head_weight, targets, topk_ids, topk_logprobs, log_tail,
                ce_weight, kl_weight, tile_size, linear_cross_entropy,
            )
    return _TiledLinearCEBucketKDFn.apply(
        hiddens,
        lm_head_weight,
        targets,
        topk_ids,
        topk_logprobs,
        log_tail,
        float(ce_weight),
        float(kl_weight),
        float(temperature),
        int(tile_size),
    )


def tiled_linear_dense_ce_kd(
    hiddens: torch.Tensor,
    lm_head_weight: torch.Tensor,
    targets: torch.Tensor,
    teacher_logits: torch.Tensor | None = None,
    teacher_hiddens: torch.Tensor | None = None,
    teacher_lm_head_weight: torch.Tensor | None = None,
    ce_weight: float = 1.0,
    kl_weight: float = 0.5,
    temperature: float = 1.0,
    tile_size: int = 32,
    shared_head: bool = False,
    compile_t1: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute exact CE + dense forward KL via tiled lm_head projection.

    When `shared_head=True` (verified once outside timed loops that `lm_head_weight` and
    `teacher_lm_head_weight` are identical frozen tensors), projects student and teacher
    hiddens in a single joint GEMM per tile (33% fewer head weight reads).
    When `temperature == 1.0` on CUDA/ROCm with `compile_t1=True`, uses a compiled
    single-pass T=1 dense loss body.
    """
    if not math.isfinite(temperature) or temperature <= 0.0:
        raise ValueError(f"temperature must be finite and > 0, got {temperature}")
    if tile_size <= 0:
        raise ValueError(f"tile_size must be >= 1, got {tile_size}")
    if hiddens.shape[0] == 0:
        return _empty_loss_result(hiddens, lm_head_weight)
    return _TiledLinearDenseCEKDFn.apply(
        hiddens,
        lm_head_weight,
        targets,
        teacher_logits,
        teacher_hiddens,
        teacher_lm_head_weight,
        float(ce_weight),
        float(kl_weight),
        float(temperature),
        int(tile_size),
        bool(shared_head),
        bool(compile_t1),
    )
