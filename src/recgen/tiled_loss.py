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

from functools import lru_cache
from inspect import signature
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


def _validate_mass(value):
    valid = torch.isfinite(value).all()
    message = "Teacher distribution contains a row with zero total probability mass."
    if value.is_cuda:
        torch._assert_async(valid, message)
    elif not valid:
        raise ValueError(message)


def _distribution(lp, tail, has_tail):
    tail = torch.where(torch.isfinite(tail) & has_tail, tail.float(), -torch.inf)
    teacher = torch.cat((lp.float(), tail[:, None]), -1)
    norm = teacher.logsumexp(-1, keepdim=True)
    _validate_mass(norm)
    return teacher - norm


def _divergence(log_p, log_q, kind, beta):
    """Return per-row loss, forward KL for difficulty, and d(loss)/d(log q)."""
    p = log_p.exp()
    kl = torch.where(p > 0, p * (log_p - log_q), 0.).sum(-1)
    if kind == "forward_kl":
        return kl, kl, -p
    if kind != "skew_jsd" or not 0 <= beta <= 1:
        raise ValueError("Expected forward_kl or skew_jsd with beta in [0,1]")
    if beta in (0., 1.):
        return torch.zeros_like(kl), kl, torch.zeros_like(p)
    mix = torch.logaddexp(log_p + math.log(beta), log_q + math.log1p(-beta))
    q = log_q.exp()
    # Fisher-information normalization: JSD_beta(p || q) = beta*(1-beta)*KL(p || q) + O(||q-p||^3),
    # so dividing by beta*(1-beta) preserves unit Fisher curvature matching forward_kl across beta in (0, 1).
    inv_fisher = 1.0 / (beta * (1.0 - beta))
    student = (1.0 - beta) * torch.where(q > 0, q * (log_q - mix), 0.)
    teacher = beta * torch.where(p > 0, p * (log_p - mix), 0.)
    return (teacher + student).sum(-1) * inv_fisher, kl, student * inv_fisher


def _row_weights(kl, offsets, difficulty, sequence_length):
    weights = torch.ones_like(kl)
    if offsets is None and not difficulty:
        return weights
    if offsets is not None:
        # Row zero predicts token one. Reset at each sequence after dropping token zero.
        table = torch.as_tensor(offsets, dtype=torch.float32).to(kl.device, non_blocking=True)
        positions = torch.arange(len(kl), device=kl.device)
        if sequence_length:
            positions = positions % (sequence_length - 1) + 1
        weights = table[positions % len(table)] / table.mean().clamp_min(1e-12)
    if difficulty:
        values = kl.detach().clamp_min(0)
        weights = weights * (0.5 + 0.5 * (values / values.mean().clamp_min(1e-12)).sqrt()).clamp(0.4, 2.)
    return weights / weights.mean().clamp_min(1e-12)


class _TiledLinearCEBucketKDFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h, w, targets, ids, lp, tail, ce_weight, kl_weight, temp, tile_size,
                kind, beta, offsets, difficulty, sequence_length, dense_teacher):
        n = len(h)
        ce = h.new_zeros(n, dtype=torch.float32)
        kd, kl = torch.zeros_like(ce), torch.zeros_like(ce)
        dh = torch.empty_like(h) if h.requires_grad else None
        dw = torch.zeros_like(w, dtype=torch.float32) if w.requires_grad else None
        use_kd = kl_weight > 0 and (dense_teacher is not None or
                                    (ids is not None and lp is not None and tail is not None))
        # A frozen head permits deferring row scaling until after the projection.
        # Trainable heads require the global difficulty mean before accumulating dW.
        passes = 2 if dw is not None and difficulty else 1
        for iteration in range(passes):
            weights = _row_weights(kl, offsets, difficulty, sequence_length) if dw is not None else None
            for start in range(0, n, tile_size):
                sl = slice(start, start + tile_size)
                x = h[sl].to(w.dtype)
                z = F.linear(x, w).float()
                log_q1 = F.log_softmax(z, -1)
                if temp == 1 or not use_kd:
                    del z
                target = targets[sl, None].long()
                if ce_weight:
                    ce[sl] = -log_q1.gather(1, target).flatten()
                if use_kd:
                    if temp == 1:
                        log_q = log_q1
                    else:
                        log_q = F.log_softmax(z.div_(temp), -1)
                        del z
                    if dense_teacher is not None:
                        logits, th, tw = dense_teacher
                        t = logits[sl] if logits is not None else F.linear(th[sl].to(tw.dtype), tw)
                        _validate_mass(t.amax(-1))
                        log_p = F.log_softmax(t.float() / temp, -1)
                        buckets = log_q
                    else:
                        idx = ids[sl].long()
                        head = log_q.gather(1, idx)
                        # Direct masked reduction also preserves tails below FP32 epsilon.
                        log_q.scatter_(1, idx, -torch.inf)
                        rest = log_q.logsumexp(-1, keepdim=True)
                        buckets = torch.cat((head, rest), -1)
                        log_p = _distribution(lp[sl], tail[sl], idx.size(1) < w.size(0))
                    value, kl[sl], score = _divergence(log_p, buckets, kind, beta)
                    kd[sl] = value * temp**2
                if iteration + 1 < passes or (dh is None and dw is None):
                    continue
                if use_kd:
                    if dense_teacher is None:
                        # Distribute the tail derivative according to q conditioned on the tail.
                        conditional = (log_q - torch.where(torch.isfinite(rest), rest, 0.)).exp_()
                        conditional.mul_(score[:, -1:])
                        conditional.scatter_(1, idx, score[:, :-1])
                        log_q.scatter_(1, idx, head)
                    else:
                        conditional = score
                    scale = -score.sum(-1, keepdim=True) * (kl_weight * temp)
                    if temp == 1:
                        scale.add_(ce_weight)
                    dz = log_q.exp_().mul_(scale).add_(conditional, alpha=kl_weight * temp)
                    if temp != 1 and ce_weight:
                        dz.add_(log_q1.exp_(), alpha=ce_weight)
                    del conditional, log_q, score, buckets, log_p
                else:
                    dz = log_q1.exp_().mul_(ce_weight)
                if ce_weight:
                    dz.scatter_add_(1, target, dz.new_full(target.shape, -ce_weight))
                dz.div_(n)
                if dw is not None:
                    dw.add_(((dz * weights[sl, None]).to(w.dtype).T @ x).float())
                if dh is not None:
                    dh[sl] = dz.to(w.dtype) @ w
                del dz, log_q1
        weights = _row_weights(kl, offsets, difficulty, sequence_length)
        if dh is not None:
            dh.mul_(weights[:, None])
        ctx.save_for_backward(dh, dw)
        ctx.weight_dtype = w.dtype
        ce_mean, kd_mean = (ce * weights).mean(), (kd * weights).mean()
        ctx.mark_non_differentiable(ce_mean, kd_mean)
        return ce_weight * ce_mean + kl_weight * kd_mean, ce_mean, kd_mean

    @staticmethod
    def backward(ctx, grad, *_):
        dh, dw = ctx.saved_tensors
        return (None if dh is None else dh * grad,
                None if dw is None else (dw * grad).to(ctx.weight_dtype), *([None] * 14))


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
                        _validate_mass(t_row_max)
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
                    _validate_mass(t_max)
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
    """Indexed dots with FP32 accumulation and a bounded portable fallback."""

    @staticmethod
    def forward(ctx, h, w, ids):
        h, w, ids = h.contiguous(), w.contiguous(), ids.contiguous()
        ctx.save_for_backward(h, w, ids)
        ctx.rows = 256
        ctx.kernel = None
        out = h.new_empty(ids.shape, dtype=torch.float32)
        if h.is_cuda:
            try:
                from .indexed_dot import indexed_dot_fwd, indexed_dot_bwd, triton
            except ImportError:
                pass
            else:
                k_dim = ids.size(1)
                block_k = min(64, max(16, triton.next_power_of_2(k_dim)))
                block_d = 64 if block_k >= 32 else 128
                indexed_dot_fwd[(len(h),)](
                    h, w, ids, out, k_dim, w.size(1), block_k, block_d
                )
                ctx.kernel = indexed_dot_bwd
                return out
        dtype = h.dtype if h.is_cuda else torch.float32
        for start in range(0, len(h), ctx.rows):
            sl = slice(start, start + ctx.rows)
            idx_sl = ids[sl].long()
            out[sl] = torch.bmm(w[idx_sl].to(dtype), h[sl, :, None].to(dtype)).squeeze(-1)
        return out

    @staticmethod
    def backward(ctx, grad):
        h, w, ids = ctx.saved_tensors
        dh = torch.empty_like(h) if ctx.needs_input_grad[0] else None
        dw = torch.zeros_like(w, dtype=torch.float32) if ctx.needs_input_grad[1] else None
        if ctx.kernel is not None:
            ctx.kernel[(len(h), (w.size(1) + 255) // 256)](
                h, w, ids, grad.contiguous(), dh, dw, ids.size(1), w.size(1), 256,
                dw is not None, dh is not None)
        else:
            dtype = h.dtype if h.is_cuda else torch.float32
            for start in range(0, len(h), ctx.rows):
                sl = slice(start, start + ctx.rows)
                idx_sl = ids[sl].long()
                g = grad[sl, :, None]
                if dh is not None:
                    dh[sl] = torch.bmm(g.transpose(1, 2).to(dtype), w[idx_sl].to(dtype)).squeeze(1)
                if dw is not None:
                    delta = g * h[sl, None].float()
                    dw.index_add_(0, idx_sl.flatten(), delta.flatten(0, 1))
        return dh, None if dw is None else dw.to(w.dtype), None


@lru_cache(None)
def _has_return_lse(linear_ce):
    return "return_lse" in signature(linear_ce).parameters


def _cce_tail_ratio(log_p_tail, log_q_tail, score_tail, kind, beta):
    """Compute score_tail / q_tail safely without catastrophic 0/0 division on small tails."""
    if kind == "skew_jsd":
        if beta in (0.0, 1.0):
            return torch.zeros_like(log_q_tail)
        # Analytical cancellation for Fisher-normalized skew_jsd:
        #   score_tail = (1 / beta) * q_tail * (log_q_tail - log_mix_tail)
        #   => score_tail / q_tail = (log_q_tail - log_mix_tail) / beta
        #                          = -logaddexp(log(1 - beta), log(beta) + log_p_tail - log_q_tail) / beta
        log_ratio = torch.where(
            torch.isfinite(log_p_tail),
            log_p_tail - log_q_tail,
            torch.full_like(log_q_tail, -torch.inf),
        )
        diff = -torch.logaddexp(
            torch.full_like(log_q_tail, math.log1p(-beta)),
            log_ratio + math.log(beta),
        )
        return (diff / beta).clamp(-1e4, 1e4)
    return (score_tail / log_q_tail.exp().clamp_min(1e-4)).clamp(-1e4, 1e4)


def _cce_bucket_kd(h, w, targets, ids, lp, tail, ce_weight, kl_weight, tile_size, linear_ce,
                   kind="forward_kl", beta=0.25, offsets=None, difficulty=False, sequence_length=None):
    """Differentiate the dense normalizer via CCE and the retained logits via indexed dots."""
    ids_idx = ids if (h.is_cuda and ids.dtype in (torch.int32, torch.int64)) else ids.long()
    x = h.to(w.dtype)
    options = dict(reduction="none", filter_eps=1e-6 if x.is_cuda else None, impl="cce")
    if _has_return_lse(linear_ce):
        ce, lse = linear_ce(x, w, targets.long(), return_lse=True, **options)
    else:
        ce = linear_ce(x, w, targets.long(), **options)
        lse = ce + _IndexedLogits.apply(x, w, targets.long()[:, None]).squeeze(1)
    top = _IndexedLogits.apply(x, w, ids_idx)
    with torch.no_grad():
        log_q = top - lse.float()[:, None]
        mass = torch.logsumexp(log_q, -1)
        # CPU reference callers can use the exact cancellation-free reduction when mass saturates.
        exact = not x.is_cuda and bool(mass.amax() > (-1e-5 if kind == "skew_jsd" else -1e-3))
        log_tail_min = math.log(1e-7) if kind == "skew_jsd" else math.log(1e-4)
        log_tail = _log1mexp_neg(mass).clamp_min(log_tail_min)
        teacher = _distribution(lp, tail, True)
        value, kl, score = _divergence(teacher, torch.cat((log_q, log_tail[:, None]), -1), kind, beta)
        weights = _row_weights(kl, offsets, difficulty, sequence_length)
        ratio = _cce_tail_ratio(teacher[:, -1], log_tail, score[:, -1], kind, beta)
        alpha = (ratio - score.sum(-1)).clamp(-1e4, 1e4)
        correction = score[:, :-1] - ratio[:, None] * log_q.exp()
    if exact:
        return tiled_linear_ce_bucket_kd(h, w, targets, ids, lp, tail, ce_weight, kl_weight,
                                         tile_size=tile_size, kd_divergence=kind, jsd_beta=beta,
                                         chunk_offset_weights=offsets, kl_difficulty_weight=difficulty,
                                         sequence_length=sequence_length)
    kd = value + alpha * (lse - lse.detach()) + (correction * (top - top.detach())).sum(-1)
    ce = ce if ce_weight else torch.zeros_like(ce)
    loss = ((ce_weight * ce + kl_weight * kd) * weights).mean()
    return loss, (ce.detach() * weights).mean(), (value * weights).mean()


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
    kd_divergence: str = "forward_kl",
    jsd_beta: float = 0.25,
    chunk_offset_weights: tuple[float, ...] | torch.Tensor | None = None,
    kl_difficulty_weight: bool = False,
    sequence_length: int | None = None,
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
                kd_divergence, jsd_beta, chunk_offset_weights, kl_difficulty_weight, sequence_length,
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
        int(tile_size), kd_divergence, jsd_beta, chunk_offset_weights,
        kl_difficulty_weight, sequence_length, None,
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
    kd_divergence: str = "forward_kl",
    jsd_beta: float = 0.25,
    chunk_offset_weights: tuple[float, ...] | torch.Tensor | None = None,
    kl_difficulty_weight: bool = False,
    sequence_length: int | None = None,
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
    if kd_divergence != "forward_kl" or chunk_offset_weights is not None or kl_difficulty_weight:
        dense = (teacher_logits, teacher_hiddens, teacher_lm_head_weight) if (
            teacher_logits is not None or (teacher_hiddens is not None and teacher_lm_head_weight is not None)
        ) else None
        return _TiledLinearCEBucketKDFn.apply(
            hiddens, lm_head_weight, targets, None, None, None, ce_weight, kl_weight, temperature,
            tile_size, kd_divergence, jsd_beta, chunk_offset_weights, kl_difficulty_weight, sequence_length, dense)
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
