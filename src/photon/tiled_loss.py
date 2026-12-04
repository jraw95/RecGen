"""Memory-efficient tiled linear Cross-Entropy + Top-K/Tail Bucket & Dense KD losses.

Avoids materializing full (N, V) FP32 vocabulary tensors (296 MiB/array at N=511, V=151,936;
7.58 GiB/array at N=8190, V=248,320). Processes `tile_size` positions at a time (18.5 MiB peak
at tile=32, V=151,936) and computes exact analytic gradients in the same pass, saving only
the (N, D) hidden gradient tensor (~2 MiB) for autograd backward.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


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
        n_rows, d_dim = hiddens.shape
        device = hiddens.device
        need_h_grad = hiddens.requires_grad
        need_w_grad = weight.requires_grad
        need_grad = need_h_grad or need_w_grad

        if n_rows == 0:
            zero = torch.zeros((), device=device, dtype=torch.float32)
            ctx.save_for_backward(
                torch.empty_like(hiddens) if need_h_grad else None,
                torch.zeros_like(weight) if need_w_grad else None,
            )
            ctx.need_h_grad = need_h_grad
            ctx.need_w_grad = need_w_grad
            ctx.weight_dtype = weight.dtype
            ctx.mark_non_differentiable(zero)
            return zero, zero, zero

        inv_n = 1.0 / float(n_rows)
        temp = float(temperature)
        use_kd = (kl_weight > 0.0) and (topk_ids is not None) and (topk_logprobs is not None) and (log_tail is not None)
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

                lse_1 = torch.logsumexp(z, dim=-1, keepdim=True)  # (m, 1)
                t_tile = targets[start:end].long()
                if ce_weight > 0.0:
                    target_z = z.gather(1, t_tile.unsqueeze(1)).squeeze(1)
                    ce_sum.add_((lse_1.squeeze(1) - target_z).sum())

                d_z: torch.Tensor | None = None
                if need_grad:
                    d_z = torch.zeros_like(z)

                if ce_weight > 0.0 and d_z is not None:
                    prob_1 = (z - lse_1).exp()
                    prob_1.scatter_add_(
                        1,
                        t_tile.unsqueeze(1),
                        torch.full((m, 1), -1.0, device=device, dtype=torch.float32),
                    )
                    d_z.add_(prob_1, alpha=ce_weight * inv_n)
                    del prob_1

                if use_kd:
                    assert topk_ids is not None and topk_logprobs is not None and log_tail is not None
                    if temp == 1.0:
                        z_s = z
                        lse_t = lse_1
                    else:
                        z_s = z / temp
                        lse_t = torch.logsumexp(z_s, dim=-1, keepdim=True)
                    log_q = z_s - lse_t  # (m, V)

                    idx = topk_ids[start:end].long()  # (m, K)
                    k_dim = idx.shape[1]
                    log_q_top = log_q.gather(1, idx)  # (m, K)

                    # Numerically exact non-top-K log tail mass via masked logsumexp (zero cancellation).
                    vocab_dim = z_s.shape[1]
                    if k_dim < vocab_dim:
                        z_masked = z_s.clone()
                        z_masked.scatter_(1, idx, float("-inf"))
                        lse_tail = torch.logsumexp(z_masked, dim=-1)  # (m,)
                        log_q_tail = lse_tail - lse_t.squeeze(1)  # (m,)
                    else:
                        z_masked = None
                        lse_tail = torch.full((m,), float("-inf"), device=device, dtype=torch.float32)
                        log_q_tail = lse_tail

                    # Normalize cached teacher head+tail distribution in FP32 on read.
                    lp_top = topk_logprobs[start:end].float()
                    lp_tail = log_tail[start:end].float()
                    has_tail = (
                        (k_dim < vocab_dim)
                        & torch.isfinite(lp_tail)
                        & torch.isfinite(lse_tail)
                    )
                    lp_tail_safe = torch.where(
                        has_tail, lp_tail, torch.full_like(lp_tail, float("-inf"))
                    )
                    lp_all = torch.cat([lp_top, lp_tail_safe.unsqueeze(1)], dim=1)  # (m, K+1)
                    lp_norm = lp_all - torch.logsumexp(lp_all, dim=-1, keepdim=True)
                    lp_top_n = lp_norm[:, :k_dim]
                    lp_tail_n = lp_norm[:, k_dim]
                    p_top = lp_top_n.exp()
                    p_tail = torch.where(has_tail, lp_tail_n.exp(), torch.zeros_like(lp_tail_n))

                    kl_head = (p_top * (lp_top_n - log_q_top)).sum(dim=-1)
                    kl_tail = torch.where(
                        has_tail,
                        p_tail * (lp_tail_n - log_q_tail),
                        torch.zeros_like(p_tail),
                    )
                    kl_sum.add_((temp * temp) * (kl_head + kl_tail).sum())

                    if d_z is not None:
                        q = log_q.exp()
                        # Exact unclamped gradient even for arbitrarily confident students:
                        # For m not in S: T * (q_m - p_tail * exp(z_s,m - lse_tail))
                        # For m in S:     T * (q_m - p_m)
                        q_top = q.gather(1, idx)
                        if z_masked is not None and bool(has_tail.any()):
                            safe_lse_tail = torch.where(
                                has_tail, lse_tail, torch.zeros_like(lse_tail)
                            ).unsqueeze(1)
                            q_cond_tail = (z_masked - safe_lse_tail).exp()
                            q_cond_tail.mul_(p_tail.unsqueeze(1))
                            q.sub_(q_cond_tail)
                            del q_cond_tail
                        q.scatter_(1, idx, q_top - p_top)
                        d_z.add_(q, alpha=kl_weight * temp * inv_n)
                        del q, q_top
                    if z_masked is not None:
                        del z_masked

                if d_z is not None:
                    d_z_w = d_z.to(w_dtype)
                    if d_h is not None:
                        d_h[start:end].copy_((d_z_w @ weight).to(d_h.dtype))
                    if d_w is not None:
                        d_w.add_((d_z_w.t() @ h_w).float())
                    del d_z, d_z_w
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
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        n_rows = hiddens.shape[0]
        device = hiddens.device
        need_h_grad = hiddens.requires_grad
        need_w_grad = weight.requires_grad
        need_grad = need_h_grad or need_w_grad

        if n_rows == 0:
            zero = torch.zeros((), device=device, dtype=torch.float32)
            ctx.save_for_backward(
                torch.empty_like(hiddens) if need_h_grad else None,
                torch.zeros_like(weight) if need_w_grad else None,
            )
            ctx.need_h_grad = need_h_grad
            ctx.need_w_grad = need_w_grad
            ctx.weight_dtype = weight.dtype
            ctx.mark_non_differentiable(zero)
            return zero, zero, zero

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

        with torch.no_grad():
            for start in range(0, n_rows, step):
                end = min(n_rows, start + step)
                m = end - start
                h_tile = hiddens[start:end]
                h_w = h_tile.to(w_dtype) if h_tile.dtype != w_dtype else h_tile
                z = F.linear(h_w, weight).float()

                lse_1 = torch.logsumexp(z, dim=-1, keepdim=True)
                t_tile = targets[start:end].long()
                if ce_weight > 0.0:
                    target_z = z.gather(1, t_tile.unsqueeze(1)).squeeze(1)
                    ce_sum.add_((lse_1.squeeze(1) - target_z).sum())

                d_z = torch.zeros_like(z) if need_grad else None
                if ce_weight > 0.0 and d_z is not None:
                    prob_1 = (z - lse_1).exp()
                    prob_1.scatter_add_(
                        1,
                        t_tile.unsqueeze(1),
                        torch.full((m, 1), -1.0, device=device, dtype=torch.float32),
                    )
                    d_z.add_(prob_1, alpha=ce_weight * inv_n)
                    del prob_1

                if use_kd:
                    if teacher_logits is not None:
                        t_z = teacher_logits[start:end].float()
                    else:
                        assert teacher_hiddens is not None and teacher_weight is not None
                        th = teacher_hiddens[start:end]
                        if th.dtype != teacher_weight.dtype:
                            th = th.to(teacher_weight.dtype)
                        t_z = F.linear(th, teacher_weight).float()

                    if temp == 1.0:
                        log_q = z - lse_1
                        log_p = F.log_softmax(t_z, dim=-1)
                    else:
                        log_q = F.log_softmax(z / temp, dim=-1)
                        log_p = F.log_softmax(t_z / temp, dim=-1)
                    p = log_p.exp()
                    kl_sum.add_((temp * temp) * (p * (log_p - log_q)).sum())
                    if d_z is not None:
                        q = log_q.exp()
                        d_z.add_(q - p, alpha=kl_weight * temp * inv_n)
                        del q
                    del t_z, log_q, log_p, p

                if d_z is not None:
                    d_z_w = d_z.to(w_dtype)
                    if d_h is not None:
                        d_h[start:end].copy_((d_z_w @ weight).to(d_h.dtype))
                    if d_w is not None:
                        d_w.add_((d_z_w.t() @ h_w).float())
                    del d_z, d_z_w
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
    if temperature <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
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
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute exact CE + dense forward KL via tiled lm_head projection."""
    if temperature <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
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
    )
