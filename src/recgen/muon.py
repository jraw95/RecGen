"""Matrix-only Muon with Spectral-uP scaling, batched Newton-Schulz, and shared AdamW groups."""
from collections import defaultdict
import math

import torch


def orthogonalize(update, steps=5):
    """Quintic Newton-Schulz with the Gram matrix on the shorter axis. Supports 2D or batched 3D."""
    x = update.float()
    if x.ndim not in (2, 3):
        raise ValueError(f"Expected 2D or 3D tensor for orthogonalize, got ndim={x.ndim}")
    batched = x.ndim == 3
    transpose = x.size(-2) > x.size(-1)
    if transpose:
        x = x.transpose(-2, -1)
    if batched:
        norm = x.flatten(-2).norm(dim=-1, keepdim=True).unsqueeze(-1)
    else:
        norm = x.norm()
    x = x / norm.clamp_min(1e-7)
    if x.is_cuda:
        x = x.bfloat16()
    for _ in range(steps):
        gram = x @ x.transpose(-2, -1)
        x = 3.4445 * x + (-4.775 * gram + 2.0315 * (gram @ gram)) @ x
    return x.transpose(-2, -1) if transpose else x


def muon_update_scale(shape: tuple[int, int], group: dict, default_mode: str = "spectral_mup") -> float:
    """Compute step-norm scaling for a 2D weight matrix of shape (d_out, d_in)."""
    mode = str(group.get("scaling_mode", default_mode))
    m, n = int(shape[0]), int(shape[1])
    if mode == "spectral_mup":
        base = math.sqrt(float(m) / float(n))
        return base * float(group.get("lora_scale_inv", 1.0)) * float(group.get("loraplus_mult", 1.0))
    if mode == "moonlight":
        return 0.2 * math.sqrt(float(max(m, n)))
    raise ValueError(f"Unsupported Muon scaling_mode: {mode!r}")


class HybridMuon(torch.optim.Optimizer):
    """Expose one group list to GradScaler, clipping and WSD. Adam owns its own defaults."""

    def __init__(
        self,
        adam,
        groups,
        momentum=0.95,
        ns_steps=5,
        scaling_mode="spectral_mup",
        batched=True,
    ):
        if not 0 <= momentum < 1 or ns_steps < 1:
            raise ValueError("Invalid Muon momentum or iteration count")
        if scaling_mode not in ("spectral_mup", "moonlight"):
            raise ValueError(f"Invalid Muon scaling_mode: {scaling_mode!r}")
        super().__init__(
            groups,
            dict(momentum=momentum, ns_steps=ns_steps, scaling_mode=scaling_mode),
        )
        self.adam = adam
        self.scaling_mode = scaling_mode
        self.batched = bool(batched)
        self.param_groups.extend(adam.param_groups)
        self.state = adam.state

    def add_adam_group(self, group):
        self.adam.add_param_group(group)
        self.param_groups.append(self.adam.param_groups[-1])

    def load_state_dict(self, state_dict):
        super().load_state_dict(state_dict)
        self.adam.state = self.state
        self.adam.param_groups = [g for g in self.param_groups if not g.get("muon")]

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        self.adam.step()
        for group in self.param_groups:
            if not group.get("muon"):
                continue
            lr = float(group["lr"])
            momentum = float(group["momentum"])
            wd = float(group["weight_decay"])
            ns_steps = int(group["ns_steps"])

            if not self.batched:
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    state = self.state[p]
                    if "momentum_buffer" not in state:
                        state["momentum_buffer"] = torch.zeros_like(p)
                    buf = state["momentum_buffer"]
                    buf.lerp_(p.grad, 1.0 - momentum)
                    direction = p.grad.lerp(buf, momentum)
                    update = orthogonalize(direction, ns_steps).to(dtype=p.dtype)
                    scale = muon_update_scale((p.size(0), p.size(1)), group, self.scaling_mode)
                    p.mul_(1.0 - lr * wd)
                    p.add_(update, alpha=-lr * scale)
                continue

            # Group same-shape matrices to run one batched 3D Newton-Schulz per shape bucket.
            buckets: dict[tuple[tuple[int, ...], torch.dtype, torch.device], list[torch.Tensor]] = defaultdict(list)
            for p in group["params"]:
                if p.grad is not None:
                    buckets[(tuple(p.shape), p.dtype, p.device)].append(p)

            for (shape, dtype, _device), params in buckets.items():
                scale = muon_update_scale((shape[0], shape[1]), group, self.scaling_mode)
                if len(params) == 1:
                    p = params[0]
                    state = self.state[p]
                    if "momentum_buffer" not in state:
                        state["momentum_buffer"] = torch.zeros_like(p)
                    buf = state["momentum_buffer"]
                    buf.lerp_(p.grad, 1.0 - momentum)
                    direction = p.grad.lerp(buf, momentum)
                    update = orthogonalize(direction, ns_steps).to(dtype=dtype)
                    p.mul_(1.0 - lr * wd)
                    p.add_(update, alpha=-lr * scale)
                    continue

                grads = []
                bufs = []
                for p in params:
                    state = self.state[p]
                    if "momentum_buffer" not in state:
                        state["momentum_buffer"] = torch.zeros_like(p)
                    grads.append(p.grad)
                    bufs.append(state["momentum_buffer"])
                torch._foreach_lerp_(bufs, grads, 1.0 - momentum)
                directions = torch._foreach_lerp(grads, bufs, momentum)
                stacked = torch.stack(directions, dim=0)
                updates = orthogonalize(stacked, ns_steps).to(dtype=dtype)
                torch._foreach_mul_(params, 1.0 - lr * wd)
                torch._foreach_add_(params, list(updates.unbind(0)), alpha=-lr * scale)
        return loss
