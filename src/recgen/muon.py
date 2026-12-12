"""Matrix-only Muon with a shared optimizer interface for AdamW groups."""
import math

import torch


def orthogonalize(update, steps=5):
    """Quintic Newton-Schulz with the Gram matrix on the shorter axis."""
    x = update.float()
    transpose = x.size(0) > x.size(1)
    if transpose:
        x = x.T
    x = x / x.norm().clamp_min(1e-7)
    if x.is_cuda:
        x = x.bfloat16()
    for _ in range(steps):
        gram = x @ x.T
        x = 3.4445 * x + (-4.775 * gram + 2.0315 * (gram @ gram)) @ x
    return x.T if transpose else x


class HybridMuon(torch.optim.Optimizer):
    """Expose one group list to GradScaler, clipping and WSD. Adam owns its own defaults."""

    def __init__(self, adam, groups, momentum=0.95, ns_steps=5):
        if not 0 <= momentum < 1 or ns_steps < 1:
            raise ValueError("Invalid Muon momentum or iteration count")
        super().__init__(groups, dict(momentum=momentum, ns_steps=ns_steps))
        self.adam = adam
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
            lr, momentum = group["lr"], group["momentum"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(p)
                buf = state["momentum_buffer"]
                buf.lerp_(p.grad, 1 - momentum)
                direction = p.grad.lerp(buf, momentum)
                update = orthogonalize(direction, group["ns_steps"])
                p.mul_(1 - lr * group["weight_decay"])
                p.add_(update, alpha=-lr * 0.2 * math.sqrt(max(p.shape)))
        return loss
