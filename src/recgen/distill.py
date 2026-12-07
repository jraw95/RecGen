"""Memory-safe multi-stage distillation trainer for Transformer -> RecGen conversion."""

from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from recgen.model import RecGenModel, VanillaCausalLM, cosine_distance_loss
from recgen.teacher_cache import CachedTeacherBatch
from recgen.tiled_loss import tiled_linear_ce_bucket_kd, tiled_linear_dense_ce_kd


class MemoryGuardError(RuntimeError):
    """Raised when host RAM or GPU VRAM drops below safe thresholds."""


def read_drm_discrete_vram_gib() -> dict[str, float] | None:
    """Read Linux DRM sysfs VRAM counters for discrete GPUs (> 8 GiB total), catching Vulkan usage."""
    drm_root = Path("/sys/class/drm")
    if not drm_root.exists():
        return None
    best: dict[str, float] | None = None
    for total_path in sorted(drm_root.glob("card*/device/mem_info_vram_total")):
        used_path = total_path.parent / "mem_info_vram_used"
        if not used_path.exists():
            continue
        try:
            total_b = int(total_path.read_text(encoding="utf-8").strip())
            used_b = int(used_path.read_text(encoding="utf-8").strip())
        except (OSError, ValueError):
            continue
        if total_b <= 0 or used_b < 0 or used_b > total_b:
            continue
        total_gib = total_b / (1024.0**3)
        if total_gib < 8.0:
            continue
        used_gib = used_b / (1024.0**3)
        info = {
            "drm_total_vram_gib": total_gib,
            "drm_used_vram_gib": used_gib,
            "drm_free_vram_gib": max(0.0, total_gib - used_gib),
        }
        if best is None or total_gib > best["drm_total_vram_gib"]:
            best = info
    return best


@dataclass
class MemoryWatchdog:
    """Host RAM + GPU VRAM guardrails (protects memory-constrained hosts).

    Fails closed on missing /proc/meminfo or invalid GPU telemetry, and checks Linux DRM
    sysfs VRAM alongside torch.cuda.mem_get_info so Vulkan allocations are never missed.
    """

    min_start_ram_gib: float = 8.0
    min_runtime_ram_gib: float = 4.0
    min_free_vram_gib: float = 2.0
    abort_on_swap_used: bool = True
    enabled: bool = True

    @staticmethod
    def read_host_memory_gib() -> dict[str, float]:
        meminfo: dict[str, int] = {}
        try:
            text = Path("/proc/meminfo").read_text(encoding="utf-8")
        except OSError as exc:
            raise MemoryGuardError(f"Failed to read /proc/meminfo (fail-closed): {exc}") from exc

        for line in text.splitlines():
            parts = line.split(":")
            if len(parts) == 2:
                tokens = parts[1].strip().split()
                if tokens:
                    try:
                        meminfo[parts[0].strip()] = int(tokens[0])
                    except ValueError:
                        continue

        if "MemTotal" not in meminfo or ("MemAvailable" not in meminfo and "MemFree" not in meminfo):
            raise MemoryGuardError("Incomplete /proc/meminfo telemetry (fail-closed).")

        kib_to_gib = 1.0 / (1024.0 * 1024.0)
        total = meminfo["MemTotal"] * kib_to_gib
        avail = meminfo.get("MemAvailable", meminfo["MemFree"]) * kib_to_gib
        if total <= 0.0 or avail < 0.0 or avail > total * 1.05:
            raise MemoryGuardError(
                f"Invalid /proc/meminfo values: total={total:.2f} GiB, available={avail:.2f} GiB."
            )
        swap_total = meminfo.get("SwapTotal", 0)
        swap_free = meminfo.get("SwapFree", 0)
        swap_used = max(0, swap_total - swap_free) * kib_to_gib
        return {"total_gib": total, "available_gib": avail, "swap_used_gib": swap_used}

    @staticmethod
    def read_gpu_memory_gib(device: torch.device) -> dict[str, float]:
        try:
            free_b, total_b = torch.cuda.mem_get_info(device)
        except Exception as exc:
            raise MemoryGuardError(f"Failed to query GPU memory on {device}: {exc}") from exc
        if total_b <= 0 or free_b < 0 or free_b > total_b:
            raise MemoryGuardError(
                f"Invalid GPU memory telemetry on {device}: free={free_b}, total={total_b}"
            )
        rocm_free = free_b / (1024.0**3)
        rocm_total = total_b / (1024.0**3)
        out = {
            "rocm_free_vram_gib": rocm_free,
            "total_vram_gib": rocm_total,
            "free_vram_gib": rocm_free,
            "allocated_vram_gib": torch.cuda.memory_allocated(device) / (1024.0**3),
            "reserved_vram_gib": torch.cuda.memory_reserved(device) / (1024.0**3),
        }
        drm = read_drm_discrete_vram_gib()
        if drm is not None:
            out.update(drm)
            out["free_vram_gib"] = min(rocm_free, drm["drm_free_vram_gib"])
        return out

    def check(
        self,
        phase: Literal["start", "step"] = "step",
        device: torch.device | None = None,
    ) -> dict[str, float]:
        if not self.enabled:
            return {"total_gib": 0.0, "available_gib": 0.0, "swap_used_gib": 0.0}

        stats = self.read_host_memory_gib()
        min_ram = self.min_start_ram_gib if phase == "start" else self.min_runtime_ram_gib
        if stats["available_gib"] < min_ram:
            raise MemoryGuardError(
                f"Available host RAM ({stats['available_gib']:.2f} GiB) fell below "
                f"{phase} guardrail ({min_ram:.2f} GiB). Aborting safely."
            )
        if self.abort_on_swap_used and stats["swap_used_gib"] > 0.1:
            raise MemoryGuardError(
                f"Host swap-out detected ({stats['swap_used_gib']:.2f} GiB). Aborting safely."
            )
        if device is not None and device.type == "cuda":
            gpu_stats = self.read_gpu_memory_gib(device)
            if gpu_stats["free_vram_gib"] < self.min_free_vram_gib and phase == "step":
                torch.cuda.empty_cache()
                gpu_stats = self.read_gpu_memory_gib(device)
            stats.update(gpu_stats)
            if stats["free_vram_gib"] < self.min_free_vram_gib:
                raise MemoryGuardError(
                    f"Free VRAM ({stats['free_vram_gib']:.2f} GiB) fell below guardrail "
                    f"({self.min_free_vram_gib:.2f} GiB). Aborting safely."
                )
        return stats


@dataclass
class DistillConfig:
    """Hyperparameters for 3-stage RecGen distillation (online or offline top-K cached)."""

    max_steps: int = 100
    lr: float = 3e-4
    min_lr: float = 3e-5
    weight_decay: float = 0.01
    warmup_steps: int = 10
    grad_accum_steps: int = 1
    max_grad_norm: float = 1.0

    # Multi-objective distillation weights
    ce_weight: float = 0.5
    kl_weight: float = 1.0
    kl_temperature: float = 2.0
    hidden_weight: float = 0.5
    recursive_weight: float = 0.3

    # Tier-1 #3: Causal boundary feature matching (pre-shift F^(L)[g] vs teacher layer at (g+1)B-1)
    boundary_weight: float = 0.0
    boundary_log_rms_weight: float = 0.25
    boundary_layer_idx: int | None = None

    # Tier-2 #5: Tiled linear CE/KD & per-module LR groups
    use_tiled_loss: bool = True
    loss_tile_size: int = 32
    use_per_module_lr: bool = False
    lora_lr: float | None = None
    local_lr: float | None = None
    freeze_locals_in_stage1: bool = False

    # 3-stage schedule fractions: Stage 1 (bridges), Stage 2 (joint LoRA), Stage 3 (RecGen rollout)
    stage1_fraction: float = 0.2
    stage2_fraction: float = 0.6
    recgen_prefix_blocks: int = 1

    # Memory efficiency
    precision: Literal["fp32", "bf16"] = "fp32"
    gradient_checkpointing: bool = False
    watchdog_interval: int = 10

    # Checkpointing & live telemetry
    checkpoint_dir: str | None = None
    save_every: int = 0
    metrics_jsonl_path: str | None = None
    detach_recgen_state: bool = True

    def __post_init__(self) -> None:
        if self.max_steps < 1:
            raise ValueError(f"max_steps must be >= 1, got {self.max_steps}")
        if self.grad_accum_steps < 1:
            raise ValueError(f"grad_accum_steps must be >= 1, got {self.grad_accum_steps}")
        if not math.isfinite(self.kl_temperature) or self.kl_temperature <= 0.0:
            raise ValueError(f"kl_temperature must be finite and > 0, got {self.kl_temperature}")
        if self.stage1_fraction < 0.0 or self.stage2_fraction < 0.0:
            raise ValueError("stage1_fraction and stage2_fraction must be >= 0")
        if self.stage1_fraction + self.stage2_fraction > 1.0 + 1e-9:
            raise ValueError(
                f"stage1_fraction ({self.stage1_fraction}) + stage2_fraction ({self.stage2_fraction}) must be <= 1.0"
            )
        if self.loss_tile_size < 1:
            raise ValueError(f"loss_tile_size must be >= 1, got {self.loss_tile_size}")


def compute_boundary_matching_loss(
    student_top_state: torch.Tensor,
    teacher_boundary: torch.Tensor,
    log_rms_weight: float = 0.25,
) -> torch.Tensor:
    """Supervise pre-shift top encoder state F^(L)[g] against detached causal teacher boundary state.

    Combines directional cosine distance with log-RMS amplitude alignment so both subspace
    direction and residual magnitude match the transplanted decoder's pretrained input distribution.
    """
    if student_top_state.shape != teacher_boundary.shape:
        raise ValueError(
            f"Boundary matching shape mismatch: student_top_state={tuple(student_top_state.shape)} "
            f"vs teacher_boundary={tuple(teacher_boundary.shape)}"
        )
    if student_top_state.shape[1] == 0:
        return student_top_state[:, :0, :].sum().float()
    s = student_top_state
    t = teacher_boundary.detach()
    cos_loss = cosine_distance_loss(s, t)
    if log_rms_weight > 0.0:
        s_rms = s.float().pow(2).mean(dim=-1).add(1e-8).sqrt()
        t_rms = t.float().pow(2).mean(dim=-1).add(1e-8).sqrt()
        rms_loss = (torch.log(s_rms) - torch.log(t_rms)).pow(2).mean()
        return cos_loss + float(log_rms_weight) * rms_loss
    return cos_loss


def compute_distillation_losses(
    student_logits: torch.Tensor,
    student_hiddens: torch.Tensor,
    student_rec_loss: torch.Tensor,
    input_ids: torch.Tensor,
    teacher_logits: torch.Tensor | None,
    teacher_hiddens: torch.Tensor | None,
    cfg: DistillConfig,
    labels: torch.Tensor | None = None,
    student_boundary: torch.Tensor | None = None,
    teacher_boundary: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Compute aligned CE + KL + hidden + boundary + recursive losses with strict -100 masking.

    Alignment contract:
      - Student `logits[:, 1:]` predicts `targets = labels[:, 1:]` from `input_ids[:, :-1]`.
      - Teacher `logits[:, :-1]` predicts `targets = labels[:, 1:]` from `input_ids[:, :-1]`.
    """
    device = student_logits.device
    raw_labels = labels if labels is not None else input_ids
    shifted_targets = raw_labels[:, 1:]
    valid_mask = shifted_targets != -100
    valid_count = int(valid_mask.sum().item())

    if valid_count == 0 or student_logits.shape[1] <= 1:
        zero_graph = student_logits[:, :0, :].sum().float()
        rec_loss = student_rec_loss.float()
        bnd_loss = (
            compute_boundary_matching_loss(
                student_boundary, teacher_boundary, log_rms_weight=cfg.boundary_log_rms_weight
            )
            if (
                student_boundary is not None
                and teacher_boundary is not None
                and cfg.boundary_weight > 0.0
            )
            else torch.zeros((), device=device, dtype=torch.float32)
        )
        total = cfg.recursive_weight * rec_loss + cfg.boundary_weight * bnd_loss + zero_graph
        return {
            "total_loss": total,
            "ce_loss": zero_graph,
            "kl_loss": torch.zeros((), device=device, dtype=torch.float32),
            "hidden_loss": torch.zeros((), device=device, dtype=torch.float32),
            "boundary_loss": bnd_loss,
            "recursive_loss": rec_loss,
        }

    s_logits_valid = student_logits[:, 1:, :][valid_mask].float()  # (N_valid, V)
    t_targets_valid = shifted_targets[valid_mask].long()  # (N_valid,)

    ce_loss = F.cross_entropy(s_logits_valid, t_targets_valid, reduction="mean")

    if teacher_logits is not None and cfg.kl_weight > 0.0:
        t_logits_valid = teacher_logits[:, :-1, :][valid_mask].float()
        temp = cfg.kl_temperature
        log_p_s = F.log_softmax(s_logits_valid / temp, dim=-1)
        log_p_t = F.log_softmax(t_logits_valid / temp, dim=-1)
        p_t = log_p_t.exp()
        kl_loss = (p_t * (log_p_t - log_p_s)).sum(dim=-1).mean() * (temp * temp)
    else:
        kl_loss = torch.zeros((), device=device, dtype=torch.float32)

    if (
        teacher_hiddens is not None
        and cfg.hidden_weight > 0.0
        and teacher_hiddens.shape[-1] == student_hiddens.shape[-1]
    ):
        s_h_valid = student_hiddens[:, 1:, :][valid_mask]
        t_h_valid = teacher_hiddens[:, :-1, :][valid_mask].detach()
        hid_loss = cosine_distance_loss(s_h_valid, t_h_valid)
    else:
        hid_loss = torch.zeros((), device=device, dtype=torch.float32)

    if (
        student_boundary is not None
        and teacher_boundary is not None
        and cfg.boundary_weight > 0.0
    ):
        bnd_loss = compute_boundary_matching_loss(
            student_boundary, teacher_boundary, log_rms_weight=cfg.boundary_log_rms_weight
        )
    else:
        bnd_loss = torch.zeros((), device=device, dtype=torch.float32)

    rec_loss = student_rec_loss.float()
    total = (
        cfg.ce_weight * ce_loss
        + cfg.kl_weight * kl_loss
        + cfg.hidden_weight * hid_loss
        + cfg.boundary_weight * bnd_loss
        + cfg.recursive_weight * rec_loss
    )
    return {
        "total_loss": total,
        "ce_loss": ce_loss,
        "kl_loss": kl_loss,
        "hidden_loss": hid_loss,
        "boundary_loss": bnd_loss,
        "recursive_loss": rec_loss,
    }


def _atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _atomic_torch_save(payload: Any, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as fh:
        torch.save(payload, fh)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


class RecGenDistillationTrainer:
    """Memory-safe, resumable 3-stage distillation trainer for RecGen.

    Supports both:
      - Online teacher distillation (with tiled linear dense CE+KL and single-layer boundary hooks).
      - Offline cached top-K + tail + boundary distillation (`CachedTeacherBatch`, zero teacher VRAM).
    """

    def __init__(
        self,
        student: RecGenModel,
        teacher: nn.Module | None,
        config: DistillConfig,
        device: torch.device | str = "cpu",
        watchdog: MemoryWatchdog | None = None,
    ) -> None:
        self.student = student
        self.teacher = teacher
        self.config = config
        self.device = torch.device(device)
        self.watchdog = watchdog or MemoryWatchdog()

        # Preflight BEFORE moving models, promoting master weights, or creating optimizer states!
        self.watchdog.check(phase="start", device=self.device if self.device.type == "cuda" else None)

        self.student.to(self.device)
        if config.precision == "fp32":
            self.student.to(dtype=torch.float32)
        elif config.precision == "bf16":
            # Keep FP32 master copies of trainable parameters so AdamW updates never underflow BF16.
            for p in self.student.parameters():
                if p.requires_grad and p.dtype != torch.float32:
                    p.data = p.data.float()
        if config.gradient_checkpointing:
            self.student.set_gradient_checkpointing(True)

        if self.teacher is not None:
            self.teacher.to(self.device)
            self.teacher.eval()
            student_trainable_ids = {id(p) for p in self.student.parameters() if p.requires_grad}
            for p in self.teacher.parameters():
                if id(p) not in student_trainable_ids:
                    p.requires_grad_(False)

        top_prefix = f"encoders.{self.student.num_levels - 1}."
        # Coarse LoRA adapters freeze in Stage 1 and unfreeze in Stage 2+.
        # Top encoder output norm (`encoders.{L-1}.norm.weight`) stays trainable from Stage 1 for gain calibration.
        self._coarse_trainable_names: set[str] = {
            name
            for name, p in self.student.named_parameters()
            if p.requires_grad
            and name.startswith(top_prefix)
            and not name.startswith(f"{top_prefix}norm.")
        }
        self._local_decoder_trainable_names: set[str] = {
            name
            for name, p in self.student.named_parameters()
            if p.requires_grad and name.startswith("decoders.")
        }

        param_groups = self._build_param_groups()
        self.optimizer = torch.optim.AdamW(
            param_groups,
            lr=config.lr,
            weight_decay=config.weight_decay,
            betas=(0.9, 0.95),
        )
        self.global_step = 0
        self.history: list[dict[str, float | int | str]] = []
        self._data_cursor_state: dict[str, Any] | None = None

    def _build_param_groups(self) -> list[dict[str, Any]]:
        cfg = self.config
        top_prefix = f"encoders.{self.student.num_levels - 1}."
        if not cfg.use_per_module_lr:
            decay_params: list[nn.Parameter] = []
            nodecay_params: list[nn.Parameter] = []
            for name, p in self.student.named_parameters():
                if not p.requires_grad:
                    continue
                if p.ndim <= 1 or name.endswith(".bias") or "norm" in name:
                    nodecay_params.append(p)
                else:
                    decay_params.append(p)
            groups: list[dict[str, Any]] = []
            if decay_params:
                groups.append(
                    {"name": "all_decay", "params": decay_params, "lr": cfg.lr, "lr_scale": 1.0, "weight_decay": cfg.weight_decay}
                )
            if nodecay_params:
                groups.append(
                    {"name": "all_nodecay", "params": nodecay_params, "lr": cfg.lr, "lr_scale": 1.0, "weight_decay": 0.0}
                )
            return groups

        # Tier-2 #5 per-module LR groups: bridges (3e-4), LoRA (1e-4), transplanted locals (3e-5).
        lora_peak = cfg.lora_lr if cfg.lora_lr is not None else (cfg.lr / 3.0)
        local_peak = cfg.local_lr if cfg.local_lr is not None else (cfg.lr / 10.0)
        scales = {
            "bridges": 1.0,
            "lora": lora_peak / max(cfg.lr, 1e-12),
            "local": local_peak / max(cfg.lr, 1e-12),
        }
        buckets: dict[tuple[str, bool], list[nn.Parameter]] = {
            ("bridges", True): [],
            ("bridges", False): [],
            ("lora", True): [],
            ("lora", False): [],
            ("local", True): [],
            ("local", False): [],
        }
        for name, p in self.student.named_parameters():
            if not p.requires_grad:
                continue
            no_decay = (p.ndim <= 1) or name.endswith(".bias") or ("norm" in name)
            if "lora_" in name:
                role = "lora"
            elif (
                name.startswith("decoders.")
                or (name.startswith("encoders.") and not name.startswith(f"{top_prefix}norm."))
            ):
                role = "local"
            else:
                role = "bridges"
            buckets[(role, not no_decay)].append(p)

        groups = []
        for (role, use_decay), params in buckets.items():
            if not params:
                continue
            scale = scales[role]
            groups.append(
                {
                    "name": f"{role}_{'decay' if use_decay else 'nodecay'}",
                    "params": params,
                    "lr": cfg.lr * scale,
                    "lr_scale": scale,
                    "weight_decay": cfg.weight_decay if use_decay else 0.0,
                }
            )
        return groups

    def _stage_for_step(self, step: int) -> tuple[int, float]:
        """Return (stage_id in {1,2,3}, recgen_prob in [0, 1])."""
        s1_end = int(self.config.max_steps * self.config.stage1_fraction)
        s2_end = int(self.config.max_steps * (self.config.stage1_fraction + self.config.stage2_fraction))
        if step < s1_end:
            return 1, 0.0
        if step < s2_end:
            return 2, 0.0
        s3_len = max(1, self.config.max_steps - s2_end)
        progress = min(1.0, (step - s2_end + 1) / float(s3_len))
        return 3, progress

    def _apply_stage_freezing(self, stage: int) -> None:
        enable_coarse = stage >= 2
        enable_locals = (stage >= 2) or (not self.config.freeze_locals_in_stage1)
        for name, param in self.student.named_parameters():
            if name in self._coarse_trainable_names:
                param.requires_grad_(enable_coarse)
            elif name in self._local_decoder_trainable_names:
                param.requires_grad_(enable_locals)

    def _lr_for_step(self, step: int) -> float:
        cfg = self.config
        if step < cfg.warmup_steps:
            return cfg.lr * float(step + 1) / float(max(1, cfg.warmup_steps))
        progress = min(1.0, (step - cfg.warmup_steps) / float(max(1, cfg.max_steps - cfg.warmup_steps)))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return cfg.min_lr + (cfg.lr - cfg.min_lr) * cosine

    @torch.no_grad()
    def _run_teacher(
        self,
        input_ids: torch.Tensor,
        need_logits: bool,
        need_final_hidden: bool,
        need_boundary: bool,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        """Run online teacher requesting ONLY the outputs actually consumed by active losses."""
        if self.teacher is None or not (need_logits or need_final_hidden or need_boundary):
            return None, None, None
        self.teacher.eval()

        captured_boundary: list[torch.Tensor] = []
        hook_handle = None
        B = self.student.meta_block_size
        num_blocks = input_ids.shape[1] // B

        if need_boundary and self.config.boundary_layer_idx is not None and num_blocks > 0:
            if isinstance(self.teacher, VanillaCausalLM):
                layers = self.teacher.model.layers
            else:
                inner = getattr(self.teacher, "model", self.teacher)
                if hasattr(inner, "language_model"):
                    inner = inner.language_model
                layers = inner.layers

            def _bnd_hook(_mod, _inp, output):
                h = output[0] if isinstance(output, tuple) else output
                end_idx = torch.arange(B - 1, num_blocks * B, B, device=h.device)
                captured_boundary.append(h.index_select(1, end_idx).detach())

            hook_handle = layers[self.config.boundary_layer_idx].register_forward_hook(_bnd_hook)

        try:
            if isinstance(self.teacher, VanillaCausalLM):
                want_logits = need_logits and (not self.config.use_tiled_loss)
                want_hiddens = need_final_hidden or (need_logits and self.config.use_tiled_loss)
                out = self.teacher(
                    input_ids,
                    use_cache=False,
                    return_hidden_states=want_hiddens,
                    return_logits=want_logits,
                )
                t_logits = out["logits"] if want_logits else None
                t_hiddens = out["hidden_states"] if want_hiddens else None
            else:
                inner = getattr(self.teacher, "model", self.teacher)
                if hasattr(inner, "language_model"):
                    inner = inner.language_model
                if self.config.use_tiled_loss or not need_logits:
                    # Run backbone only (never materialize full (B, T, V) teacher logits!).
                    out = inner(input_ids=input_ids, use_cache=False, output_hidden_states=False, return_dict=True)
                    t_logits = None
                    t_hiddens = out.last_hidden_state
                else:
                    out = self.teacher(
                        input_ids=input_ids,
                        output_hidden_states=need_final_hidden,
                        use_cache=False,
                        return_dict=True,
                    )
                    t_logits = out.logits
                    t_hiddens = out.hidden_states[-1] if need_final_hidden and out.hidden_states is not None else None
        finally:
            if hook_handle is not None:
                hook_handle.remove()

        t_boundary = captured_boundary[0] if captured_boundary else None
        return t_logits, t_hiddens, t_boundary

    def _get_teacher_lm_head_weight(self) -> torch.Tensor | None:
        if self.teacher is None:
            return None
        head = getattr(self.teacher, "lm_head", None)
        return head.weight if head is not None else None

    def save_checkpoint(
        self,
        path: str | Path,
        data_cursor_state: dict[str, Any] | None = None,
    ) -> Path:
        ckpt_path = Path(path)
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        rng_state: dict[str, Any] = {"cpu": torch.get_rng_state()}
        if self.device.type == "cuda" and torch.cuda.is_available():
            rng_state["cuda"] = torch.cuda.get_rng_state(self.device)
        payload = {
            "global_step": self.global_step,
            "recgen_config": self.student.config.to_dict(),
            "distill_config": asdict(self.config),
            "model_state_dict": self.student.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "param_group_names": [pg.get("name", str(i)) for i, pg in enumerate(self.optimizer.param_groups)],
            "rng_state": rng_state,
            "data_cursor_state": data_cursor_state if data_cursor_state is not None else self._data_cursor_state,
            "history": self.history,
        }
        _atomic_torch_save(payload, ckpt_path)
        meta_path = ckpt_path.with_suffix(".meta.json")
        _atomic_write_text(
            meta_path,
            json.dumps(
                {
                    "global_step": self.global_step,
                    "last_metrics": self.history[-1] if self.history else None,
                    "data_cursor_state": payload["data_cursor_state"],
                },
                indent=2,
            ),
        )
        return ckpt_path

    def load_checkpoint(
        self,
        path: str | Path,
        batch_iterator: Any = None,
    ) -> int:
        """Load checkpoint via CPU memory-map (never double-allocates VRAM), validate config, restore RNG/cursor."""
        ckpt_path = Path(path)
        try:
            payload = torch.load(ckpt_path, map_location="cpu", weights_only=False, mmap=True)
        except TypeError:
            payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)

        saved_cfg = payload.get("recgen_config")
        if saved_cfg is not None:
            cur_cfg = self.student.config.to_dict()
            # Astra-8 P1 #6: validate full model architecture semantics (allow only source_model_name difference).
            for key in cur_cfg:
                if key == "source_model_name":
                    continue
                if saved_cfg.get(key) != cur_cfg.get(key):
                    raise ValueError(
                        f"Checkpoint recgen_config mismatch on '{key}': saved={saved_cfg.get(key)!r} vs current={cur_cfg.get(key)!r}"
                    )

        saved_distill = payload.get("distill_config")
        if saved_distill is not None:
            cur_distill = asdict(self.config)
            semantic_keys = (
                "ce_weight",
                "kl_weight",
                "kl_temperature",
                "hidden_weight",
                "boundary_weight",
                "boundary_log_rms_weight",
                "boundary_layer_idx",
                "recursive_weight",
                "recgen_prefix_blocks",
                "detach_recgen_state",
                "use_cached_teacher",
                "precision",
                "stage1_frac",
                "stage2_frac",
                "stage3_frac",
            )
            for key in semantic_keys:
                if key in saved_distill and saved_distill.get(key) != cur_distill.get(key):
                    raise ValueError(
                        f"Checkpoint distill_config mismatch on '{key}': saved={saved_distill.get(key)!r} vs current={cur_distill.get(key)!r}"
                    )

        saved_pg_names = payload.get("param_group_names")
        cur_pg_names = [pg.get("name", str(i)) for i, pg in enumerate(self.optimizer.param_groups)]
        if saved_pg_names is not None and list(saved_pg_names) != cur_pg_names:
            raise ValueError(
                f"Checkpoint optimizer param_group_names mismatch: saved={saved_pg_names} vs current={cur_pg_names}"
            )

        self.student.load_state_dict(payload["model_state_dict"])
        self.optimizer.load_state_dict(payload["optimizer_state_dict"])
        self.global_step = int(payload["global_step"])
        self.history = list(payload.get("history", []))
        self._data_cursor_state = payload.get("data_cursor_state")

        rng_state = payload.get("rng_state")
        if isinstance(rng_state, dict):
            if "cpu" in rng_state:
                torch.set_rng_state(rng_state["cpu"])
            if "cuda" in rng_state and self.device.type == "cuda" and torch.cuda.is_available():
                torch.cuda.set_rng_state(rng_state["cuda"], self.device)

        if batch_iterator is not None and self._data_cursor_state is not None and hasattr(batch_iterator, "load_state_dict"):
            batch_iterator.load_state_dict(self._data_cursor_state)

        del payload
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        return self.global_step

    def _compute_microbatch_losses(
        self,
        batch: torch.Tensor | CachedTeacherBatch,
        recgen_prob: float,
    ) -> dict[str, torch.Tensor]:
        cfg = self.config
        is_cached = isinstance(batch, CachedTeacherBatch)
        need_boundary = cfg.boundary_weight > 0.0

        if is_cached:
            c_batch = batch.to(self.device)
            if c_batch.temperature is not None and cfg.kl_weight > 0.0:
                if not math.isclose(float(c_batch.temperature), float(cfg.kl_temperature), rel_tol=1e-6, abs_tol=1e-6):
                    raise ValueError(
                        f"Cached KD temperature mismatch: cache={c_batch.temperature} vs DistillConfig.kl_temperature={cfg.kl_temperature}"
                    )
            if c_batch.vocab_size is not None and int(c_batch.vocab_size) != int(self.student.config.vocab_size):
                raise ValueError(
                    f"Cached batch vocab_size ({c_batch.vocab_size}) != student vocab_size ({self.student.config.vocab_size})"
                )
            if c_batch.meta_block_size is not None and int(c_batch.meta_block_size) != int(self.student.meta_block_size):
                raise ValueError(
                    f"Cached batch meta_block_size ({c_batch.meta_block_size}) != student meta_block_size ({self.student.meta_block_size})"
                )
            if need_boundary:
                if c_batch.boundary_hiddens is None:
                    raise ValueError(
                        "boundary_weight > 0 requires cached boundary_hiddens, but cache batch has None."
                    )
                if (
                    cfg.boundary_layer_idx is not None
                    and c_batch.boundary_layer_idx is not None
                    and int(c_batch.boundary_layer_idx) != int(cfg.boundary_layer_idx)
                ):
                    raise ValueError(
                        f"Cached boundary_layer_idx ({c_batch.boundary_layer_idx}) != DistillConfig.boundary_layer_idx ({cfg.boundary_layer_idx})"
                    )
            input_ids = c_batch.input_ids
            labels = c_batch.labels if c_batch.labels is not None else input_ids
            t_boundary = c_batch.boundary_hiddens
            use_tiled = True
        else:
            input_ids = batch.to(self.device)
            labels = input_ids
            c_batch = None
            t_logits, t_hiddens, t_boundary = self._run_teacher(
                input_ids=input_ids,
                need_logits=(cfg.kl_weight > 0.0),
                need_final_hidden=(cfg.hidden_weight > 0.0),
                need_boundary=need_boundary,
            )
            use_tiled = cfg.use_tiled_loss

        use_bf16 = cfg.precision == "bf16"
        autocast_device = "cuda" if self.device.type == "cuda" else "cpu"

        with torch.amp.autocast(
            device_type=autocast_device, dtype=torch.bfloat16, enabled=use_bf16
        ):
            s_out = self.student(
                input_ids,
                labels=None,
                return_states=False,
                return_logits=(not use_tiled),
                return_boundary_state=need_boundary,
                use_recgen_rollout=False,
                recgen_prob=recgen_prob,
                recgen_prefix_blocks=cfg.recgen_prefix_blocks,
                detach_recgen_state=cfg.detach_recgen_state,
            )
            assert s_out.recursive_loss is not None

            if not use_tiled:
                assert not is_cached and s_out.logits is not None
                losses = compute_distillation_losses(
                    student_logits=s_out.logits,
                    student_hiddens=s_out.token_hiddens,
                    student_rec_loss=s_out.recursive_loss,
                    input_ids=input_ids,
                    teacher_logits=t_logits,
                    teacher_hiddens=t_hiddens,
                    cfg=cfg,
                    labels=labels,
                    student_boundary=s_out.encoder_top_state,
                    teacher_boundary=t_boundary,
                )
                losses["token_loss"] = (
                    cfg.ce_weight * losses["ce_loss"]
                    + cfg.kl_weight * losses["kl_loss"]
                    + cfg.hidden_weight * losses["hidden_loss"]
                )
                losses["seq_loss"] = (
                    cfg.boundary_weight * losses["boundary_loss"]
                    + cfg.recursive_weight * losses["recursive_loss"]
                )
            else:
                shifted_targets = labels[:, 1:]
                valid_mask = shifted_targets != -100
                valid_count = int(valid_mask.sum().item())
                rec_loss = s_out.recursive_loss.float()

                if need_boundary and s_out.encoder_top_state is not None and t_boundary is not None:
                    bnd_loss = compute_boundary_matching_loss(
                        s_out.encoder_top_state,
                        t_boundary,
                        log_rms_weight=cfg.boundary_log_rms_weight,
                    )
                else:
                    bnd_loss = torch.zeros((), device=self.device, dtype=torch.float32)

                if valid_count == 0 or input_ids.shape[1] <= 1:
                    zero_g = s_out.token_hiddens[:, :0, :].sum().float()
                    seq_loss = cfg.recursive_weight * rec_loss + cfg.boundary_weight * bnd_loss
                    losses = {
                        "total_loss": zero_g + seq_loss,
                        "token_loss": zero_g,
                        "seq_loss": seq_loss,
                        "ce_loss": zero_g.detach(),
                        "kl_loss": torch.zeros((), device=self.device, dtype=torch.float32),
                        "hidden_loss": torch.zeros((), device=self.device, dtype=torch.float32),
                        "boundary_loss": bnd_loss,
                        "recursive_loss": rec_loss,
                    }
                else:
                    s_h_valid = s_out.token_hiddens[:, 1:, :][valid_mask]  # (N_valid, D)
                    tgt_valid = shifted_targets[valid_mask].long()  # (N_valid,)
                    lm_w = self.student.lm_head.weight

                    if is_cached:
                        assert c_batch is not None
                        tk_ids = c_batch.topk_ids[valid_mask]
                        tk_lp = c_batch.topk_logprobs[valid_mask]
                        l_tail = c_batch.log_tail[valid_mask]
                        ce_kl_comb, ce_val, kl_val = tiled_linear_ce_bucket_kd(
                            hiddens=s_h_valid,
                            lm_head_weight=lm_w,
                            targets=tgt_valid,
                            topk_ids=tk_ids,
                            topk_logprobs=tk_lp,
                            log_tail=l_tail,
                            ce_weight=cfg.ce_weight,
                            kl_weight=cfg.kl_weight,
                            temperature=cfg.kl_temperature,
                            tile_size=cfg.loss_tile_size,
                        )
                        hid_loss = torch.zeros((), device=self.device, dtype=torch.float32)
                    else:
                        t_h_valid = t_hiddens[:, :-1, :][valid_mask] if t_hiddens is not None else None
                        t_l_valid = t_logits[:, :-1, :][valid_mask] if t_logits is not None else None
                        ce_kl_comb, ce_val, kl_val = tiled_linear_dense_ce_kd(
                            hiddens=s_h_valid,
                            lm_head_weight=lm_w,
                            targets=tgt_valid,
                            teacher_logits=t_l_valid,
                            teacher_hiddens=t_h_valid,
                            teacher_lm_head_weight=self._get_teacher_lm_head_weight(),
                            ce_weight=cfg.ce_weight,
                            kl_weight=cfg.kl_weight,
                            temperature=cfg.kl_temperature,
                            tile_size=cfg.loss_tile_size,
                        )
                        if (
                            t_h_valid is not None
                            and cfg.hidden_weight > 0.0
                            and t_h_valid.shape[-1] == s_h_valid.shape[-1]
                        ):
                            hid_loss = cosine_distance_loss(s_h_valid, t_h_valid.detach())
                        else:
                            hid_loss = torch.zeros((), device=self.device, dtype=torch.float32)

                    token_loss = ce_kl_comb + cfg.hidden_weight * hid_loss
                    seq_loss = cfg.boundary_weight * bnd_loss + cfg.recursive_weight * rec_loss
                    total = token_loss + seq_loss
                    losses = {
                        "total_loss": total,
                        "token_loss": token_loss,
                        "seq_loss": seq_loss,
                        "ce_loss": ce_val,
                        "kl_loss": kl_val,
                        "hidden_loss": hid_loss,
                        "boundary_loss": bnd_loss,
                        "recursive_loss": rec_loss,
                    }

        return losses

    def train(
        self,
        batch_iterator: Iterable[torch.Tensor | CachedTeacherBatch],
        step_callback: Any = None,
    ) -> list[dict[str, float | int | str]]:
        """Run up to `config.max_steps` optimizer steps with micro-batching & memory guardrails."""
        self.watchdog.check(phase="start", device=self.device)
        self.student.train()
        batch_iter = iter(batch_iterator)
        metric_keys = ("total_loss", "ce_loss", "kl_loss", "hidden_loss", "boundary_loss", "recursive_loss")

        while self.global_step < self.config.max_steps:
            if self.global_step % max(1, self.config.watchdog_interval) == 0:
                self.watchdog.check(phase="step", device=self.device)

            stage, recgen_prob = self._stage_for_step(self.global_step)
            self._apply_stage_freezing(stage)
            base_lr = self._lr_for_step(self.global_step)
            for pg in self.optimizer.param_groups:
                pg["lr"] = base_lr * float(pg.get("lr_scale", 1.0))

            self.optimizer.zero_grad(set_to_none=True)
            accum_device = {
                k: torch.zeros((), device=self.device, dtype=torch.float32)
                for k in metric_keys
            }
            inv_accum = 1.0 / float(self.config.grad_accum_steps)
            # Astra-8 P1 #10: fetch accumulation group first to weight token-mean losses by valid token counts.
            micro_batches = [next(batch_iter) for _ in range(self.config.grad_accum_steps)]
            valid_counts: list[int] = []
            for mb in micro_batches:
                if isinstance(mb, CachedTeacherBatch):
                    lbl = mb.labels if mb.labels is not None else mb.input_ids
                else:
                    lbl = mb
                valid_counts.append(int((lbl[:, 1:] != -100).sum().item()))
            total_valid_tokens = sum(valid_counts)

            for mb, v_cnt in zip(micro_batches, valid_counts):
                losses = self._compute_microbatch_losses(mb, recgen_prob=recgen_prob)
                tok_weight = (float(v_cnt) / float(total_valid_tokens)) if total_valid_tokens > 0 else 0.0
                weighted_loss = losses["token_loss"] * tok_weight + losses["seq_loss"] * inv_accum
                if not torch.isfinite(weighted_loss).all():
                    raise RuntimeError(
                        f"Non-finite total_loss ({weighted_loss.detach().item()}) at step {self.global_step + 1}. "
                        "Aborting before backward to protect optimizer state and checkpoints."
                    )
                weighted_loss.backward()

                accum_device["total_loss"].add_(weighted_loss.detach().float())
                accum_device["ce_loss"].add_(losses["ce_loss"].detach().float(), alpha=tok_weight)
                accum_device["kl_loss"].add_(losses["kl_loss"].detach().float(), alpha=tok_weight)
                accum_device["hidden_loss"].add_(losses["hidden_loss"].detach().float(), alpha=tok_weight)
                accum_device["boundary_loss"].add_(losses["boundary_loss"].detach().float(), alpha=inv_accum)
                accum_device["recursive_loss"].add_(losses["recursive_loss"].detach().float(), alpha=inv_accum)
                del losses, weighted_loss, mb
            del micro_batches

            active_params = [p for p in self.student.parameters() if p.requires_grad and p.grad is not None]
            if active_params:
                if self.config.max_grad_norm > 0:
                    torch.nn.utils.clip_grad_norm_(
                        active_params,
                        self.config.max_grad_norm,
                        error_if_nonfinite=True,
                    )
                else:
                    for p in active_params:
                        if not torch.isfinite(p.grad).all():
                            raise RuntimeError(
                                f"Non-finite gradient detected at step {self.global_step + 1}. Aborting."
                            )

            self.optimizer.step()
            self.global_step += 1

            # Single stacked transfer per optimizer step (replaces 40+ per-microbatch .item() syncs).
            stacked = torch.stack([accum_device[k] for k in metric_keys]).cpu().tolist()
            accum_metrics = {k: float(v) for k, v in zip(metric_keys, stacked)}
            if hasattr(batch_iter, "state_dict"):
                self._data_cursor_state = batch_iter.state_dict()

            record: dict[str, float | int | str] = {
                "step": self.global_step,
                "stage": stage,
                "recgen_prob": round(recgen_prob, 4),
                "lr": base_lr,
                **accum_metrics,
            }
            self.history.append(record)
            if self.config.metrics_jsonl_path is not None:
                mpath = Path(self.config.metrics_jsonl_path)
                mpath.parent.mkdir(parents=True, exist_ok=True)
                with mpath.open("a", encoding="utf-8") as mf:
                    mf.write(json.dumps(record) + "\n")
            if step_callback is not None:
                step_callback(record)

            if (
                self.config.checkpoint_dir is not None
                and self.config.save_every > 0
                and self.global_step % self.config.save_every == 0
            ):
                self.save_checkpoint(
                    Path(self.config.checkpoint_dir) / "latest.pt",
                    data_cursor_state=self._data_cursor_state,
                )

        if self.config.checkpoint_dir is not None:
            self.save_checkpoint(
                Path(self.config.checkpoint_dir) / "latest.pt",
                data_cursor_state=self._data_cursor_state,
            )

        return self.history
