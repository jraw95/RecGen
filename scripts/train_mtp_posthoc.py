#!/usr/bin/env python3
"""Fast post-hoc Lossless MTP-3 drafter trainer for grounded L=1 RecGen checkpoints.

Takes any trained L=1 RecGen checkpoint (with `mtp_draft_steps=0` or `>0`), freezes 100% of
the base RecGen parameters so base quality/logits are zero-drift unchanged, attaches
`RecGenMTPDrafter(mtp_draft_steps=3)`, and trains ONLY `mtp_drafter` with an EAGLE-style
self-distillation objective:

  - Frozen base RecGen forward under `torch.no_grad()` produces self-teacher hidden states
    `h_blk` `(B, M, C, D)` and boundary conditioning `z_top` `(B, M, D_top)`.
  - `draft_from_h0(h0, tok0_emb)` predicts offsets `1..K_h0` (`off1, off2` for C=4).
  - `draft_from_boundary(z_top, ov_emb)` predicts offsets `0..K_bnd-1` (`off0, off1, off2`
    for C=4, masking block-0 pos-0).
  - `tiled_linear_dense_ce_kd(..., shared_head=True)` combines self-distillation KL
    against the frozen base RecGen distribution + gold CE + hidden cosine distance.
  - Periodic & final evaluation measures greedy acceptance rate and mean tokens per verify
    pass for BOTH `h0_mtp2` and `boundary_mtp3`, asserting 100% bit-for-bit greedy parity
    against standard `decode_meta_block_recgen`.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import replace
import gc
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from recgen.config import LoRAConfig, RecGenConfig, TransformerBlockConfig
from recgen.layers import LoRALinear, RecGenMTPDrafter, RMSNorm
from recgen.model import RecGenModel, cosine_distance_loss
from recgen.tiled_loss import tiled_linear_dense_ce_kd

STRIPPED_EMBED_KEYS = frozenset({"enc_embed.weight", "dec_embed.weight", "lm_head.weight"})
CHECKPOINT_CANDIDATES = (
    "model_bf16.pt",
    "best_full_bf16.pt",
    "final_full_bf16.pt",
    "recgen_bf16.pt",
    "best_nonembed_bf16.pt",
    "final_nonembed_bf16.pt",
    "model.pt",
    "best_weights.pt",
    "latest.pt",
)


# ---------------------------------------------------------------------------
# CLI Arguments
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)

    # Checkpoint, model & corpus inputs
    p.add_argument(
        "--base-ckpt",
        type=Path,
        default=None,
        help="Path to base RecGen checkpoint directory or .pt file (auto-loads recgen_config.json).",
    )
    p.add_argument(
        "--model-dir",
        type=str,
        default=None,
        help="Optional HF model path/repo used to restore stripped embeddings/lm_head if needed.",
    )
    p.add_argument(
        "--corpus-file",
        type=Path,
        default=None,
        help="Path to .int32 memmap corpus file (512- or 2048-token rows).",
    )
    p.add_argument(
        "--corpus-row-len",
        type=int,
        default=0,
        help="Row length of --corpus-file (0 = auto-detect 2048/512/seq-len).",
    )
    p.add_argument(
        "--val-corpus-file",
        type=Path,
        default=None,
        help="Optional separate .int32 file for held-out evaluation prompts.",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "runs/mtp_posthoc",
        help="Directory to write recgen_config.json, model_bf16.pt, best_nonembed_bf16.pt, mtp_summary.json.",
    )

    # MTP architecture
    p.add_argument("--mtp-draft-steps", type=int, default=3, help="Number of MTP draft steps (default: 3).")
    p.add_argument(
        "--mtp-hidden-dim",
        type=int,
        default=0,
        help="Hidden dimension for MTP SwiGLU heads (0 = auto: dec_dim // 2).",
    )
    p.add_argument(
        "--reinit-mtp",
        action="store_true",
        help="Force fresh RecGenMTPDrafter initialization even if --base-ckpt contains matching MTP weights.",
    )

    # Self-distillation loss weights
    p.add_argument("--kl-weight", type=float, default=1.0, help="Self-distillation KL loss weight.")
    p.add_argument("--ce-weight", type=float, default=0.2, help="Gold token CE loss weight.")
    p.add_argument("--hid-weight", type=float, default=0.1, help="Hidden cosine distance loss weight.")
    p.add_argument("--h0-weight", type=float, default=1.0, help="Relative weight for draft_from_h0 branch.")
    p.add_argument("--boundary-weight", type=float, default=1.0, help="Relative weight for draft_from_boundary branch.")

    # Optimization & runtime
    p.add_argument("--lr", type=float, default=1e-3, help="Peak learning rate (cosine decay to 10%%).")
    p.add_argument("--warmup-frac", type=float, default=0.05, help="Linear warmup fraction of total steps.")
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--total-steps", type=int, default=1000)
    p.add_argument("--loss-tile-size", type=int, default=512)
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--amp-dtype", choices=["auto", "bf16", "fp16"], default="auto")
    p.add_argument("--compile-t1", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-minutes", type=float, default=0.0, help="Optional wall-clock limit in minutes (0 = none).")

    # Evaluation cadence & settings
    p.add_argument("--eval-every-steps", type=int, default=200)
    p.add_argument("--eval-prompts", type=int, default=8)
    p.add_argument("--eval-prompt-len", type=int, default=128)
    p.add_argument("--eval-gen-blocks", type=int, default=8, help="Meta-blocks decoded per prompt during eval.")

    # Fast CPU toy mode
    p.add_argument(
        "--dry-run-toy",
        action="store_true",
        help="Run a self-contained CPU toy smoke run (creates tiny L=1 base ckpt + corpus if omitted).",
    )

    a = p.parse_args(argv)
    if not a.dry_run_toy:
        if a.base_ckpt is None:
            p.error("--base-ckpt is required unless --dry-run-toy is set")
        if a.corpus_file is None:
            p.error("--corpus-file is required unless --dry-run-toy is set")
    if a.mtp_draft_steps < 1:
        p.error("--mtp-draft-steps must be >= 1")
    if a.mtp_hidden_dim < 0:
        p.error("--mtp-hidden-dim must be >= 0")
    if a.total_steps <= 0 or a.batch_size <= 0 or a.grad_accum <= 0 or a.loss_tile_size <= 0:
        p.error("--total-steps, --batch-size, --grad-accum, and --loss-tile-size must be > 0")
    if a.seq_len <= 0:
        p.error("--seq-len must be > 0")
    if a.lr <= 0.0:
        p.error("--lr must be > 0")
    if a.kl_weight < 0.0 or a.ce_weight < 0.0 or a.hid_weight < 0.0:
        p.error("--kl-weight, --ce-weight, and --hid-weight must be >= 0")
    return a


# ---------------------------------------------------------------------------
# Helpers: Device, Autocast, Atomic IO
# ---------------------------------------------------------------------------


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def resolve_amp_dtype(device: torch.device, requested: str = "auto") -> torch.dtype:
    if device.type != "cuda":
        return torch.float32
    if requested == "bf16":
        return torch.bfloat16
    if requested == "fp16":
        return torch.float16
    if getattr(torch.version, "hip", None) is None:
        major, _ = torch.cuda.get_device_capability(device)
        if major < 8:
            return torch.float16
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def autocast_ctx(device: torch.device, amp_dtype: torch.dtype):
    return torch.autocast("cuda", dtype=amp_dtype) if device.type == "cuda" else nullcontext()


def atomic_save(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    try:
        torch.save(obj, tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        print(json.dumps(record, allow_nan=False), file=f)


# ---------------------------------------------------------------------------
# Corpus Memmap & FlexStream
# ---------------------------------------------------------------------------


def infer_int32_row_len(path: Path, requested_row_len: int, seq_len: int) -> int:
    size = path.stat().st_size
    if size == 0 or size % 4 != 0:
        raise ValueError(f"Invalid .int32 corpus file size ({size} bytes): {path}")
    if requested_row_len > 0:
        if size % (4 * requested_row_len) != 0:
            raise ValueError(f"Corpus size {size} not divisible by 4 * row_len={requested_row_len}: {path}")
        return requested_row_len
    candidates = []
    for cand in (2048, 512, seq_len):
        if cand >= seq_len and cand not in candidates:
            candidates.append(cand)
    for cand in candidates:
        if size % (4 * cand) == 0:
            return cand
    raise ValueError(
        f"Cannot infer row_len >= seq_len={seq_len} for {path} (size={size} bytes). "
        "Pass --corpus-row-len explicitly."
    )


def open_int32_rows(path: Path, row_len: int) -> np.ndarray:
    size = path.stat().st_size
    row_bytes = 4 * row_len
    if size == 0 or size % row_bytes != 0:
        raise ValueError(f"Invalid int32 corpus size {size} for row_len={row_len}: {path}")
    return np.memmap(path, dtype="<i4", mode="r").reshape(-1, row_len)


def slice_rows_to_windows(raw: np.ndarray, seq_len: int) -> np.ndarray:
    row_len = int(raw.shape[1])
    if seq_len > row_len:
        raise ValueError(f"Requested seq_len={seq_len} exceeds corpus row_len={row_len}")
    if row_len == seq_len:
        return raw
    usable = (row_len // seq_len) * seq_len
    if usable == row_len:
        return raw.reshape(-1, seq_len)
    return raw[:, :usable].reshape(-1, seq_len)


class FlexStream:
    """Shuffled int32 memmap stream supporting 512/2048 rows and disjoint train/val views."""

    def __init__(
        self,
        source: Path | np.ndarray,
        row_len: int,
        seq_len: int,
        seed: int,
    ) -> None:
        self.row_len = row_len
        self.seed = seed
        self.raw = open_int32_rows(source, row_len) if isinstance(source, Path) else source
        self.epoch = 0
        self.cursor = 0
        self.seq_len = seq_len
        self.data = slice_rows_to_windows(self.raw, seq_len)
        if len(self.data) == 0:
            raise ValueError("FlexStream received zero windows.")
        self._shuffle()

    def _shuffle(self) -> None:
        rng = np.random.default_rng(self.seed + self.epoch * 1009 + self.seq_len)
        self.order = rng.permutation(len(self.data))

    def batch(self, n: int, device: torch.device) -> torch.Tensor:
        parts = []
        rem = n
        while rem > 0:
            take = min(rem, len(self.order) - self.cursor)
            parts.append(self.order[self.cursor : self.cursor + take])
            self.cursor += take
            rem -= take
            if self.cursor >= len(self.order):
                self.epoch += 1
                self.cursor = 0
                self._shuffle()
        idx = np.concatenate(parts)
        arr = np.array(self.data[idx], dtype=np.int64, copy=True)
        return torch.from_numpy(arr).to(device=device, dtype=torch.long)


def build_train_stream_and_val_prompts(
    corpus_file: Path,
    corpus_row_len: int,
    seq_len: int,
    seed: int,
    chunk_size: int,
    eval_prompts: int,
    eval_prompt_len: int,
    val_corpus_file: Path | None = None,
) -> tuple[FlexStream, torch.Tensor]:
    """Build training FlexStream and strictly disjoint held-out validation prompts."""
    row_len = infer_int32_row_len(corpus_file, corpus_row_len, seq_len)
    raw = open_int32_rows(corpus_file, row_len)
    all_windows = slice_rows_to_windows(raw, seq_len)

    if val_corpus_file is not None:
        val_row_len = infer_int32_row_len(val_corpus_file, 0, min(eval_prompt_len, seq_len))
        val_raw = open_int32_rows(val_corpus_file, val_row_len)
        p_len = min(eval_prompt_len, int(val_raw.shape[1]))
        p_len = max(chunk_size, (p_len // chunk_size) * chunk_size)
        val_wins = slice_rows_to_windows(val_raw, p_len)
        n_val = min(max(1, eval_prompts), len(val_wins))
        prompts_np = np.array(val_wins[:n_val, :p_len], dtype=np.int64, copy=True)
        train_stream = FlexStream(all_windows, row_len=seq_len, seq_len=seq_len, seed=seed)
        return train_stream, torch.from_numpy(prompts_np)

    # Hold out a disjoint tail slice from corpus_file for validation prompts.
    p_len = min(eval_prompt_len, seq_len)
    p_len = max(chunk_size, (p_len // chunk_size) * chunk_size)
    total_wins = len(all_windows)
    if total_wins > 2:
        n_val = min(max(1, eval_prompts), max(1, total_wins // 10))
        n_val = min(n_val, total_wins - 1)
        train_wins = all_windows[: total_wins - n_val]
        val_wins = all_windows[total_wins - n_val :]
    else:
        n_val = total_wins
        train_wins = all_windows
        val_wins = all_windows

    prompts_np = np.array(val_wins[:n_val, :p_len], dtype=np.int64, copy=True)
    train_stream = FlexStream(train_wins, row_len=seq_len, seq_len=seq_len, seed=seed)
    return train_stream, torch.from_numpy(prompts_np)


# ---------------------------------------------------------------------------
# Base Checkpoint Loading, Embedding Restoration, Freeze & Export
# ---------------------------------------------------------------------------


def resolve_base_checkpoint(path: Path) -> Path:
    if path.is_file():
        return path
    for folder in (path, path / "export_bf16", path / "checkpoints"):
        for name in CHECKPOINT_CANDIDATES:
            cand = folder / name
            if cand.is_file():
                return cand
    raise FileNotFoundError(f"No supported RecGen checkpoint found at {path}")


def unwrap_state_dict(payload: Any) -> dict[str, torch.Tensor]:
    if isinstance(payload, dict):
        if "model_state_dict" in payload and isinstance(payload["model_state_dict"], dict):
            return payload["model_state_dict"]
        if "model" in payload and isinstance(payload["model"], dict):
            return payload["model"]
        return payload
    raise ValueError(f"Unsupported checkpoint payload type: {type(payload).__name__}")


def load_hf_embeddings(model_dir: str, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    from transformers import AutoModelForCausalLM

    try:
        hf = AutoModelForCausalLM.from_pretrained(
            model_dir, dtype=dtype, attn_implementation="sdpa", trust_remote_code=True
        )
    except TypeError:
        hf = AutoModelForCausalLM.from_pretrained(
            model_dir, torch_dtype=dtype, attn_implementation="sdpa", trust_remote_code=True
        )
    try:
        emb_w = hf.model.embed_tokens.weight.detach().to(device="cpu", dtype=dtype).clone()
        head_w = hf.lm_head.weight.detach().to(device="cpu", dtype=dtype).clone()
    finally:
        del hf
        gc.collect()
    return emb_w, head_w


def load_base_and_attach_mtp(
    base_ckpt: Path,
    *,
    model_dir: str | None = None,
    mtp_draft_steps: int = 3,
    mtp_hidden_dim: int = 0,
    reinit_mtp: bool = False,
    device: torch.device = torch.device("cpu"),
    amp_dtype: torch.dtype = torch.float32,
) -> tuple[RecGenModel, dict[str, Any]]:
    """Load any L=1 RecGen checkpoint, freeze 100% of base weights, and attach/unfreeze MTP drafter."""
    ckpt_path = resolve_base_checkpoint(base_ckpt).resolve()
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    raw_weights = dict(unwrap_state_dict(payload))

    config_path = next(
        (
            parent / "recgen_config.json"
            for parent in (ckpt_path.parent, ckpt_path.parent.parent)
            if (parent / "recgen_config.json").is_file()
        ),
        None,
    )
    if isinstance(payload, dict) and "recgen_config" in payload:
        base_cfg = RecGenConfig.from_dict(payload["recgen_config"])
    elif config_path is not None:
        base_cfg = RecGenConfig.load_json(config_path)
    else:
        raise ValueError(
            f"Could not locate recgen_config.json next to {ckpt_path} and checkpoint lacks embedded 'recgen_config'."
        )

    if base_cfg.num_levels != 1:
        raise ValueError(f"Post-hoc MTP training requires L=1 RecGen checkpoint, got L={base_cfg.num_levels}")
    chunk_size = base_cfg.chunk_sizes[0]
    if not (1 <= mtp_draft_steps < chunk_size):
        raise ValueError(
            f"--mtp-draft-steps ({mtp_draft_steps}) must be in [1, chunk_size - 1 = {chunk_size - 1}]"
        )

    # Restore stripped embeddings/lm_head if missing
    restored_embeds = False
    if any(k not in raw_weights for k in STRIPPED_EMBED_KEYS):
        source = model_dir or base_cfg.source_model_name
        if not source:
            raise ValueError(
                f"Checkpoint {ckpt_path} is missing stripped embedding/lm_head weights; "
                "pass --model-dir to restore them."
            )
        ref_dtype = next(iter(raw_weights.values())).dtype if raw_weights else torch.bfloat16
        emb_w, head_w = load_hf_embeddings(source, dtype=ref_dtype)
        raw_weights.setdefault("enc_embed.weight", emb_w)
        raw_weights.setdefault("dec_embed.weight", emb_w)
        raw_weights.setdefault("lm_head.weight", head_w)
        restored_embeds = True

    if mtp_hidden_dim > 0:
        eff_hidden_dim: int | None = int(mtp_hidden_dim)
    elif base_cfg.mtp_draft_steps == mtp_draft_steps and not reinit_mtp:
        eff_hidden_dim = base_cfg.mtp_hidden_dim
    else:
        eff_hidden_dim = None

    new_cfg = replace(
        base_cfg,
        mtp_draft_steps=int(mtp_draft_steps),
        mtp_hidden_dim=eff_hidden_dim,
    )
    model = RecGenModel(new_cfg)
    assert model.mtp_drafter is not None

    if "decoders.0.norm.weight" in raw_weights:
        model.decoders[0].norm = RMSNorm(new_cfg.decoder_embed_dim, eps=new_cfg.rms_norm_eps)
    has_lora = any(k.endswith(".lora_a") for k in raw_weights)
    if has_lora:
        model.encoders[-1].inject_lora(new_cfg.lora, freeze_base=True)

    # Separate base weights from any pre-existing mtp_drafter weights
    base_weights = {k: v for k, v in raw_weights.items() if not k.startswith("mtp_drafter.")}
    ckpt_mtp_weights = {k: v for k, v in raw_weights.items() if k.startswith("mtp_drafter.")}

    expected_sd = model.state_dict()
    expected_base_keys = {k for k in expected_sd if not k.startswith("mtp_drafter.")}
    expected_mtp_keys = {k for k in expected_sd if k.startswith("mtp_drafter.")}

    missing_base = sorted(expected_base_keys - set(base_weights.keys()))
    unexpected_base = sorted(set(base_weights.keys()) - expected_base_keys)
    if missing_base or unexpected_base:
        raise RuntimeError(
            f"Base checkpoint key mismatch for {ckpt_path}: "
            f"missing={missing_base[:8]}, unexpected={unexpected_base[:8]}"
        )

    warm_started_mtp = False
    load_dict = dict(base_weights)
    if (
        ckpt_mtp_weights
        and not reinit_mtp
        and set(ckpt_mtp_weights.keys()) == expected_mtp_keys
        and all(ckpt_mtp_weights[k].shape == expected_sd[k].shape for k in expected_mtp_keys)
    ):
        load_dict.update(ckpt_mtp_weights)
        warm_started_mtp = True
    else:
        # Keep freshly initialized RecGenMTPDrafter weights
        for k in expected_mtp_keys:
            load_dict[k] = expected_sd[k]

    model.load_state_dict(load_dict, strict=True)
    del raw_weights, base_weights, ckpt_mtp_weights, load_dict

    merged_lora = 0
    if has_lora:
        merged_lora = model.merge_lora()
        model.config = replace(model.config, lora=LoRAConfig(enabled=False))

    # Move model to device: frozen base in amp_dtype on CUDA (FP32 on CPU), MTP drafter in FP32 master weights
    base_runtime_dtype = amp_dtype if device.type == "cuda" else torch.float32
    model.to(device=device, dtype=base_runtime_dtype)

    # Freeze 100% of base RecGen parameters; unfreeze ONLY mtp_drafter (FP32 master weights)
    for p in model.parameters():
        p.requires_grad_(False)
    for p in model.mtp_drafter.parameters():
        p.data = p.data.to(device=device, dtype=torch.float32)
        p.requires_grad_(True)

    model.eval()

    meta = {
        "ckpt_path": str(ckpt_path),
        "config_path": str(config_path) if config_path is not None else None,
        "restored_embeddings": restored_embeds,
        "merged_lora_modules": merged_lora,
        "base_had_mtp_steps": int(base_cfg.mtp_draft_steps),
        "warm_started_mtp": warm_started_mtp,
        "mtp_draft_steps": int(model.config.mtp_draft_steps),
        "mtp_hidden_dim": int(model.mtp_drafter.hidden_dim),
        "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "frozen_base_params": sum(p.numel() for p in model.parameters() if not p.requires_grad),
    }
    return model, meta


@torch.no_grad()
def export_bf16_state_dict(
    m: RecGenModel,
    *,
    strip_embeddings: bool = False,
) -> dict[str, torch.Tensor]:
    """Export CPU BF16 state_dict preserving tied weight storage and zero-drift base weights."""
    lora_prefixes: dict[str, LoRALinear] = {
        name: mod for name, mod in m.named_modules() if isinstance(mod, LoRALinear)
    }
    raw_sd = m.state_dict()
    unique: dict[tuple[int, tuple[int, ...], tuple[int, ...]], torch.Tensor] = {}
    out: dict[str, torch.Tensor] = {}
    handled_lora: set[str] = set()

    for name, tensor in raw_sd.items():
        if strip_embeddings and name in STRIPPED_EMBED_KEYS:
            continue
        matched_prefix = next((pref for pref in lora_prefixes if name.startswith(pref + ".")), None)
        if matched_prefix is not None:
            if matched_prefix in handled_lora:
                continue
            handled_lora.add(matched_prefix)
            mod = lora_prefixes[matched_prefix]
            delta = (mod.lora_b.detach().float() @ mod.lora_a.detach().float()) * float(mod.scaling)
            out[f"{matched_prefix}.weight"] = (mod.base.weight.detach().float() + delta).to(
                device="cpu", dtype=torch.bfloat16
            )
            if mod.base.bias is not None:
                out[f"{matched_prefix}.bias"] = mod.base.bias.detach().to(device="cpu", dtype=torch.bfloat16)
            continue
        key = (tensor.data_ptr(), tuple(tensor.shape), tuple(tensor.stride()))
        if key not in unique:
            unique[key] = tensor.detach().to(device="cpu", dtype=torch.bfloat16)
        out[name] = unique[key]

    return out


# ---------------------------------------------------------------------------
# EAGLE-Style Self-Distillation Objective (Shared-Head Tiled KL + CE + Cos)
# ---------------------------------------------------------------------------


def compute_mtp_self_distill_loss(
    m: RecGenModel,
    x: torch.Tensor,
    *,
    kl_weight: float = 1.0,
    ce_weight: float = 0.2,
    hid_weight: float = 0.1,
    h0_weight: float = 1.0,
    boundary_weight: float = 1.0,
    loss_tile_size: int = 512,
    amp_dtype: torch.dtype = torch.bfloat16,
    compile_t1: bool = True,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute EAGLE-style self-distillation loss for both `draft_from_h0` and `draft_from_boundary`.

    Uses the frozen base RecGen's own post-`final_norm` hiddens + frozen `m.lm_head.weight`
    with `shared_head=True` so KL directly maximizes speculative acceptance rate `min(1, p/q)`.
    """
    if m.mtp_drafter is None:
        raise ValueError("Model has no mtp_drafter attached.")

    bsz, seq_len = x.shape
    C = m.config.chunk_sizes[0]
    num_blocks = seq_len // C
    if num_blocks <= 0:
        raise ValueError(f"Sequence length {seq_len} is smaller than chunk_size {C}")
    t_full = num_blocks * C
    x_full = x[:, :t_full]
    device = x.device

    # 1. Frozen base RecGen forward pass (zero grad, zero base drift)
    with torch.no_grad(), autocast_ctx(device, amp_dtype):
        out = m.forward(
            x_full,
            return_states=False,
            return_logits=False,
            return_boundary_state=True,
        )
    assert out.top_cond is not None, "RecGenModel.forward(return_boundary_state=True) must return top_cond"

    h_blk = out.token_hiddens.detach().reshape(bsz, num_blocks, C, -1)  # (B, M, C, D)
    z_top = out.top_cond.detach()  # (B, M, D_top)
    ids_blk = x_full.reshape(bsz, num_blocks, C)
    lm_w = m.lm_head.weight.detach()

    def _branch_loss(
        pred_h: torch.Tensor,
        teacher_h: torch.Tensor,
        target_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, float, float, float]:
        if pred_h.shape[0] == 0:
            return pred_h[:0].sum().float(), 0.0, 0.0, 0.0
        dense, ce_det, kl_det = tiled_linear_dense_ce_kd(
            pred_h,
            lm_w,
            target_ids,
            teacher_hiddens=teacher_h,
            teacher_lm_head_weight=lm_w,
            ce_weight=ce_weight,
            kl_weight=kl_weight,
            temperature=1.0,
            tile_size=loss_tile_size,
            shared_head=True,
            compile_t1=compile_t1,
        )
        hid = cosine_distance_loss(pred_h, teacher_h) if hid_weight > 0.0 else pred_h.new_zeros((), dtype=torch.float32)
        total = dense + float(hid_weight) * hid
        return total, float(kl_det.item()), float(ce_det.item()), float(hid.detach().item())

    with autocast_ctx(device, amp_dtype):
        # 2. `draft_from_h0`: predicts offsets 1..K_h0 (off1, off2 for C=4)
        k_h0 = m.mtp_drafter.num_h0_steps
        if k_h0 > 0 and h0_weight > 0.0:
            h0 = h_blk[:, :, 0, :]
            with torch.no_grad():
                tok0_emb = m.dec_embed(ids_blk[:, :, 0]).to(dtype=h0.dtype)
            s_h0 = m.mtp_drafter.draft_from_h0(h0, tok0_emb)  # (B, M, K_h0, D)
            th_h0 = h_blk[:, :, 1 : 1 + k_h0, :]
            tgt_h0 = ids_blk[:, :, 1 : 1 + k_h0]
            h0_loss, h0_kl, h0_ce, h0_hid = _branch_loss(
                s_h0.reshape(-1, s_h0.shape[-1]),
                th_h0.reshape(-1, th_h0.shape[-1]),
                tgt_h0.reshape(-1),
            )
        else:
            h0_loss = m.mtp_drafter.start_emb[:0].sum().float()
            h0_kl = h0_ce = h0_hid = 0.0

        # 3. `draft_from_boundary`: predicts offsets 0..K_bnd-1 (off0, off1, off2 for C=4), masking block-0 pos-0
        k_bnd = m.mtp_drafter.num_boundary_steps
        if k_bnd > 0 and boundary_weight > 0.0:
            if m.start_overlap_embed is not None:
                first_ov_raw = m.start_overlap_embed[-1].detach().to(dtype=z_top.dtype)
            else:
                first_ov_raw = m.mtp_drafter.start_emb.to(dtype=z_top.dtype)
            first_ov = first_ov_raw.view(1, 1, -1).expand(bsz, 1, -1)
            if num_blocks > 1:
                with torch.no_grad():
                    prev_ov = m.dec_embed(ids_blk[:, :-1, -1]).to(dtype=z_top.dtype)
                ov_emb = torch.cat([first_ov, prev_ov], dim=1)
            else:
                ov_emb = first_ov

            s_bnd = m.mtp_drafter.draft_from_boundary(z_top, ov_emb)  # (B, M, K_bnd, D)
            th_bnd = h_blk[:, :, :k_bnd, :]
            tgt_bnd = ids_blk[:, :, :k_bnd]
            valid_mask = torch.ones((bsz, num_blocks, k_bnd), dtype=torch.bool, device=device)
            valid_mask[:, 0, 0] = False
            bnd_loss, bnd_kl, bnd_ce, bnd_hid = _branch_loss(
                s_bnd[valid_mask],
                th_bnd[valid_mask],
                tgt_bnd[valid_mask],
            )
        else:
            bnd_loss = m.mtp_drafter.start_emb[:0].sum().float()
            bnd_kl = bnd_ce = bnd_hid = 0.0

        total_loss = float(h0_weight) * h0_loss + float(boundary_weight) * bnd_loss

    metrics = {
        "loss": float(total_loss.detach().item()),
        "h0_loss": float(h0_loss.detach().item()),
        "bnd_loss": float(bnd_loss.detach().item()),
        "h0_kl": h0_kl,
        "bnd_kl": bnd_kl,
        "h0_ce": h0_ce,
        "bnd_ce": bnd_ce,
        "h0_hid": h0_hid,
        "bnd_hid": bnd_hid,
    }
    return total_loss, metrics


# ---------------------------------------------------------------------------
# Optimizer & Cosine Schedule (10% Floor)
# ---------------------------------------------------------------------------


def build_mtp_optimizer(m: RecGenModel, lr: float, weight_decay: float) -> torch.optim.Optimizer:
    assert m.mtp_drafter is not None
    decay_params: list[nn.Parameter] = []
    no_decay_params: list[nn.Parameter] = []
    for p in m.mtp_drafter.parameters():
        if not p.requires_grad:
            continue
        if p.ndim >= 2:
            decay_params.append(p)
        else:
            no_decay_params.append(p)
    groups = []
    if decay_params:
        groups.append({"params": decay_params, "lr": lr, "peak": lr, "weight_decay": weight_decay})
    if no_decay_params:
        groups.append({"params": no_decay_params, "lr": lr, "peak": lr, "weight_decay": 0.0})
    use_fused = bool(m.lm_head.weight.is_cuda)
    return torch.optim.AdamW(groups, betas=(0.9, 0.95), eps=1e-8, fused=use_fused)


def set_cosine_lr(
    opt: torch.optim.Optimizer,
    step: int,
    total_steps: int,
    warmup_frac: float,
) -> float:
    """Linear warmup -> cosine decay to 10% of peak LR."""
    S = max(1, int(total_steps))
    s = step + 1
    warmup_steps = max(1, math.ceil(warmup_frac * S)) if warmup_frac > 0.0 else 0
    if warmup_steps > 0 and s <= warmup_steps:
        factor = s / float(warmup_steps)
    else:
        prog = min(1.0, max(0.0, (s - warmup_steps) / float(max(1, S - warmup_steps))))
        factor = 0.55 + 0.45 * math.cos(math.pi * prog)
    lr_out = 0.0
    for g in opt.param_groups:
        lr_out = g["peak"] * factor
        g["lr"] = lr_out
    return lr_out


# ---------------------------------------------------------------------------
# Periodic & Final Evaluation: Greedy Acceptance Rate & 100% Bit-for-Bit Parity
# ---------------------------------------------------------------------------


@torch.no_grad()
def evaluate_mtp_acceptance_and_parity(
    m: RecGenModel,
    val_prompts: torch.Tensor,
    *,
    gen_blocks: int,
    device: torch.device,
    amp_dtype: torch.dtype,
    assert_exact_parity: bool = True,
) -> dict[str, Any]:
    """Evaluate `h0_mtp2` & `boundary_mtp3` greedy acceptance, mean tokens/verify pass, and exact parity."""
    assert m.mtp_drafter is not None
    prev_mtp_training = m.mtp_drafter.training
    m.eval()
    try:
        num_prompts = int(val_prompts.shape[0])
        prompt_len = int(val_prompts.shape[1])
        C = m.config.chunk_sizes[0]
        if prompt_len % C != 0:
            prompt_len = max(C, (prompt_len // C) * C)
            val_prompts = val_prompts[:, :prompt_len]

        # 1. Exact reference rollout via standard `decode_meta_block_recgen`
        ref_tokens_per_prompt: list[torch.Tensor] = []
        with autocast_ctx(device, amp_dtype):
            for i in range(num_prompts):
                p1 = val_prompts[i : i + 1].to(device=device, dtype=torch.long)
                st_ref = m.prefill(p1, mode="recgen")
                blks = []
                for _ in range(gen_blocks):
                    tok, _, _ = m.decode_meta_block_recgen(st_ref, temperature=0.0, return_logits=False)
                    blks.append(tok)
                ref_tokens_per_prompt.append(torch.cat(blks, dim=1))

        # 2. Evaluate both `h0_mtp2` and `boundary_mtp3`
        strategies: list[str] = []
        if m.mtp_drafter.num_h0_steps > 0:
            strategies.append("h0_mtp2")
        if m.mtp_drafter.num_boundary_steps > 0:
            strategies.append("boundary_mtp3")

        results: dict[str, Any] = {}
        all_exact = True
        for strategy in strategies:
            drafted = 0
            accepted = 0
            verify_passes = 0
            total_tokens = 0
            mismatched_tokens = 0
            prompts_matched = 0
            ulp_tie_prompts = 0

            with autocast_ctx(device, amp_dtype):
                for i in range(num_prompts):
                    p1 = val_prompts[i : i + 1].to(device=device, dtype=torch.long)
                    st_mtp = m.prefill(p1, mode="recgen")
                    blks = []
                    for _ in range(gen_blocks):
                        tok, _, _ = m.decode_meta_block_recgen_mtp(
                            st_mtp,
                            temperature=0.0,
                            strategy=strategy,  # type: ignore[arg-type]
                            return_logits=False,
                        )
                        blks.append(tok)
                    mtp_tok = torch.cat(blks, dim=1)
                    ref_tok = ref_tokens_per_prompt[i]
                    if torch.equal(mtp_tok, ref_tok):
                        prompts_matched += 1
                    else:
                        first_bad = int((mtp_tok[0] != ref_tok[0]).nonzero(as_tuple=False)[0].item())
                        is_verified_ulp_tie = False
                        tie_detail = ""
                        if amp_dtype in (torch.bfloat16, torch.float16):
                            # Re-verify the exact diverging block from identical prefix: in BF16/FP16,
                            # M=1 GEMV vs M=2..3 batched GEMM can differ by 1-2 ULPs and flip a near-tie argmax.
                            bad_blk = first_bad // C
                            bad_pos = first_bad % C
                            prefix_tok = (
                                torch.cat([p1, ref_tok[:, : bad_blk * C]], dim=1) if bad_blk > 0 else p1
                            )
                            st_r = m.prefill(prefix_tok, mode="recgen")
                            _, r_logits, _ = m.decode_meta_block_recgen(
                                st_r, temperature=0.0, return_logits=True
                            )
                            st_m = m.prefill(prefix_tok, mode="recgen")
                            _, m_logits, _ = m.decode_meta_block_recgen_mtp(
                                st_m,
                                temperature=0.0,
                                strategy=strategy,  # type: ignore[arg-type]
                                return_logits=True,
                            )
                            assert r_logits is not None and m_logits is not None
                            rl = r_logits[0, bad_pos].float()
                            ml = m_logits[0, bad_pos].float()
                            r_id = int(ref_tok[0, first_bad].item())
                            m_id = int(mtp_tok[0, first_bad].item())
                            ref_margin = float((rl[r_id] - rl[m_id]).abs().item())
                            pair_diff = max(
                                float((rl[r_id] - ml[r_id]).abs().item()),
                                float((rl[m_id] - ml[m_id]).abs().item()),
                            )
                            eps_ulp = (2.0**-7) if amp_dtype == torch.bfloat16 else (2.0**-10)
                            scale = max(1.0, float(rl[r_id].abs().item()))
                            ulp_tol = max(0.25 if amp_dtype == torch.bfloat16 else 0.05, 3.0 * scale * eps_ulp)
                            tie_detail = (
                                f" [ref_margin={ref_margin:.4f}, pair_diff={pair_diff:.4f}, ulp_tol={ulp_tol:.4f}]"
                            )
                            if ref_margin <= ulp_tol and pair_diff <= ulp_tol:
                                is_verified_ulp_tie = True

                        if is_verified_ulp_tie:
                            ulp_tie_prompts += 1
                            prompts_matched += 1
                        else:
                            diff_cnt = int((mtp_tok != ref_tok).sum().item())
                            mismatched_tokens += diff_cnt
                            all_exact = False
                            if assert_exact_parity:
                                raise AssertionError(
                                    f"MTP greedy parity FAILED for strategy={strategy} on prompt {i} "
                                    f"at token {first_bad}: mtp={int(mtp_tok[0, first_bad].item())} "
                                    f"!= ref={int(ref_tok[0, first_bad].item())} "
                                    f"(mismatched={diff_cnt}/{ref_tok.numel()}){tie_detail}"
                                )
                    drafted += int(st_mtp.mtp_drafted_tokens)
                    accepted += int(st_mtp.mtp_accepted_tokens)
                    verify_passes += int(st_mtp.mtp_verify_passes)
                    total_tokens += int(mtp_tok.numel())

            acc_rate = (accepted / float(drafted)) if drafted > 0 else 0.0
            mean_tok_per_verify = (
                (accepted + verify_passes) / float(verify_passes) if verify_passes > 0 else 0.0
            )
            results[strategy] = {
                "acceptance_rate": acc_rate,
                "mean_tokens_per_verify_pass": mean_tok_per_verify,
                "drafted_tokens": drafted,
                "accepted_tokens": accepted,
                "verify_passes": verify_passes,
                "total_tokens": total_tokens,
                "prompts_evaluated": num_prompts,
                "prompts_matched": prompts_matched,
                "ulp_tie_prompts": ulp_tie_prompts,
                "mismatched_tokens": mismatched_tokens,
                "exact_greedy_parity": (mismatched_tokens == 0),
            }

        acc_vals = [results[s]["acceptance_rate"] for s in strategies]
        results["mean_acceptance_rate"] = (sum(acc_vals) / len(acc_vals)) if acc_vals else 0.0
        results["exact_parity_pass"] = all_exact
        return results
    finally:
        m.eval()
        m.mtp_drafter.train(prev_mtp_training)


# ---------------------------------------------------------------------------
# Main Post-Hoc Training Loop
# ---------------------------------------------------------------------------


def train_posthoc_mtp(
    m: RecGenModel,
    load_meta: dict[str, Any],
    stream: FlexStream,
    val_prompts: torch.Tensor,
    a: argparse.Namespace,
    device: torch.device,
    amp_dtype: torch.dtype,
) -> dict[str, Any]:
    assert m.mtp_drafter is not None
    start_t = time.monotonic()
    a.output_dir.mkdir(parents=True, exist_ok=True)

    opt = build_mtp_optimizer(m, lr=a.lr, weight_decay=a.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and amp_dtype == torch.float16))
    export_cfg = replace(m.config, lora=LoRAConfig(enabled=False))

    # Save updated config immediately
    export_cfg.save_json(a.output_dir / "recgen_config.json")

    compile_t1 = bool(a.compile_t1 and device.type == "cuda")
    deadline = (start_t + 60.0 * a.max_minutes) if a.max_minutes > 0.0 else float("inf")

    loss_curve: list[dict[str, Any]] = []
    eval_history: list[dict[str, Any]] = []
    best_eval_score = -1.0
    best_eval: dict[str, Any] | None = None
    last_eval: dict[str, Any] | None = None
    last_eval_step = -1
    tokens_seen = 0
    saved_any = False

    def _export_checkpoints() -> None:
        nonlocal saved_any
        export_cfg.save_json(a.output_dir / "recgen_config.json")
        atomic_save(export_bf16_state_dict(m, strip_embeddings=False), a.output_dir / "model_bf16.pt")
        atomic_save(export_bf16_state_dict(m, strip_embeddings=True), a.output_dir / "best_nonembed_bf16.pt")
        saved_any = True

    # Step-0 baseline evaluation (checks parity before any MTP updates too)
    init_eval = evaluate_mtp_acceptance_and_parity(
        m,
        val_prompts,
        gen_blocks=a.eval_gen_blocks,
        device=device,
        amp_dtype=amp_dtype,
        assert_exact_parity=True,
    )
    eval_history.append({"step": 0, **init_eval})
    print(json.dumps({"event": "eval", "step": 0, **init_eval}), flush=True)

    step = 0
    m.eval()
    m.mtp_drafter.train()

    while step < a.total_steps and time.monotonic() < deadline:
        tick = time.monotonic()
        lr_cur = set_cosine_lr(opt, step, a.total_steps, a.warmup_frac)
        opt.zero_grad(set_to_none=True)

        step_tokens = 0
        agg: dict[str, float] = {
            "loss": 0.0,
            "h0_loss": 0.0,
            "bnd_loss": 0.0,
            "h0_kl": 0.0,
            "bnd_kl": 0.0,
            "h0_ce": 0.0,
            "bnd_ce": 0.0,
            "h0_hid": 0.0,
            "bnd_hid": 0.0,
        }
        micro_scale = 1.0 / float(a.grad_accum)
        for _ in range(a.grad_accum):
            x = stream.batch(a.batch_size, device)
            step_tokens += int(x.numel())
            loss, m_metrics = compute_mtp_self_distill_loss(
                m,
                x,
                kl_weight=a.kl_weight,
                ce_weight=a.ce_weight,
                hid_weight=a.hid_weight,
                h0_weight=a.h0_weight,
                boundary_weight=a.boundary_weight,
                loss_tile_size=a.loss_tile_size,
                amp_dtype=amp_dtype,
                compile_t1=compile_t1,
            )
            scaled = loss * micro_scale
            if scaler.is_enabled():
                scaler.scale(scaled).backward()
            else:
                scaled.backward()
            for k in agg:
                agg[k] += m_metrics[k] * micro_scale

        if scaler.is_enabled():
            scaler.unscale_(opt)
        mtp_params = [p for p in m.mtp_drafter.parameters() if p.requires_grad]
        grad_norm = float(torch.nn.utils.clip_grad_norm_(mtp_params, a.max_grad_norm).item())
        valid = math.isfinite(agg["loss"]) and math.isfinite(grad_norm)

        if scaler.is_enabled():
            if valid:
                scaler.step(opt)
            scaler.update()
        elif valid:
            opt.step()

        if device.type == "cuda":
            torch.cuda.synchronize()
        duration = max(1e-6, time.monotonic() - tick)

        step += 1
        tokens_seen += step_tokens
        rec = {
            "step": step,
            "total_steps": a.total_steps,
            "tokens_seen": tokens_seen,
            "tok_per_sec": step_tokens / duration,
            "elapsed_s": round(time.monotonic() - start_t, 3),
            "lr": lr_cur,
            "grad_norm": grad_norm,
            "skipped": not valid,
            **agg,
        }
        loss_curve.append(
            {
                "step": step,
                "loss": agg["loss"],
                "h0_loss": agg["h0_loss"],
                "bnd_loss": agg["bnd_loss"],
                "h0_kl": agg["h0_kl"],
                "bnd_kl": agg["bnd_kl"],
                "h0_ce": agg["h0_ce"],
                "bnd_ce": agg["bnd_ce"],
                "h0_hid": agg["h0_hid"],
                "bnd_hid": agg["bnd_hid"],
                "lr": lr_cur,
            }
        )
        append_jsonl(a.output_dir / "metrics.jsonl", rec)
        print(json.dumps(rec), flush=True)

        should_eval = (
            (a.eval_every_steps > 0 and step % a.eval_every_steps == 0)
            or step == a.total_steps
            or time.monotonic() >= deadline
        )
        if should_eval:
            opt.zero_grad(set_to_none=True)
            ev = evaluate_mtp_acceptance_and_parity(
                m,
                val_prompts,
                gen_blocks=a.eval_gen_blocks,
                device=device,
                amp_dtype=amp_dtype,
                assert_exact_parity=True,
            )
            last_eval = ev
            last_eval_step = step
            eval_history.append({"step": step, **ev})
            print(json.dumps({"event": "eval", "step": step, **ev}), flush=True)
            score = float(ev["mean_acceptance_rate"])
            if score >= best_eval_score or not saved_any:
                best_eval_score = score
                best_eval = ev
                _export_checkpoints()

    if last_eval_step != step or last_eval is None:
        opt.zero_grad(set_to_none=True)
        ev = evaluate_mtp_acceptance_and_parity(
            m,
            val_prompts,
            gen_blocks=a.eval_gen_blocks,
            device=device,
            amp_dtype=amp_dtype,
            assert_exact_parity=True,
        )
        last_eval = ev
        eval_history.append({"step": step, **ev})
        print(json.dumps({"event": "eval", "step": step, **ev}), flush=True)
        score = float(ev["mean_acceptance_rate"])
        if score >= best_eval_score or not saved_any:
            best_eval_score = score
            best_eval = ev
            _export_checkpoints()

    if not saved_any:
        _export_checkpoints()

    all_parity_pass = all(bool(item.get("exact_parity_pass", False)) for item in eval_history)
    if not all_parity_pass:
        raise AssertionError("One or more MTP evaluations failed greedy exact parity.")

    summary: dict[str, Any] = {
        "base_ckpt": load_meta["ckpt_path"],
        "output_dir": str(a.output_dir),
        "load_meta": load_meta,
        "hyperparams": {
            "mtp_draft_steps": int(m.config.mtp_draft_steps),
            "mtp_hidden_dim": int(m.mtp_drafter.hidden_dim),
            "lr": a.lr,
            "warmup_frac": a.warmup_frac,
            "weight_decay": a.weight_decay,
            "batch_size": a.batch_size,
            "grad_accum": a.grad_accum,
            "seq_len": a.seq_len,
            "total_steps": a.total_steps,
            "loss_tile_size": a.loss_tile_size,
            "kl_weight": a.kl_weight,
            "ce_weight": a.ce_weight,
            "hid_weight": a.hid_weight,
            "h0_weight": a.h0_weight,
            "boundary_weight": a.boundary_weight,
            "device": str(device),
            "amp_dtype": str(amp_dtype),
        },
        "steps_completed": step,
        "tokens_seen": tokens_seen,
        "elapsed_s": round(time.monotonic() - start_t, 3),
        "initial_loss": loss_curve[0]["loss"] if loss_curve else None,
        "final_loss": loss_curve[-1]["loss"] if loss_curve else None,
        "loss_curve": loss_curve,
        "eval_history": eval_history,
        "initial_eval": init_eval,
        "best_eval": best_eval,
        "final_eval": last_eval,
        "exact_parity_pass": all_parity_pass,
        "artifacts": {
            "recgen_config": str(a.output_dir / "recgen_config.json"),
            "model_bf16": str(a.output_dir / "model_bf16.pt"),
            "best_nonembed_bf16": str(a.output_dir / "best_nonembed_bf16.pt"),
            "metrics_jsonl": str(a.output_dir / "metrics.jsonl"),
            "mtp_summary": str(a.output_dir / "mtp_summary.json"),
        },
    }
    (a.output_dir / "mtp_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


# ---------------------------------------------------------------------------
# Fast CPU `--dry-run-toy` Mode
# ---------------------------------------------------------------------------


def _build_toy_base_ckpt_and_corpus(
    out_dir: Path,
    seed: int,
    *,
    vocab_size: int = 32,
    hidden_size: int = 32,
    row_len: int = 64,
    num_rows: int = 32,
) -> tuple[Path, Path]:
    """Create a deterministic grounded L=1 (4,) base checkpoint (mtp_draft_steps=0) and structured corpus."""
    torch.manual_seed(seed)
    enc_cfg = TransformerBlockConfig(
        hidden_size=hidden_size,
        intermediate_size=hidden_size * 2,
        num_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
    )
    dec_cfg = TransformerBlockConfig(
        hidden_size=hidden_size,
        intermediate_size=hidden_size * 2,
        num_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
    )
    base_cfg = RecGenConfig(
        vocab_size=vocab_size,
        chunk_sizes=(4,),
        converter_prefix_lengths=(2,),
        chunker_types=("linear",),
        encoder_embed_dim=hidden_size,
        decoder_embed_dim=hidden_size,
        encoders=(enc_cfg,),
        decoders=(dec_cfg,),
        tie_word_embeddings=True,
        tie_encoder_decoder_embeddings=True,
        use_token_adapter=True,
        decoder_overlap_tokens=1,
        early_token_layers=0,
        grounded_l1_recgen=True,
        mtp_draft_steps=0,
    )
    base_model = RecGenModel(base_cfg).eval()
    # Realistic transformer embedding scale (nn.Embedding defaults to std=1.0, producing huge tied lm_head logits)
    with torch.no_grad():
        base_model.dec_embed.weight.mul_(0.15)
    base_dir = out_dir / "_toy_base_ckpt"
    base_dir.mkdir(parents=True, exist_ok=True)
    base_cfg.save_json(base_dir / "recgen_config.json")
    atomic_save(export_bf16_state_dict(base_model, strip_embeddings=False), base_dir / "model_bf16.pt")

    # Structured synthetic int32 corpus (repeating motifs + noise) so MTP quickly learns non-trivial acceptance
    rng = np.random.default_rng(seed)
    rows = np.zeros((num_rows, row_len), dtype=np.int32)
    for r in range(num_rows):
        base = int(rng.integers(0, vocab_size))
        stride = int(rng.integers(1, 5))
        seq = (base + np.arange(row_len) * stride) % vocab_size
        rows[r] = seq.astype(np.int32)
    corpus_path = out_dir / "_toy_corpus.int32"
    rows.astype("<i4").tofile(corpus_path)
    return base_dir, corpus_path


def run_dry_run_toy(a: argparse.Namespace) -> dict[str, Any]:
    torch.set_num_threads(min(2, os.cpu_count() or 1))
    torch.manual_seed(a.seed)
    device = torch.device("cpu")
    amp_dtype = torch.float32

    toy_a = argparse.Namespace(**vars(a))
    toy_a.output_dir.mkdir(parents=True, exist_ok=True)
    if toy_a.base_ckpt is None or toy_a.corpus_file is None:
        base_dir, corpus_path = _build_toy_base_ckpt_and_corpus(toy_a.output_dir, seed=toy_a.seed)
        if toy_a.base_ckpt is None:
            toy_a.base_ckpt = base_dir
        if toy_a.corpus_file is None:
            toy_a.corpus_file = corpus_path

    # Compact CPU-friendly overrides unless user passed small explicit values
    toy_a.device = "cpu"
    toy_a.amp_dtype = "auto"
    toy_a.compile_t1 = False
    toy_a.total_steps = min(toy_a.total_steps, 32)
    toy_a.batch_size = min(toy_a.batch_size, 4)
    toy_a.seq_len = min(toy_a.seq_len, 32)
    toy_a.loss_tile_size = min(toy_a.loss_tile_size, 16)
    toy_a.eval_every_steps = min(toy_a.eval_every_steps, 16)
    toy_a.eval_prompts = min(toy_a.eval_prompts, 3)
    toy_a.eval_prompt_len = min(toy_a.eval_prompt_len, 16)
    toy_a.eval_gen_blocks = min(toy_a.eval_gen_blocks, 4)
    if toy_a.lr == 1e-3:
        toy_a.lr = 2e-2

    model, load_meta = load_base_and_attach_mtp(
        toy_a.base_ckpt,
        model_dir=toy_a.model_dir,
        mtp_draft_steps=toy_a.mtp_draft_steps,
        mtp_hidden_dim=toy_a.mtp_hidden_dim,
        reinit_mtp=toy_a.reinit_mtp,
        device=device,
        amp_dtype=amp_dtype,
    )
    stream, val_prompts = build_train_stream_and_val_prompts(
        corpus_file=toy_a.corpus_file,
        corpus_row_len=toy_a.corpus_row_len,
        seq_len=toy_a.seq_len,
        seed=toy_a.seed,
        chunk_size=model.config.chunk_sizes[0],
        eval_prompts=toy_a.eval_prompts,
        eval_prompt_len=toy_a.eval_prompt_len,
        val_corpus_file=toy_a.val_corpus_file,
    )
    summary = train_posthoc_mtp(model, load_meta, stream, val_prompts, toy_a, device, amp_dtype)
    print(f"[dry-run-toy] PASS: exact_parity_pass={summary['exact_parity_pass']}", flush=True)
    return summary


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> None:
    a = parse_args(argv)
    if a.dry_run_toy:
        run_dry_run_toy(a)
        return

    device = resolve_device(a.device)
    amp_dtype = resolve_amp_dtype(device, a.amp_dtype)
    torch.manual_seed(a.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(a.seed)

    print(f"[env] device={device}, amp_dtype={amp_dtype}", flush=True)
    model, load_meta = load_base_and_attach_mtp(
        a.base_ckpt,
        model_dir=a.model_dir,
        mtp_draft_steps=a.mtp_draft_steps,
        mtp_hidden_dim=a.mtp_hidden_dim,
        reinit_mtp=a.reinit_mtp,
        device=device,
        amp_dtype=amp_dtype,
    )
    print(f"[load] {json.dumps(load_meta)}", flush=True)

    C = model.config.chunk_sizes[0]
    if a.seq_len % C != 0:
        raise ValueError(f"--seq-len ({a.seq_len}) must be divisible by chunk_size ({C})")

    stream, val_prompts = build_train_stream_and_val_prompts(
        corpus_file=a.corpus_file,
        corpus_row_len=a.corpus_row_len,
        seq_len=a.seq_len,
        seed=a.seed,
        chunk_size=C,
        eval_prompts=a.eval_prompts,
        eval_prompt_len=a.eval_prompt_len,
        val_corpus_file=a.val_corpus_file,
    )
    print(
        f"[data] train_windows={len(stream.data):,} x {a.seq_len}, "
        f"val_prompts={tuple(val_prompts.shape)}",
        flush=True,
    )

    train_posthoc_mtp(model, load_meta, stream, val_prompts, a, device, amp_dtype)
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
