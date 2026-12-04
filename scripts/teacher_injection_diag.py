#!/usr/bin/env python3
"""Tier-1 #3 Diagnostic: Residual RMS audit & teacher boundary-state injection into student G^(1)."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from racgen.config import LoRAConfig, RacgenConfig
from racgen.convert import ConversionSpec, convert_from_hf_causal_lm
from racgen.distill import MemoryWatchdog
from racgen.model import RacgenModel
from run_r9700_poc import acquire_r9700_lock


def _rms_stats(t: torch.Tensor) -> dict[str, float]:
    rms = t.float().pow(2).mean(dim=-1).sqrt().reshape(-1)
    return {
        "p10": float(torch.quantile(rms, 0.10).item()),
        "median": float(torch.quantile(rms, 0.50).item()),
        "p90": float(torch.quantile(rms, 0.90).item()),
        "mean": float(rms.mean().item()),
    }


@torch.no_grad()
def _eval_offset_nlls(logits: torch.Tensor, targets: torch.Tensor, B: int, eval_start: int) -> dict[str, float]:
    # logits[:, k] predicts targets[:, k]
    lg = logits[:, eval_start:, :].float()
    tg = targets[:, eval_start:]
    loss_tok = F.cross_entropy(
        lg.reshape(-1, lg.shape[-1]), tg.reshape(-1), reduction="none"
    ).view(tg.shape)
    out: dict[str, float] = {
        "overall_nll": float(loss_tok.mean().item()),
        "overall_ppl": math.exp(float(loss_tok.mean().item())),
    }
    for off in range(B):
        idx = torch.arange(eval_start, targets.shape[1], device=targets.device)
        mask = (idx % B) == off
        if mask.any():
            m = float(loss_tok[:, mask].mean().item())
            out[f"off{off}_nll"] = m
            out[f"off{off}_ppl"] = math.exp(m)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Teacher boundary-state injection diagnostic")
    parser.add_argument("--teacher-id", default="Qwen/Qwen3-1.7B")
    parser.add_argument("--run-dir", default=None, help="Optional existing RACGEN run dir with racgen_bf16.pt")
    parser.add_argument("--wikitext-dir", default="data/wikitext-2-raw")
    parser.add_argument("--window-size", type=int, default=512)
    parser.add_argument("--num-windows", type=int, default=8)
    parser.add_argument("--out-json", default="runs/teacher_injection_diag.json")
    args = parser.parse_args()

    watchdog = MemoryWatchdog(min_start_ram_gib=8.0, min_runtime_ram_gib=4.0, min_free_vram_gib=2.0)
    watchdog.check(phase="start", device=None)

    with acquire_r9700_lock():
        from transformers import AutoModelForCausalLM, AutoTokenizer

        device = torch.device("cuda:0")
        tokenizer = AutoTokenizer.from_pretrained(args.teacher_id)
        teacher = AutoModelForCausalLM.from_pretrained(
            args.teacher_id, dtype=torch.bfloat16, device_map={"": device}
        )
        teacher.eval()

        if args.run_dir is not None:
            rdir = Path(args.run_dir)
            cfg = RacgenConfig.load_json(rdir / "racgen_config.json")
            student = RacgenModel(cfg)
            sd = torch.load(rdir / "racgen_bf16.pt", map_location="cpu", weights_only=False)
            student.load_state_dict(sd, strict=True)
            student.to(device=device, dtype=torch.bfloat16)
            report_map = json.loads((rdir / "conversion_report.json").read_text())["layer_mapping"]
            boundary_layer_idx = report_map[f"enc_{cfg.num_levels}"][-1]
        else:
            spec = ConversionSpec(
                chunk_sizes=(4,),
                lora=LoRAConfig(enabled=False),
                grounded_l1_racgen=True,
                boundary_biased_chunker=True,
            )
            student, report = convert_from_hf_causal_lm(teacher, spec)
            boundary_layer_idx = report.layer_mapping["enc_1"][-1]
        student.eval()

        B = student.meta_block_size
        test_path = Path(args.wikitext_dir) / "wiki.valid.raw"
        raw_ids = tokenizer.encode(test_path.read_text(encoding="utf-8")[:60_000], add_special_tokens=False)
        need = args.window_size * args.num_windows
        ids = torch.tensor(raw_ids[:need], dtype=torch.long, device=device).view(args.num_windows, args.window_size)
        num_blocks = args.window_size // B

        inner = getattr(teacher, "model", teacher)
        captured: list[torch.Tensor] = []

        def _hook(_m, _i, o):
            captured.append((o[0] if isinstance(o, tuple) else o).detach())

        hdl = inner.layers[boundary_layer_idx].register_forward_hook(_hook)
        try:
            with torch.no_grad():
                t_out = teacher(input_ids=ids, use_cache=False)
                t_logits = t_out.logits
                t_emb = inner.embed_tokens(ids)
        finally:
            hdl.remove()
        t_bnd_full = captured[0]  # (W, T, D)
        end_idx = torch.arange(B - 1, num_blocks * B, B, device=device)
        t_bnd = t_bnd_full.index_select(1, end_idx)  # (W, num_blocks, D)

        # Stock reference shifted to match RACGEN indexing (position k predicts ids[:, k]).
        stock_logits_aligned = torch.cat([t_logits[:, :1, :], t_logits[:, :-1, :]], dim=1)
        stock_metrics = _eval_offset_nlls(stock_logits_aligned, ids, B, eval_start=B)

        # Normal student forward
        with torch.no_grad():
            s_out = student(ids, return_states=True)
            assert s_out.logits is not None and s_out.encoder_states is not None
            s_metrics = _eval_offset_nlls(s_out.logits, ids, B, eval_start=B)
            c0_out = student.chunkers[0](s_out.encoder_states[0])
            s_top = s_out.encoder_states[-1]

            # Teacher boundary injection directly into student local decoder G^(1)
            start = student.start_latent.to(t_bnd.dtype).view(1, 1, -1).expand(ids.shape[0], 1, -1)
            inj_top_cond = torch.cat([start, t_bnd[:, :-1, :]], dim=1)
            inj_h, _ = student._decode_top_down_all_levels(inj_top_cond, ids)
            inj_logits = student.lm_head(student.final_norm(inj_h))
            inj_raw_metrics = _eval_offset_nlls(inj_logits, ids, B, eval_start=B)

            # Also test scaled teacher boundary injection (normalized to match student top RMS)
            s_rms_med = _rms_stats(s_top)["median"]
            t_rms_med = _rms_stats(t_bnd)["median"]
            scale_to_s = s_rms_med / max(t_rms_med, 1e-6)
            inj_scaled_cond = torch.cat([start, t_bnd[:, :-1, :] * scale_to_s], dim=1)
            inj_sh, _ = student._decode_top_down_all_levels(inj_scaled_cond, ids)
            inj_s_logits = student.lm_head(student.final_norm(inj_sh))
            inj_scaled_metrics = _eval_offset_nlls(inj_s_logits, ids, B, eval_start=B)

        cos_top = float(
            F.cosine_similarity(s_top.float(), t_bnd.float(), dim=-1).mean().item()
        )
        result = {
            "run_dir": args.run_dir,
            "boundary_layer_idx": boundary_layer_idx,
            "meta_block_size": B,
            "rms_audit": {
                "teacher_embed": _rms_stats(t_emb),
                "teacher_boundary": _rms_stats(t_bnd),
                "student_chunker0": _rms_stats(c0_out),
                "student_top_enc": _rms_stats(s_top),
                "cosine_student_top_vs_teacher_boundary": cos_top,
            },
            "stock_teacher": stock_metrics,
            "student_normal": s_metrics,
            "teacher_injected_raw": inj_raw_metrics,
            "teacher_injected_scaled_to_student_rms": inj_scaled_metrics,
        }
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
