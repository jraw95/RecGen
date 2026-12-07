#!/usr/bin/env python3
"""Needle-in-a-Haystack passkey retrieval evaluator comparing Stock HF vs RecGen.

Auto-restores frozen `enc_embed.weight`, `dec_embed.weight`, and `lm_head.weight` from the
Stock HF model when loading a stripped non-embed RecGen checkpoint.
Outputs a structured JSON report (`needle_report.json`) and a clean Markdown matrix
(`needle_report.md`) to `--out-dir`. Includes `--toy` mode for fast CPU unit testing.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import random
import sys
import tempfile
import time
from typing import Any

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from recgen.config import RecGenConfig
from recgen.convert import ConversionSpec, convert_from_hf_causal_lm
from recgen.layers import RMSNorm
from recgen.model import RecGenModel

# Diverse non-trivial encyclopedia-style filler paragraphs used when no external haystack file is supplied.
DEFAULT_FILLER_PARAGRAPHS: tuple[str, ...] = (
    "Modern bathymetric mapping combines multibeam sonar with satellite radar altimetry to resolve underwater "
    "seamounts, abyssal trenches, and mid-ocean ridges across the world's ocean basins. Acoustic pulses emitted "
    "from survey vessels measure travel time across hundreds of narrow angular beams, allowing hydrographers to "
    "reconstruct seafloor elevation grids with meter-scale precision along continental shelves.",
    "In temperate conifer forests, mycorrhizal fungal networks exchange dissolved phosphorus and nitrogen with "
    "host tree roots in return for photosynthesized carbohydrates. Field isotope tracing demonstrates that carbon "
    "compounds can move between neighboring saplings through shared hyphal strands, buffering shaded understory "
    "seedlings during seasonal dry spells.",
    "Early mechanical chronometers solved the problem of determining longitude at sea by maintaining a steady "
    "oscillation rate despite pitch, roll, and wide temperature swings. Bimetallic balance rims compensated for "
    "thermal expansion in the hairspring, while jeweled pivot bearings reduced friction over months-long voyages "
    "across tropical and polar waters.",
    "Stratospheric sudden warmings occur when planetary-scale Rossby waves propagate upward from the troposphere "
    "and break within the polar vortex. The resulting momentum deposition decelerates the westerly jet stream, "
    "raising polar stratospheric temperatures by more than forty degrees Celsius within a week and frequently "
    "shifting mid-latitude storm tracks southward.",
    "Gothic masonry vaults achieved tall interior spaces by channeling lateral thrust through pointed arches and "
    "ribbed groin intersections into external flying buttresses. Because the diagonal stone ribs carried primary "
    "compressive loads down to clustered piers, builders could replace thick load-bearing clerestory walls with "
    "expansive stained-glass windows.",
    "In radio interferometry, signals recorded simultaneously at widely separated antenna dishes are correlated "
    "with atomic-clock timestamps to synthesize an aperture equal to the maximum baseline distance. Careful phase "
    "calibration corrects for tropospheric water-vapor delays, enabling sub-milliarcsecond imaging of active "
    "galactic nuclei and protoplanetary dust rings.",
    "Alluvial rivers meandering across low-gradient floodplains continuously erode outer concave banks while "
    "depositing sorted sand and gravel along inner point bars. Over decades, narrow meander necks can be breached "
    "during peak spring discharge, isolating crescent-shaped oxbow lakes that gradually fill with fine silt and "
    "marsh vegetation.",
    "Acoustic concert halls balance early lateral reflections with diffuse late reverberation so listeners hear "
    "both crisp instrumental articulation and warm tonal blending. Shoebox-shaped rooms naturally supply strong "
    "side-wall reflections within fifty milliseconds of the direct sound, while overhead canopy panels aid ensemble "
    "communication among musicians onstage.",
    "High-altitude Andean agriculture historically relied on stone-faced terraces and subterranean filtration "
    "galleries to conserve scarce meltwater and moderate nighttime frost. Dark volcanic rock walls absorbed solar "
    "radiation during the day and released stored heat after sunset, extending the frost-free growing window for "
    "hundreds of locally adapted tuber varieties.",
    "Crystallographic studies of silicate minerals reveal how silicon-oxygen tetrahedra polymerize into isolated "
    "islands, single and double chains, flat sheets, or three-dimensional frameworks. This degree of linkage governs "
    "cleavage planes, hardness, and magma viscosity, explaining why basaltic flows travel rapidly while rhyolitic "
    "lavas accumulate into steep domes.",
    "Medieval portolan charts guided Mediterranean navigators using dense webs of rhumb lines radiating from "
    "compass roses drawn on calfskin vellum. Rather than projecting curved parallels and meridians, cartographers "
    "recorded magnetic bearings and coastal headland distances measured directly from pilot logbooks, yielding "
    "remarkably accurate outlines of harbors and islands.",
    "Tidal salt marshes sequester organic carbon at rates several times higher than upland forests because "
    "waterlogged, anaerobic sediments strongly inhibit microbial decomposition. Halophytic cordgrass traps "
    "suspended mineral grains during each flood tide, allowing the marsh surface to accrete vertically and keep "
    "pace with gradual sea-level rise.",
)


def parse_int_csv(raw: str) -> list[int]:
    vals = [int(x.strip()) for x in raw.split(",") if x.strip()]
    if not vals or any(v <= 0 for v in vals):
        raise ValueError(f"Expected positive comma-separated ints, got {raw!r}")
    return vals


def parse_float_csv(raw: str) -> list[float]:
    vals = [float(x.strip()) for x in raw.split(",") if x.strip()]
    if not vals or any(not (0.0 <= v <= 1.0) for v in vals):
        raise ValueError(f"Expected comma-separated depths in [0, 1], got {raw!r}")
    return vals


def load_hf_causal_lm(model_id: str, dtype: torch.dtype) -> nn.Module:
    from transformers import AutoModelForCausalLM

    kwargs: dict[str, Any] = {"attn_implementation": "sdpa"}
    try:
        return AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype, **kwargs)
    except TypeError:
        return AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype, **kwargs)


def restore_and_load_recgen(
    ckpt_path: Path,
    config_path: Path,
    stock: nn.Module,
    dtype: torch.dtype,
) -> RecGenModel:
    """Load RecGen checkpoint + config, auto-restoring frozen embeddings/head from Stock if stripped."""
    cfg = RecGenConfig.load_json(config_path)
    model = RecGenModel(cfg)

    weights = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if isinstance(weights, dict) and "model_state_dict" in weights and isinstance(weights["model_state_dict"], dict):
        weights = weights["model_state_dict"]
    elif isinstance(weights, dict) and "model" in weights and isinstance(weights["model"], dict):
        weights = weights["model"]

    emb_w = stock.model.embed_tokens.weight.detach().to(device="cpu", dtype=dtype)
    head_w = stock.lm_head.weight.detach().to(device="cpu", dtype=dtype)
    if "enc_embed.weight" not in weights:
        weights["enc_embed.weight"] = emb_w
    if "dec_embed.weight" not in weights:
        weights["dec_embed.weight"] = emb_w
    if "lm_head.weight" not in weights:
        weights["lm_head.weight"] = head_w

    if "decoders.0.norm.weight" in weights and getattr(model.decoders[0], "norm", None) is None:
        model.decoders[0].norm = RMSNorm(cfg.decoder_embed_dim, eps=cfg.rms_norm_eps)

    if any(".lora_a" in name for name in weights) and not any(
        name.endswith(".lora_a") for name, _ in model.named_parameters()
    ):
        model.encoders[-1].inject_lora(cfg.lora, freeze_base=True)

    model.load_state_dict(weights, strict=True)
    model.merge_lora()
    return model.to(dtype=dtype).eval()


def load_filler_tokens(tok: Any, haystack_file: Path | None) -> list[int]:
    if haystack_file is not None and haystack_file.exists():
        text = haystack_file.read_text(encoding="utf-8")
        # Normalize excessive blank lines while preserving realistic prose structure
        paragraphs = [p.strip() for p in text.splitlines() if len(p.strip()) > 40]
        joined = "\n\n".join(paragraphs) if paragraphs else text
    else:
        joined = "\n\n".join(DEFAULT_FILLER_PARAGRAPHS)
    ids = list(tok.encode(joined, add_special_tokens=False))
    if len(ids) < 64:
        ids = (ids or [32, 65, 66, 67]) * 64
    return ids


def build_needle_prompt_ids(
    tok: Any,
    filler_tokens: list[int],
    context_len: int,
    depth: float,
    passkey: str,
    prompt_format: str = "chatml",
    filler_offset: int = 0,
) -> tuple[list[int], int]:
    """Assemble an exact-length token prompt with the 6-digit passkey inserted at `depth`."""
    needle_text = (
        f"\n\nThe secret passkey for this document is {passkey}. "
        f"Remember that the passkey is {passkey}.\n\n"
    )
    if prompt_format == "chatml":
        prefix_text = (
            "<|im_start|>user\n"
            "Read the following text carefully and find the secret 6-digit passkey hidden inside it.\n\n"
        )
        suffix_text = (
            "\n\nQuestion: What is the secret 6-digit passkey mentioned in the text above? "
            "Reply with only the 6-digit passkey.<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n"
            "The secret 6-digit passkey is "
        )
    else:
        prefix_text = "Read the following document carefully and find the secret 6-digit passkey.\n\n"
        suffix_text = (
            "\n\nWhat is the secret 6-digit passkey mentioned in the document? "
            "The secret 6-digit passkey is "
        )

    prefix_ids = list(tok.encode(prefix_text, add_special_tokens=False))
    needle_ids = list(tok.encode(needle_text, add_special_tokens=False))
    suffix_ids = list(tok.encode(suffix_text, add_special_tokens=False))

    overhead = len(prefix_ids) + len(needle_ids) + len(suffix_ids)
    avail_filler = max(0, context_len - overhead)
    before_len = int(round(avail_filler * depth))
    after_len = avail_filler - before_len

    n_pool = len(filler_tokens)

    def take_filler(start_idx: int, count: int) -> list[int]:
        if count <= 0:
            return []
        out: list[int] = []
        pos = start_idx % n_pool
        rem = count
        while rem > 0:
            chunk = min(rem, n_pool - pos)
            out.extend(filler_tokens[pos : pos + chunk])
            pos = (pos + chunk) % n_pool
            rem -= chunk
        return out

    filler_before = take_filler(filler_offset, before_len)
    filler_after = take_filler(filler_offset + before_len, after_len)
    prompt_ids = prefix_ids + filler_before + needle_ids + filler_after + suffix_ids
    actual_needle_pos = len(prefix_ids) + len(filler_before)
    return prompt_ids, actual_needle_pos


@torch.inference_mode()
def generate_stock_greedy(
    stock: nn.Module,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    eos_id: int | None,
) -> tuple[list[int], float, bool]:
    t0 = time.perf_counter()
    try:
        from transformers import GenerationConfig

        gen_cfg = GenerationConfig(
            do_sample=False,
            max_new_tokens=max_new_tokens,
            use_cache=True,
            pad_token_id=eos_id,
            eos_token_id=eos_id,
        )
        out = stock.generate(input_ids=input_ids, generation_config=gen_cfg)
    except torch.OutOfMemoryError:
        return [], time.perf_counter() - t0, True
    except Exception:
        try:
            out = stock.generate(
                input_ids=input_ids,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=True,
                pad_token_id=eos_id,
                eos_token_id=eos_id,
            )
        except torch.OutOfMemoryError:
            return [], time.perf_counter() - t0, True

    if input_ids.is_cuda:
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    gen_ids = out[0, input_ids.shape[1] :].tolist()
    return gen_ids, elapsed, False


@torch.inference_mode()
def generate_recgen_greedy(
    recgen: RecGenModel,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    eos_id: int | None,
) -> tuple[list[int], float, int, bool]:
    t0 = time.perf_counter()
    try:
        out, state = recgen.generate(
            input_ids,
            max_new_tokens=max_new_tokens,
            mode="recgen",
            temperature=0.0,
            eos_token_id=eos_id,
        )
    except torch.OutOfMemoryError:
        return [], time.perf_counter() - t0, 0, True

    if input_ids.is_cuda:
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    gen_ids = out[0, input_ids.shape[1] :].tolist()
    kv_bytes = int(getattr(state.kv_cache, "peak_global_bytes", 0))
    return gen_ids, elapsed, kv_bytes, False


def render_markdown_report(report: dict[str, Any]) -> str:
    ctx_lens: list[int] = report["context_lens"]
    depths: list[float] = report["depths"]
    cells: list[dict[str, Any]] = report["cells"]
    summary: dict[str, Any] = report["summary"]

    lines: list[str] = [
        "# Needle-in-a-Haystack Passkey Retrieval Report",
        "",
        f"- **Model:** `{report['model_id']}`",
        f"- **RecGen Checkpoint:** `{report['checkpoint']}`",
        f"- **Device:** `{report['device']}`",
        f"- **Prompt Format:** `{report['prompt_format']}` | **Max New Tokens:** `{report['max_new_tokens']}`",
        "",
        "## Summary Accuracy",
        "",
        "| Model | Overall Recall | " + " | ".join(f"{L}" for L in ctx_lens) + " | Mean Latency (s) |",
        "|---|---:|" + "|".join("---:" for _ in ctx_lens) + "|---:|",
    ]

    for key, label in (("stock", "Stock HF"), ("recgen", "RecGen")):
        s = summary[key]
        overall = f"{100.0 * s['recall']:.1f}% ({s['hits']}/{s['total']})"
        per_len = [
            f"{100.0 * s['by_context_len'][str(L)]['recall']:.0f}%"
            for L in ctx_lens
        ]
        lat = f"{s['mean_elapsed_s']:.3f}"
        lines.append(f"| {label} | {overall} | " + " | ".join(per_len) + f" | {lat} |")

    for key, title in (("stock", "Stock HF Matrix"), ("recgen", "RecGen Matrix")):
        lines.extend(["", f"## {title}", ""])
        lines.append("| Depth \\ Context | " + " | ".join(f"{L}" for L in ctx_lens) + " |")
        lines.append("|---:|" + "|".join(":---:" for _ in ctx_lens) + "|")
        for d in depths:
            row_cells = []
            for L in ctx_lens:
                matching = [c[key] for c in cells if c["context_len"] == L and abs(c["depth"] - d) < 1e-9]
                if not matching:
                    row_cells.append("-")
                elif all(m["oom"] for m in matching):
                    row_cells.append("OOM")
                elif len(matching) == 1:
                    row_cells.append("PASS" if matching[0]["matched"] else "FAIL")
                else:
                    rate = sum(1 for m in matching if m["matched"]) / float(len(matching))
                    row_cells.append(f"{100.0 * rate:.0f}%")
            lines.append(f"| {d:.2f} | " + " | ".join(row_cells) + " |")

    lines.append("")
    return "\n".join(lines)


def run_needle_eval(
    stock: nn.Module,
    recgen: RecGenModel,
    tok: Any,
    context_lens: list[int],
    depths: list[float],
    max_new_tokens: int,
    prompt_format: str,
    haystack_file: Path | None,
    seed: int,
    device: torch.device,
    model_id: str,
    ckpt_label: str,
    out_dir: Path,
) -> dict[str, Any]:
    filler_tokens = load_filler_tokens(tok, haystack_file)
    eos_id = getattr(tok, "eos_token_id", None)
    rng = random.Random(seed)

    cells: list[dict[str, Any]] = []
    cell_idx = 0

    for ctx_len in context_lens:
        for depth in depths:
            passkey = f"{rng.randint(100000, 999999)}"
            prompt_ids, needle_pos = build_needle_prompt_ids(
                tok=tok,
                filler_tokens=filler_tokens,
                context_len=ctx_len,
                depth=depth,
                passkey=passkey,
                prompt_format=prompt_format,
                filler_offset=cell_idx * 173,
            )
            cell_idx += 1
            x = torch.tensor([prompt_ids], dtype=torch.long, device=device)

            s_ids, s_time, s_oom = generate_stock_greedy(stock, x, max_new_tokens=max_new_tokens, eos_id=eos_id)
            s_text = tok.decode(s_ids, skip_special_tokens=True) if not s_oom else ""
            s_hit = (not s_oom) and (passkey in s_text)

            p_ids, p_time, p_kv, p_oom = generate_recgen_greedy(recgen, x, max_new_tokens=max_new_tokens, eos_id=eos_id)
            p_text = tok.decode(p_ids, skip_special_tokens=True) if not p_oom else ""
            p_hit = (not p_oom) and (passkey in p_text)

            del x
            if device.type == "cuda":
                gc.collect()
                torch.cuda.empty_cache()

            cell = {
                "context_len": ctx_len,
                "actual_prompt_len": len(prompt_ids),
                "depth": depth,
                "needle_token_pos": needle_pos,
                "passkey": passkey,
                "stock": {
                    "matched": s_hit,
                    "oom": s_oom,
                    "elapsed_s": round(s_time, 4),
                    "output": s_text[:120],
                },
                "recgen": {
                    "matched": p_hit,
                    "oom": p_oom,
                    "elapsed_s": round(p_time, 4),
                    "peak_global_kv_bytes": p_kv,
                    "output": p_text[:120],
                },
            }
            cells.append(cell)
            print(
                f"[needle] L={ctx_len:5d} depth={depth:.2f} key={passkey} | "
                f"stock={'PASS' if s_hit else ('OOM' if s_oom else 'FAIL')} ({s_time:.2f}s) | "
                f"recgen={'PASS' if p_hit else ('OOM' if p_oom else 'FAIL')} ({p_time:.2f}s, kv={p_kv}B)",
                flush=True,
            )

    def summarize(model_key: str) -> dict[str, Any]:
        total = len(cells)
        hits = sum(1 for c in cells if c[model_key]["matched"])
        ooms = sum(1 for c in cells if c[model_key]["oom"])
        mean_t = sum(c[model_key]["elapsed_s"] for c in cells) / float(max(1, total))
        by_len: dict[str, Any] = {}
        for L in context_lens:
            sub = [c[model_key] for c in cells if c["context_len"] == L]
            by_len[str(L)] = {
                "hits": sum(1 for m in sub if m["matched"]),
                "total": len(sub),
                "recall": sum(1 for m in sub if m["matched"]) / float(max(1, len(sub))),
            }
        by_depth: dict[str, Any] = {}
        for d in depths:
            sub = [c[model_key] for c in cells if abs(c["depth"] - d) < 1e-9]
            by_depth[f"{d:.2f}"] = {
                "hits": sum(1 for m in sub if m["matched"]),
                "total": len(sub),
                "recall": sum(1 for m in sub if m["matched"]) / float(max(1, len(sub))),
            }
        return {
            "hits": hits,
            "total": total,
            "ooms": ooms,
            "recall": hits / float(max(1, total)),
            "mean_elapsed_s": round(mean_t, 4),
            "by_context_len": by_len,
            "by_depth": by_depth,
        }

    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    report = {
        "model_id": model_id,
        "checkpoint": ckpt_label,
        "device": f"{device} ({gpu_name})",
        "prompt_format": prompt_format,
        "max_new_tokens": max_new_tokens,
        "context_lens": context_lens,
        "depths": depths,
        "summary": {
            "stock": summarize("stock"),
            "recgen": summarize("recgen"),
        },
        "cells": cells,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "needle_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md = render_markdown_report(report)
    (out_dir / "needle_report.md").write_text(md, encoding="utf-8")
    print(f"[needle] saved reports to {out_dir}", flush=True)
    return report


# ---------------------------------------------------------------------------
# Fast CPU Toy Mode (`--toy`)
# ---------------------------------------------------------------------------


class _ByteToyTokenizer:
    """Lossless byte-level tokenizer (vocab=256, eos=0) for zero-download CPU unit tests."""

    def __init__(self) -> None:
        self.vocab_size = 256
        self.eos_token_id = 0

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [b if b != 0 else 32 for b in text.encode("utf-8")]

    def decode(self, ids: Any, skip_special_tokens: bool = True) -> str:
        arr = [int(i) for i in (ids.tolist() if hasattr(ids, "tolist") else ids)]
        if skip_special_tokens:
            arr = [b for b in arr if 1 <= b < 256]
        return bytes(arr).decode("utf-8", errors="ignore")


def run_toy_eval(args: argparse.Namespace) -> dict[str, Any]:
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.set_num_threads(min(2, os.cpu_count() or 1))
    torch.manual_seed(args.seed)
    device = torch.device("cpu")
    tok = _ByteToyTokenizer()

    stock = Qwen3ForCausalLM(
        Qwen3Config(
            vocab_size=256,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            max_position_embeddings=2048,
            tie_word_embeddings=True,
        )
    ).eval()

    with tempfile.TemporaryDirectory(prefix="recgen_needle_toy_") as tmpdir:
        tmp = Path(tmpdir)
        if args.ckpt is not None and args.config is not None:
            ckpt_path = args.ckpt
            cfg_path = args.config
        else:
            # Convert toy model, strip frozen embeddings/lm_head, and reload via restore_and_load_recgen
            spec = ConversionSpec(
                chunk_sizes=(4,),
                converter_prefix_lengths=(2,),
                encoder_layers=(2,),
                decoder_layers=(2,),
                grounded_l1_recgen=True,
                recursive_loss_weight=0.0,
                freeze_coarse_backbone=False,
            )
            converted, _ = convert_from_hf_causal_lm(stock, spec)
            cfg_path = tmp / "recgen_config.json"
            ckpt_path = tmp / "stripped_nonembed_bf16.pt"
            converted.config.save_json(cfg_path)
            stripped = {
                k: v.detach().to(device="cpu", dtype=torch.bfloat16)
                for k, v in converted.state_dict().items()
                if k not in {"enc_embed.weight", "dec_embed.weight", "lm_head.weight"}
            }
            torch.save(stripped, ckpt_path)

        recgen = restore_and_load_recgen(ckpt_path, cfg_path, stock, dtype=torch.float32).to(device)
        ctx_lens = parse_int_csv(args.context_lens) if args.context_lens_explicit else [512, 768]
        depths = parse_float_csv(args.depths) if args.depths_explicit else [0.2, 0.8]
        max_new = args.max_new_tokens if args.max_new_explicit else 12

        return run_needle_eval(
            stock=stock,
            recgen=recgen,
            tok=tok,
            context_lens=ctx_lens,
            depths=depths,
            max_new_tokens=max_new,
            prompt_format=args.prompt_format,
            haystack_file=args.haystack_file,
            seed=args.seed,
            device=device,
            model_id="toy-qwen3",
            ckpt_label=str(ckpt_path),
            out_dir=args.out_dir,
        )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-id", type=str, default="Qwen/Qwen3-0.6B")
    p.add_argument("--ckpt", type=Path, default=None, help="RecGen checkpoint (.pt, stripped or full).")
    p.add_argument("--config", type=Path, default=None, help="Path to recgen_config.json.")
    p.add_argument("--out-dir", type=Path, default=ROOT / "runs/needle_eval")
    p.add_argument("--context-lens", type=str, default=None,
                   help="Comma-separated context lengths (default: 2048,4096,8192,16384,32768).")
    p.add_argument("--depths", type=str, default=None,
                   help="Comma-separated insertion depths in [0,1] (default: 0.1,0.3,0.5,0.7,0.9).")
    p.add_argument("--max-new-tokens", type=int, default=None, help="Greedy generation length (default: 32).")
    p.add_argument("--prompt-format", choices=["chatml", "plain"], default="chatml")
    p.add_argument("--haystack-file", type=Path, default=None,
                   help="Optional prose filler file (e.g. wiki.test.raw); falls back to built-in paragraphs.")
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--toy", action="store_true", help="Run fast CPU unit test with tiny random Qwen3 model.")

    args = p.parse_args(argv)
    args.context_lens_explicit = args.context_lens is not None
    args.depths_explicit = args.depths is not None
    args.max_new_explicit = args.max_new_tokens is not None
    if args.context_lens is None:
        args.context_lens = "2048,4096,8192,16384,32768"
    if args.depths is None:
        args.depths = "0.1,0.3,0.5,0.7,0.9"
    if args.max_new_tokens is None:
        args.max_new_tokens = 32

    if not args.toy and (args.ckpt is None or args.config is None):
        p.error("--ckpt and --config are required unless --toy is set")
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.toy:
        run_toy_eval(args)
        return

    from transformers import AutoTokenizer

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    print(f"[needle] loading {args.model_id} + {args.ckpt} on {device} ({dtype})...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model_id)
    stock = load_hf_causal_lm(args.model_id, dtype=dtype).to(device).eval()
    recgen = restore_and_load_recgen(args.ckpt, args.config, stock, dtype=dtype).to(device)

    run_needle_eval(
        stock=stock,
        recgen=recgen,
        tok=tok,
        context_lens=parse_int_csv(args.context_lens),
        depths=parse_float_csv(args.depths),
        max_new_tokens=args.max_new_tokens,
        prompt_format=args.prompt_format,
        haystack_file=args.haystack_file,
        seed=args.seed,
        device=device,
        model_id=args.model_id,
        ckpt_label=str(args.ckpt),
        out_dir=args.out_dir,
    )


if __name__ == "__main__":
    main()
