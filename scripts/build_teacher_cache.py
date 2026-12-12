#!/usr/bin/env python3
"""Build a pre-tokenized int32 memmap corpus and offline top-K + causal-boundary teacher cache."""

from __future__ import annotations

from contextlib import nullcontext
import argparse
import json
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from recgen.layers import freeze_fp8_linears
from recgen.distill import MemoryWatchdog
from recgen.teacher_cache import build_memmap_corpus, build_teacher_cache
from run_r9700_poc import acquire_r9700_lock


def main() -> None:
    parser = argparse.ArgumentParser(description="Build offline top-K + boundary teacher cache")
    parser.add_argument("--teacher-id", default="Qwen/Qwen3-1.7B")
    parser.add_argument("--corpus-dir", default="data/corpus_qwen3_512")
    parser.add_argument("--cache-dir", default="data/teacher_cache_qwen3_k64_t1_L23")
    parser.add_argument("--c4-gz", default="data/c4-train-00000.json.gz")
    parser.add_argument("--wikitext-train", default="data/wikitext-2-raw/wiki.train.raw")
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--max-tokens", type=int, default=16_384_000)
    parser.add_argument("--top-k", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--boundary-layer-idx", type=int, default=23)
    parser.add_argument("--meta-block-size", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--logit-tile-size", type=int, default=256)
    parser.add_argument("--corpus-only", action="store_true", help="CPU-only pre-tokenization (0 GPU)")
    parser.add_argument("--schema-version", type=int, choices=(2, 3), default=2)
    parser.add_argument("--fp8-teacher", action="store_true")
    parser.add_argument("--compile-teacher", action="store_true")
    parser.add_argument("--prepend-bos", action="store_true")
    parser.add_argument("--cache-all-taps", action="store_true")
    parser.add_argument("--tap-layers", default="10,21,26,33")
    parser.add_argument("--tap-jl-dim", type=int, default=512)
    parser.add_argument("--tap-jl-seed", type=int, default=42)
    parser.add_argument("--self-gen-file", type=Path,
                        help="Optional pre-tokenized teacher continuations, int32 rows matching corpus width")
    parser.add_argument("--self-gen-fraction", type=float, default=0.15)
    parser.add_argument("--self-gen-seed", type=int, default=42)
    parser.add_argument("--r9700-lock", action=argparse.BooleanOptionalAction, default=None,
                        help="Acquire local R9700 service lock (defaults to True only on ROCm/HIP hosts).")
    args = parser.parse_args()
    taps = tuple(map(int, args.tap_layers.split(","))) if args.cache_all_taps else ()
    compact = args.schema_version == 3 or args.cache_all_taps

    watchdog = MemoryWatchdog(min_start_ram_gib=8.0, min_runtime_ram_gib=4.0, min_free_vram_gib=2.0)
    watchdog.check(phase="start", device=None)

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.teacher_id, trust_remote_code=True)
    corpus_dir = Path(args.corpus_dir)
    if not (corpus_dir / "corpus_meta.json").exists():
        print(f"[corpus] Pre-tokenizing up to {args.max_tokens/1e6:.2f}M tokens into {corpus_dir}...", flush=True)
        cmeta = build_memmap_corpus(
            output_dir=corpus_dir,
            tokenizer=tokenizer,
            seq_len=args.seq_len,
            max_tokens=args.max_tokens,
            c4_gz_path=args.c4_gz if args.c4_gz and Path(args.c4_gz).exists() else None,
            wikitext_path=args.wikitext_train if args.wikitext_train and Path(args.wikitext_train).exists() else None,
            deduplicate=True,
        )
        print("[corpus]", json.dumps(cmeta, indent=2), flush=True)
    else:
        print(f"[corpus] Reusing existing memmap corpus at {corpus_dir}", flush=True)

    if args.corpus_only:
        print("[done] --corpus-only complete (0 GPU contact).", flush=True)
        return

    use_r9700_lock = (torch.version.hip is not None) if args.r9700_lock is None else bool(args.r9700_lock)
    lock_ctx = acquire_r9700_lock() if use_r9700_lock else nullcontext()
    with lock_ctx:
        from transformers import AutoModelForCausalLM

        device = torch.device("cuda:0")
        print(f"[load] Loading teacher {args.teacher_id} in BF16 on {device}...", flush=True)
        teacher = AutoModelForCausalLM.from_pretrained(
            args.teacher_id, dtype=torch.bfloat16, device_map={"": device}, trust_remote_code=True
        )
        teacher.eval().requires_grad_(False)
        if args.fp8_teacher:
            freeze_fp8_linears(teacher)
        if args.compile_teacher:
            inner = getattr(teacher, "model", teacher)
            for layer in getattr(inner, "language_model", inner).layers:
                layer.compile(dynamic=True)
        meta = build_teacher_cache(
            corpus_dir=corpus_dir,
            cache_dir=args.cache_dir,
            teacher=teacher,
            top_k=args.top_k,
            temperature=args.temperature,
            batch_size=args.batch_size,
            logit_tile_size=args.logit_tile_size,
            boundary_layer_idx=taps[-1] if taps else args.boundary_layer_idx,
            schema_version=3 if compact else 2,
            topk_logprobs_dtype="fp8_e4m3fn" if compact else "fp16",
            boundary_dtype="int8_g64" if compact else "bf16",
            prepend_bos=args.prepend_bos, bos_token_id=getattr(tokenizer, "bos_token_id", None),
            cache_all_taps=args.cache_all_taps, tap_layers=taps,
            tap_jl_dim=args.tap_jl_dim, tap_jl_seed=args.tap_jl_seed,
            self_gen_file=args.self_gen_file, self_gen_fraction=args.self_gen_fraction,
            self_gen_seed=args.self_gen_seed,
            meta_block_size=args.meta_block_size,
            device=device,
            teacher_id=args.teacher_id,
        )
        print("[cache]", json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
