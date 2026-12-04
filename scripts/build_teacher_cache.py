#!/usr/bin/env python3
"""Build a pre-tokenized int32 memmap corpus and offline top-K + causal-boundary teacher cache."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from photon.distill import MemoryWatchdog
from photon.teacher_cache import build_memmap_corpus, build_teacher_cache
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
    args = parser.parse_args()

    watchdog = MemoryWatchdog(min_start_ram_gib=8.0, min_runtime_ram_gib=4.0, min_free_vram_gib=2.0)
    watchdog.check(phase="start", device=None)

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.teacher_id)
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

    with acquire_r9700_lock():
        from transformers import AutoModelForCausalLM

        device = torch.device("cuda:0")
        print(f"[load] Loading teacher {args.teacher_id} in BF16 on {device}...", flush=True)
        teacher = AutoModelForCausalLM.from_pretrained(
            args.teacher_id, dtype=torch.bfloat16, device_map={"": device}
        )
        teacher.eval()
        meta = build_teacher_cache(
            corpus_dir=corpus_dir,
            cache_dir=args.cache_dir,
            teacher=teacher,
            top_k=args.top_k,
            temperature=args.temperature,
            batch_size=args.batch_size,
            logit_tile_size=args.logit_tile_size,
            boundary_layer_idx=args.boundary_layer_idx,
            meta_block_size=args.meta_block_size,
            device=device,
            teacher_id=args.teacher_id,
        )
        print("[cache]", json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
