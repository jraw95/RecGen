#!/usr/bin/env python3
"""Finalize, merge LoRA, export BF16 weights, evaluate paired HierGen+Racgen PPL, and benchmark a saved checkpoint."""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from racgen.bench import (
    BenchRow,
    analytical_kv_scaling_table,
    benchmark_racgen,
    format_markdown_table,
)
from racgen.config import RacgenConfig, TransformerBlockConfig
from racgen.convert import inspect_hf_model
from racgen.distill import MemoryWatchdog
from racgen.eval_harness import evaluate_paired_perplexity, racgen_fork_test
from racgen.model import RacgenModel
from run_r9700_poc import acquire_r9700_lock


def _load_stock_cfg_from_teacher(teacher_id: str) -> TransformerBlockConfig | None:
    p = Path(teacher_id)
    if not p.exists():
        return None
    info = inspect_hf_model(p)
    return TransformerBlockConfig(
        hidden_size=info["hidden_size"],
        intermediate_size=info["hidden_size"] * 3,
        num_layers=info["num_hidden_layers"],
        num_attention_heads=info["num_attention_heads"],
        num_key_value_heads=info["num_key_value_heads"],
        head_dim=info["head_dim"],
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--teacher-id", default=None)
    parser.add_argument("--reuse-stock-summary", default=None)
    parser.add_argument("--wikitext-dir", default="data/wikitext-2-raw")
    parser.add_argument("--window-size", type=int, default=512)
    parser.add_argument("--eval-prefix-tokens", type=int, default=32)
    parser.add_argument("--bench-contexts", type=int, nargs="+", default=[2048, 8192, 16384, 32768, 65536])
    parser.add_argument("--bench-decode-len", type=int, default=64)
    parser.add_argument("--skip-bench", action="store_true")
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    watchdog = MemoryWatchdog(min_start_ram_gib=8.0, min_runtime_ram_gib=4.0, min_free_vram_gib=2.0)
    watchdog.check(phase="start", device=None)

    with acquire_r9700_lock():
        from transformers import AutoTokenizer

        device = torch.device("cuda:0")
        t0 = time.perf_counter()

        ckpt_path = run_dir / "checkpoints" / "latest.pt"
        try:
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False, mmap=True)
        except TypeError:
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)

        # Immediately drop optimizer states to minimize host RAM before instantiating the model.
        ckpt.pop("optimizer_state_dict", None)
        global_step = int(ckpt["global_step"])
        ckpt_history = list(ckpt.get("history", []))
        if "racgen_config" in ckpt:
            cfg = RacgenConfig.from_dict(ckpt["racgen_config"])
        else:
            cfg = RacgenConfig.load_json(run_dir / "racgen_config.json")

        if cfg.backbone_mode != "native":
            raise NotImplementedError(
                f"eval_and_export_ckpt.py only supports native backbone_mode right now (got {cfg.backbone_mode!r})."
            )

        teacher_id = args.teacher_id or cfg.source_model_name
        if not teacher_id:
            raise ValueError("Unable to determine --teacher-id from CLI or checkpoint config.")

        state_dict = ckpt.pop("model_state_dict")
        del ckpt
        gc.collect()

        model = RacgenModel(cfg)
        if "decoders.0.norm.weight" in state_dict:
            from racgen.layers import RMSNorm
            model.decoders[0].norm = RMSNorm(cfg.decoder_embed_dim, eps=cfg.rms_norm_eps)
        if cfg.lora.enabled:
            model.encoders[-1].inject_lora(cfg.lora, freeze_base=True)  # type: ignore[union-attr]
        model.load_state_dict(state_dict, strict=True)
        del state_dict
        gc.collect()

        merged = model.merge_lora()
        watchdog.check(phase="step", device=device)
        model.to(device=device, dtype=torch.bfloat16)
        model.eval()
        print(f"[load] Loaded step {global_step} from {run_dir}, merged {merged} LoRA adapters.", flush=True)

        # Export merged BF16 weights for serving & speed tests.
        bf16_path = run_dir / "racgen_bf16.pt"
        torch.save(model.state_dict(), bf16_path)

        # Reconcile metrics.jsonl safely through global_step (tolerating torn last records).
        mpath = run_dir / "metrics.jsonl"
        history: list[dict] = []
        if mpath.exists():
            for line in mpath.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    break
                if int(rec.get("step", 0)) <= global_step:
                    history.append(rec)
        if not history:
            history = ckpt_history
        (run_dir / "distill_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

        tokenizer = AutoTokenizer.from_pretrained(teacher_id)
        test_path = Path(args.wikitext_dir) / "wiki.test.raw"
        test_ids = torch.tensor(
            tokenizer.encode(test_path.read_text(encoding="utf-8")[:60_000], add_special_tokens=False),
            dtype=torch.long,
            device=device,
        )

        hier_full = evaluate_paired_perplexity(
            model, test_ids, mode="hiergen", window_size=args.window_size, prefix_tokens=1
        )
        hier_paired = evaluate_paired_perplexity(
            model, test_ids, mode="hiergen", window_size=args.window_size, prefix_tokens=args.eval_prefix_tokens
        )
        racgen_paired = evaluate_paired_perplexity(
            model, test_ids, mode="racgen", window_size=args.window_size, prefix_tokens=args.eval_prefix_tokens
        )
        B = model.meta_block_size
        fork_res = racgen_fork_test(
            model,
            prompt_ids=test_ids[: B * 4].unsqueeze(0),
            block_a=test_ids[B * 4 : B * 5].unsqueeze(0),
            block_b=test_ids[B * 8 : B * 9].unsqueeze(0),
        )
        print(
            f"[eval] WikiText-2 PPL: HierGen(full)={hier_full['ppl']:.3f} | "
            f"HierGen(paired)={hier_paired['ppl']:.3f} | Racgen(paired)={racgen_paired['ppl']:.3f} | "
            f"ForkTest={fork_res['passed']}",
            flush=True,
        )

        sample_prompts = [
            "The history of modern computing began in the twentieth century when",
            "Explain why local inference speed tests should report prompt prefill throughput, decode throughput, and time to first token.",
        ]
        sample_lines = []
        for sp in sample_prompts:
            pids = tokenizer.encode(sp, return_tensors="pt").to(device)
            gen_ids, _ = model.generate(pids, max_new_tokens=96, mode="racgen", temperature=0.0)
            sample_lines.append(
                f"=== PROMPT ===\n{sp}\n=== Racgen recursive generation ===\n{tokenizer.decode(gen_ids[0], skip_special_tokens=True)}\n"
            )
        (run_dir / "samples.txt").write_text("\n".join(sample_lines), encoding="utf-8")

        # Preserve provenance from existing run summary; never fabricate fake baseline numbers.
        existing_summary: dict = {}
        summary_path = run_dir / "summary.json"
        if summary_path.exists():
            existing_summary = json.loads(summary_path.read_text(encoding="utf-8"))

        bench_rows: list[BenchRow] = []
        stock_ppl = existing_summary.get("stock_wikitext2_ppl")
        if args.reuse_stock_summary and Path(args.reuse_stock_summary).exists():
            prev = json.loads(Path(args.reuse_stock_summary).read_text(encoding="utf-8"))
            if prev.get("teacher_id") == teacher_id:
                stock_ppl = prev.get("stock_wikitext2_ppl", stock_ppl)
                for r in prev.get("bench_rows", []):
                    if r.get("mode") == "stock_hf":
                        bench_rows.append(BenchRow(**r))

        if not args.skip_bench:
            _ = benchmark_racgen(model, torch.randint(0, cfg.vocab_size, (1, 128), device=device), 16, mode="racgen")
            chunk_tag = "x".join(str(c) for c in cfg.chunk_sizes)
            model_tag = Path(teacher_id).name
            for ctx in args.bench_contexts:
                prompt = torch.randint(0, cfg.vocab_size, (1, ctx), device=device)
                for mode in ("hiergen", "racgen"):
                    try:
                        row = benchmark_racgen(
                            model, prompt, args.bench_decode_len, mode=mode, name=f"RACGEN-{chunk_tag}-{model_tag}"
                        )
                        bench_rows.append(row)
                        print(
                            f"[bench][{mode:7s}] ctx={ctx:6d} | TTFT={row.ttft_ms:8.1f} ms | "
                            f"decode={row.decode_tok_per_s:6.1f} tok/s | KV={row.peak_kv_mib:8.2f} MiB | "
                            f"TPM={row.tpm_tok_s_per_gib:8.1f}",
                            flush=True,
                        )
                    except torch.cuda.OutOfMemoryError:
                        print(f"[bench][{mode:7s}] ctx={ctx:6d} | OOM on R9700!", flush=True)
                    finally:
                        torch.cuda.empty_cache()

        stock_cfg = _load_stock_cfg_from_teacher(teacher_id)
        summary = {
            **existing_summary,
            "teacher_id": teacher_id,
            "chunk_sizes": list(cfg.chunk_sizes),
            "max_steps": global_step,
            "stock_wikitext2_ppl": stock_ppl,
            "racgen_pre_distill_ppl": existing_summary.get("racgen_pre_distill_ppl"),
            "racgen_post_distill_ppl": hier_full["ppl"],
            "racgen_post_racgen_ppl": racgen_paired["ppl"],
            "paired_eval": {
                "window_size": args.window_size,
                "prefix_tokens": args.eval_prefix_tokens,
                "token_count": hier_paired["token_count"],
                "corpus_sha256": hier_paired["corpus_sha256"],
                "hiergen_ppl": hier_paired["ppl"],
                "racgen_ppl": racgen_paired["ppl"],
            },
            "racgen_fork_test": fork_res,
            "finalize_wall_seconds": time.perf_counter() - t0,
            "bench_rows": [asdict(r) for r in bench_rows],
            "analytical_kv_scaling": (
                analytical_kv_scaling_table(stock_cfg, cfg) if stock_cfg is not None else []
            ),
        }
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        if bench_rows:
            md = format_markdown_table(bench_rows)
            (run_dir / "benchmark.md").write_text(md + "\n", encoding="utf-8")
            print(md, flush=True)


if __name__ == "__main__":
    main()
