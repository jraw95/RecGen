#!/usr/bin/env python3
"""R9700 RecGen PoC runner: HF Transformer -> RecGen conversion, distillation, paired eval & benchmark.

SAFETY:
  - Acquires exclusive non-blocking flock on `/tmp/r9700-gpu-serial.lock` FIRST.
  - Verifies `qwen4-35b.service` is strictly inactive/failed while holding the lock.
  - Verifies BOTH ROCm (`torch.cuda.mem_get_info`) AND Linux DRM sysfs VRAM have <= 1.0 GiB used
    (catches Vulkan VRAM allocations) and host RAM available >= 8.0 GiB.
  - Enforces runtime `MemoryWatchdog` (abort below 4.0 GiB host RAM or 2.0 GiB free VRAM).
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import gzip
import json
import math
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Iterator

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from recgen.bench import (
    BenchRow,
    analytical_kv_scaling_table,
    benchmark_recgen,
    evaluate_perplexity,
    format_markdown_table,
)
from recgen.cache import _unique_tensors_nbytes
from recgen.config import LoRAConfig, TransformerBlockConfig
from recgen.convert import ConversionSpec, convert_from_hf_causal_lm, inspect_hf_model
from recgen.distill import (
    DistillConfig,
    MemoryWatchdog,
    RecGenDistillationTrainer,
    read_drm_discrete_vram_gib,
)
from recgen.eval_harness import bootstrap_paired_excess_nll, evaluate_paired_perplexity, recgen_fork_test
from recgen.teacher_cache import CachedTeacherBatchIterator


GPU_LOCK_PATH = Path("/tmp/r9700-gpu-serial.lock")


@contextlib.contextmanager
def acquire_r9700_lock() -> Iterator[None]:
    """Acquire exclusive flock FIRST, then verify qwen4-35b is inactive and R9700 VRAM is idle."""
    fh = GPU_LOCK_PATH.open("a+")
    try:
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Another process holds {GPU_LOCK_PATH}. Aborting.") from exc

        svc = subprocess.run(
            ["systemctl", "--user", "is-active", "qwen4-35b.service"],
            capture_output=True,
            text=True,
            check=False,
        )
        svc_state = svc.stdout.strip()
        if svc_state not in ("inactive", "failed", "unknown"):
            raise RuntimeError(
                f"qwen4-35b.service is currently {svc_state!r} (rc={svc.returncode}). "
                "Stop it explicitly with user approval before running GPU jobs on the R9700."
            )

        if not torch.cuda.is_available():
            raise RuntimeError("ROCm/CUDA GPU not visible in this environment.")
        free_b, total_b = torch.cuda.mem_get_info(0)
        if total_b <= 0 or free_b < 0 or free_b > total_b:
            raise RuntimeError(f"Invalid ROCm VRAM telemetry: free={free_b}, total={total_b}")
        rocm_used_gib = (total_b - free_b) / (1024.0**3)
        drm = read_drm_discrete_vram_gib()
        drm_used_gib = drm["drm_used_vram_gib"] if drm is not None else 0.0
        used_gib = max(rocm_used_gib, drm_used_gib)
        if used_gib > 1.0:
            raise RuntimeError(
                f"R9700 currently has {used_gib:.2f} GiB VRAM allocated "
                f"(ROCm={rocm_used_gib:.2f} GiB, DRM={drm_used_gib:.2f} GiB > 1.0 GiB threshold). Aborting."
            )
        yield
    finally:
        fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        fh.close()


def build_token_batches_from_wikitext(
    text_path: Path,
    tokenizer,
    seq_len: int,
    batch_size: int,
):
    raw = text_path.read_text(encoding="utf-8")
    ids = tokenizer.encode(raw, add_special_tokens=False)
    del raw
    tensor = torch.tensor(ids, dtype=torch.long)
    del ids
    n_seqs = len(tensor) // seq_len
    if n_seqs < batch_size:
        raise ValueError(f"Corpus {text_path} too short for batch_size={batch_size}, seq_len={seq_len}")
    idx = 0
    while True:
        batch = []
        for _ in range(batch_size):
            start = (idx % n_seqs) * seq_len
            batch.append(tensor[start : start + seq_len])
            idx += 1
        yield torch.stack(batch, dim=0)


def build_token_batches_from_c4_gz(
    gz_path: Path,
    tokenizer,
    seq_len: int,
    batch_size: int,
):
    """Stream diverse English text from a C4 .json.gz shard packed with EOS separators."""
    if tokenizer.eos_token_id is None:
        raise ValueError("Tokenizer must define eos_token_id for C4 EOS packing.")
    eos_id = int(tokenizer.eos_token_id)
    buf: list[int] = []
    need = seq_len * batch_size
    while True:
        accepted_tokens = 0
        with gzip.open(gz_path, "rt", encoding="utf-8") as fh:
            for line in fh:
                try:
                    text = json.loads(line).get("text", "")
                except json.JSONDecodeError:
                    continue
                if len(text) < 200:
                    continue
                toks = tokenizer.encode(text, add_special_tokens=False)
                if not toks:
                    continue
                accepted_tokens += len(toks)
                buf.extend(toks)
                buf.append(eos_id)
                while len(buf) >= need:
                    chunk = buf[:need]
                    del buf[:need]
                    yield torch.tensor(chunk, dtype=torch.long).view(batch_size, seq_len)
        if accepted_tokens == 0:
            raise ValueError(f"C4 shard {gz_path} yielded zero valid tokens across a full pass.")


@torch.no_grad()
def evaluate_hf_perplexity(
    hf_model,
    token_ids: torch.Tensor,
    window_size: int = 512,
    prefix_tokens: int = 1,
) -> float:
    res = evaluate_paired_perplexity(
        hf_model, token_ids, mode="stock_hf", window_size=window_size, prefix_tokens=prefix_tokens
    )
    return float(res["ppl"])


@torch.no_grad()
def evaluate_recgen_recursive_perplexity(
    student,
    token_ids: torch.Tensor,
    window_size: int = 512,
    prefix_blocks: int = 2,
) -> float:
    """Measure true RecGen perplexity using autoregressive recursive top-level updates."""
    prefix_tokens = int(prefix_blocks) * student.meta_block_size
    res = evaluate_paired_perplexity(
        student, token_ids, mode="recgen", window_size=window_size, prefix_tokens=prefix_tokens
    )
    return float(res["ppl"])


def _hf_kv_cache_nbytes(past_key_values) -> int:
    return _unique_tensors_nbytes(past_key_values)


@torch.no_grad()
def benchmark_hf_stock(
    hf_model,
    prompt_ids: torch.Tensor,
    decode_len: int,
    name: str = "Stock-HF",
) -> BenchRow:
    device = prompt_ids.device
    bsz, prompt_len = prompt_ids.shape
    hf_model.eval()

    torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    try:
        out = hf_model(input_ids=prompt_ids, use_cache=True, logits_to_keep=1)
    except TypeError:
        out = hf_model(input_ids=prompt_ids, use_cache=True)
    torch.cuda.synchronize(device)
    ttft_s = time.perf_counter() - t0

    past = out.past_key_values
    logits = out.logits[:, -1, :].clone()
    del out

    torch.cuda.synchronize(device)
    t1 = time.perf_counter()
    for _ in range(decode_len):
        next_tok = logits.argmax(dim=-1, keepdim=True)
        step = hf_model(input_ids=next_tok, past_key_values=past, use_cache=True)
        past = step.past_key_values
        logits = step.logits[:, -1, :]
        del step
    torch.cuda.synchronize(device)
    decode_s = max(time.perf_counter() - t1, 1e-9)

    peak_bytes = _hf_kv_cache_nbytes(past)
    total_tokens = prompt_len + decode_len
    decode_tps = (bsz * decode_len) / decode_s
    peak_gib = max(peak_bytes / (1024.0**3), 1e-12)

    del past, logits
    torch.cuda.empty_cache()

    return BenchRow(
        model_name=name,
        mode="stock_hf",
        prompt_len=prompt_len,
        decode_len=decode_len,
        ttft_ms=ttft_s * 1000.0,
        decode_ms=decode_s * 1000.0,
        decode_tok_per_s=decode_tps,
        peak_kv_bytes=peak_bytes,
        peak_kv_mib=peak_bytes / (1024.0**2),
        kv_bytes_per_token=peak_bytes / float(bsz * total_tokens),
        tpm_tok_s_per_gib=decode_tps / peak_gib,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="R9700 RecGen PoC Conversion & Distillation")
    parser.add_argument("--teacher-id", default="Qwen/Qwen3-1.7B")
    parser.add_argument("--chunk-sizes", type=int, nargs="+", default=[4])
    parser.add_argument("--lora-rank", type=int, default=32)
    parser.add_argument(
        "--lora-targets",
        nargs="+",
        default=["q_proj", "k_proj", "v_proj", "o_proj"],
        help="Target linear modules for coarse LoRA",
    )
    parser.add_argument("--max-steps", type=int, default=1200)
    parser.add_argument("--stage1-fraction", type=float, default=0.15)
    parser.add_argument("--stage2-fraction", type=float, default=0.85)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--lora-lr", type=float, default=1e-4)
    parser.add_argument("--local-lr", type=float, default=3e-5)
    parser.add_argument("--per-module-lr", action="store_true")
    parser.add_argument("--freeze-locals-stage1", action="store_true")
    parser.add_argument("--ce-weight", type=float, default=1.0)
    parser.add_argument("--kl-weight", type=float, default=0.5)
    parser.add_argument("--kl-temperature", type=float, default=1.0)
    parser.add_argument("--hidden-weight", type=float, default=0.0)
    parser.add_argument("--boundary-weight", type=float, default=0.25)
    parser.add_argument("--boundary-log-rms-weight", type=float, default=0.25)
    parser.add_argument("--recursive-weight", type=float, default=0.0)
    parser.add_argument("--grounded-l1-recgen", action="store_true")
    parser.add_argument("--use-token-feedback", action="store_true")
    parser.add_argument("--boundary-biased-chunker", action="store_true")
    parser.add_argument("--calibrate-gains", action="store_true")
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--loss-tile-size", type=int, default=32)
    parser.add_argument("--eval-prefix-tokens", type=int, default=32)
    parser.add_argument("--teacher-cache-dir", type=str, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--skip-bench", action="store_true")
    parser.add_argument("--bench-contexts", type=int, nargs="+", default=[2048, 8192, 16384, 32768, 65536])
    parser.add_argument("--bench-decode-len", type=int, default=64)
    parser.add_argument("--corpus-c4-gz", type=str, default=None, help="Path to C4 .json.gz shard")
    parser.add_argument(
        "--wikitext-dir",
        default="data/wikitext-2-raw",
    )
    parser.add_argument("--reuse-stock-summary", type=str, default=None)
    parser.add_argument("--output-dir", default="runs/qwen3-1.7b-L1-4-v2")
    parser.add_argument("--dry-run", action="store_true", help="CPU-only config & memory inspection")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.corpus_c4_gz is not None and not Path(args.corpus_c4_gz).exists():
        raise FileNotFoundError(f"Specified --corpus-c4-gz does not exist: {args.corpus_c4_gz}")

    watchdog = MemoryWatchdog(min_start_ram_gib=8.0, min_runtime_ram_gib=4.0, min_free_vram_gib=2.0)
    ram_stats = watchdog.check(phase="start", device=None)
    print(f"[preflight] Host RAM available: {ram_stats['available_gib']:.2f} / {ram_stats['total_gib']:.2f} GiB", flush=True)

    teacher_path = Path(args.teacher_id)
    if teacher_path.exists():
        info = inspect_hf_model(teacher_path)
        print("[inspect]", json.dumps(info, indent=2), flush=True)

    if args.dry_run:
        print("[dry-run] Complete — zero GPU operations performed.", flush=True)
        return

    with acquire_r9700_lock():
        from transformers import AutoModelForCausalLM, AutoTokenizer

        device = torch.device("cuda:0")
        t_start_all = time.perf_counter()
        print(f"[load] Loading teacher {args.teacher_id} in BF16 on {device}...", flush=True)
        tokenizer = AutoTokenizer.from_pretrained(args.teacher_id)
        teacher = AutoModelForCausalLM.from_pretrained(
            args.teacher_id, dtype=torch.bfloat16, device_map={"": device}
        )
        teacher.eval()

        test_path = Path(args.wikitext_dir) / "wiki.test.raw"
        test_ids = torch.tensor(
            tokenizer.encode(test_path.read_text(encoding="utf-8")[:60_000], add_special_tokens=False),
            dtype=torch.long,
            device=device,
        )

        # Paired stock evaluation on exact same window & prefix_tokens.
        stock_paired_eval = evaluate_paired_perplexity(
            teacher,
            test_ids,
            mode="stock_hf",
            window_size=args.seq_len,
            prefix_tokens=args.eval_prefix_tokens,
        )
        stock_full_eval = evaluate_paired_perplexity(
            teacher,
            test_ids,
            mode="stock_hf",
            window_size=args.seq_len,
            prefix_tokens=1,
        )
        stock_ppl = float(stock_full_eval["ppl"])
        print(
            f"[eval] Stock Teacher WikiText-2 PPL: full={stock_ppl:.3f} | "
            f"paired(prefix={args.eval_prefix_tokens})={stock_paired_eval['ppl']:.3f} "
            f"({stock_paired_eval['token_count']} toks)",
            flush=True,
        )

        bench_rows: list[BenchRow] = []
        reused_stock = False
        if args.reuse_stock_summary and Path(args.reuse_stock_summary).exists():
            prev = json.loads(Path(args.reuse_stock_summary).read_text(encoding="utf-8"))
            if prev.get("teacher_id") == args.teacher_id:
                for r in prev.get("bench_rows", []):
                    if r.get("mode") == "stock_hf":
                        bench_rows.append(BenchRow(**r))
                reused_stock = len(bench_rows) > 0
                print(f"[eval] Reused {len(bench_rows)} stock bench rows for matching teacher_id.", flush=True)
        if not reused_stock and not args.skip_bench:
            _ = benchmark_hf_stock(
                teacher, torch.randint(0, teacher.config.vocab_size, (1, 128), device=device), 8, name="warmup"
            )
            for ctx in args.bench_contexts:
                try:
                    prompt = torch.randint(0, teacher.config.vocab_size, (1, ctx), device=device)
                    row = benchmark_hf_stock(teacher, prompt, args.bench_decode_len, name="Stock-Qwen3-1.7B")
                    bench_rows.append(row)
                    print(
                        f"[bench][stock] ctx={ctx:6d} | TTFT={row.ttft_ms:8.1f} ms | "
                        f"decode={row.decode_tok_per_s:6.1f} tok/s | KV={row.peak_kv_mib:8.2f} MiB | "
                        f"TPM={row.tpm_tok_s_per_gib:8.1f}",
                        flush=True,
                    )
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    print(f"[bench][stock] ctx={ctx:6d} | OOM on R9700!", flush=True)

        spec = ConversionSpec(
            chunk_sizes=tuple(args.chunk_sizes),
            lora=LoRAConfig(
                enabled=True,
                rank=args.lora_rank,
                alpha=float(args.lora_rank * 2),
                target_modules=tuple(args.lora_targets),
            ),
            freeze_coarse_backbone=True,
            freeze_embeddings=True,
            freeze_lm_head=True,
            recursive_loss_weight=args.recursive_weight,
            use_token_feedback=args.use_token_feedback,
            grounded_l1_recgen=args.grounded_l1_recgen,
            boundary_biased_chunker=args.boundary_biased_chunker,
            unfreeze_top_norm=True,
        )
        student, report = convert_from_hf_causal_lm(teacher, spec)
        boundary_layer_idx = report.layer_mapping[f"enc_{len(args.chunk_sizes)}"][-1]
        print(f"[convert] boundary_layer_idx={boundary_layer_idx}", flush=True)
        print("[convert]", json.dumps(report.to_dict(), indent=2), flush=True)

        # Calibrate boundary RMS gains from teacher cache metadata or quick 4-seq calibration pass.
        gain_calibration: dict[str, float] | None = None
        if args.calibrate_gains:
            embed_rms = None
            bnd_rms = None
            if args.teacher_cache_dir and (Path(args.teacher_cache_dir) / "cache_meta.json").exists():
                cm = json.loads((Path(args.teacher_cache_dir) / "cache_meta.json").read_text(encoding="utf-8"))
                embed_rms = cm.get("embed_rms_median")
                bnd_rms = cm.get("boundary_rms_median")
            if embed_rms is None or bnd_rms is None:
                cal_ids = test_ids[: args.seq_len * 2].view(2, args.seq_len)
                with torch.no_grad():
                    inner = getattr(teacher, "model", teacher)
                    embed_rms = float(inner.embed_tokens(cal_ids).float().pow(2).mean(dim=-1).sqrt().median().item())
                    cap: list[torch.Tensor] = []
                    h_hdl = inner.layers[boundary_layer_idx].register_forward_hook(
                        lambda _m, _i, o: cap.append((o[0] if isinstance(o, tuple) else o).detach())
                    )
                    try:
                        inner(input_ids=cal_ids, use_cache=False, output_hidden_states=False, return_dict=True)
                    finally:
                        h_hdl.remove()
                    bnd_rms = float(cap[0].float().pow(2).mean(dim=-1).sqrt().median().item())
            gain_calibration = student.calibrate_boundary_gains(
                embed_rms=float(embed_rms),
                boundary_rms=float(bnd_rms),
                unfreeze_top_norm=True,
            )
            print(f"[calibrate] Boundary gains calibrated: {gain_calibration}", flush=True)

        (out_dir / "conversion_report.json").write_text(json.dumps(report.to_dict(), indent=2))
        student.config.save_json(out_dir / "recgen_config.json")

        stock_blk_cfg = TransformerBlockConfig(
            hidden_size=teacher.config.hidden_size,
            intermediate_size=teacher.config.intermediate_size,
            num_layers=teacher.config.num_hidden_layers,
            num_attention_heads=teacher.config.num_attention_heads,
            num_key_value_heads=teacher.config.num_key_value_heads,
            head_dim=getattr(teacher.config, "head_dim", teacher.config.hidden_size // teacher.config.num_attention_heads),
        )

        # Free teacher VRAM immediately if training from an offline top-K teacher cache!
        use_offline_cache = args.teacher_cache_dir is not None
        if use_offline_cache:
            del teacher
            teacher = None
            torch.cuda.empty_cache()
            print("[cache] Freed online teacher from VRAM; training from offline top-K cache.", flush=True)

        student.eval()
        pre_eval = evaluate_paired_perplexity(
            student, test_ids, mode="hiergen", window_size=args.seq_len, prefix_tokens=1
        )
        pre_ppl = float(pre_eval["ppl"])
        print(f"[eval] RecGen (pre-distill, step 0) WikiText-2 PPL: {pre_ppl:.3f}", flush=True)

        metrics_jsonl = out_dir / "metrics.jsonl"
        ckpt_path = out_dir / "checkpoints" / "latest.pt"
        if not args.resume and metrics_jsonl.exists():
            metrics_jsonl.unlink()

        dcfg = DistillConfig(
            max_steps=args.max_steps,
            lr=args.lr,
            min_lr=args.lr * 0.1,
            warmup_steps=max(20, args.max_steps // 15),
            grad_accum_steps=args.grad_accum,
            ce_weight=args.ce_weight,
            kl_weight=args.kl_weight,
            kl_temperature=args.kl_temperature,
            hidden_weight=args.hidden_weight,
            boundary_weight=args.boundary_weight,
            boundary_log_rms_weight=args.boundary_log_rms_weight,
            boundary_layer_idx=boundary_layer_idx,
            recursive_weight=args.recursive_weight,
            use_tiled_loss=True,
            loss_tile_size=args.loss_tile_size,
            use_per_module_lr=args.per_module_lr,
            lora_lr=args.lora_lr,
            local_lr=args.local_lr,
            freeze_locals_in_stage1=args.freeze_locals_stage1,
            stage1_fraction=args.stage1_fraction,
            stage2_fraction=args.stage2_fraction,
            precision="bf16",
            gradient_checkpointing=True,
            watchdog_interval=10,
            checkpoint_dir=str(out_dir / "checkpoints"),
            save_every=max(200, args.max_steps // 4),
            metrics_jsonl_path=str(metrics_jsonl),
            detach_recgen_state=True,
        )
        trainer = RecGenDistillationTrainer(
            student=student, teacher=teacher, config=dcfg, device=device, watchdog=watchdog
        )

        if use_offline_cache:
            assert args.teacher_cache_dir is not None
            batch_gen: Any = CachedTeacherBatchIterator(
                args.teacher_cache_dir, batch_size=args.batch_size, shuffle=True, seed=42
            )
            corpus_desc = f"teacher_cache:{args.teacher_cache_dir}"
        elif args.corpus_c4_gz:
            print(f"[data] Streaming diverse English sequences from {args.corpus_c4_gz}", flush=True)
            batch_gen = build_token_batches_from_c4_gz(
                Path(args.corpus_c4_gz), tokenizer, args.seq_len, args.batch_size
            )
            corpus_desc = args.corpus_c4_gz
        else:
            train_path = Path(args.wikitext_dir) / "wiki.train.raw"
            print(f"[data] Using WikiText-2 train corpus {train_path}", flush=True)
            batch_gen = build_token_batches_from_wikitext(train_path, tokenizer, args.seq_len, args.batch_size)
            corpus_desc = str(train_path)

        if args.resume and ckpt_path.exists():
            resumed_step = trainer.load_checkpoint(ckpt_path, batch_iterator=batch_gen)
            print(f"[resume] Restored checkpoint at step {resumed_step}.", flush=True)
            if metrics_jsonl.exists():
                kept = []
                for line in metrics_jsonl.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    try:
                        rec = json.loads(line)
                        if int(rec.get("step", 0)) <= resumed_step:
                            kept.append(line)
                    except json.JSONDecodeError:
                        break
                metrics_jsonl.write_text("\n".join(kept) + ("\n" if kept else ""), encoding="utf-8")

        t_distill_0 = time.perf_counter()
        log_interval = 50
        toks_per_step = args.batch_size * args.grad_accum * args.seq_len

        def _on_step(rec: dict) -> None:
            step = int(rec["step"])
            if step == 1 or step % log_interval == 0 or step == args.max_steps:
                ram_now = watchdog.read_host_memory_gib()["available_gib"]
                gpu_now = watchdog.read_gpu_memory_gib(device)
                used_v = gpu_now["total_vram_gib"] - gpu_now["free_vram_gib"]
                elapsed = max(time.perf_counter() - t_distill_0, 1e-6)
                tps = (step * toks_per_step) / elapsed
                print(
                    f"[distill] step={step:4d}/{args.max_steps} | stg={rec['stage']} "
                    f"p_rec={rec['recgen_prob']:.2f} lr={rec['lr']:.2e} | tot={rec['total_loss']:.4f} "
                    f"ce={rec['ce_loss']:.4f} kl={rec['kl_loss']:.4f} "
                    f"bnd={rec['boundary_loss']:.4f} rec={rec['recursive_loss']:.4f} | "
                    f"{tps:.0f} tok/s | VRAM={used_v:.2f}G RAM={ram_now:.1f}G | {elapsed:.0f}s",
                    flush=True,
                )

        trainer.train(batch_gen, step_callback=_on_step)
        (out_dir / "distill_history.json").write_text(json.dumps(trainer.history, indent=2))

        if teacher is not None:
            del teacher
        del trainer
        torch.cuda.empty_cache()

        # Export clean BF16 deployable weights (with LoRA merged into base weights).
        student.merge_lora()
        student.to(dtype=torch.bfloat16)
        student.eval()
        bf16_path = out_dir / "recgen_bf16.pt"
        torch.save(student.state_dict(), bf16_path)
        print(f"[export] Saved merged BF16 RecGen weights to {bf16_path}", flush=True)

        hier_full_eval = evaluate_paired_perplexity(
            student, test_ids, mode="hiergen", window_size=args.seq_len, prefix_tokens=1
        )
        hier_paired_eval = evaluate_paired_perplexity(
            student, test_ids, mode="hiergen", window_size=args.seq_len, prefix_tokens=args.eval_prefix_tokens
        )
        recgen_paired_eval = evaluate_paired_perplexity(
            student, test_ids, mode="recgen", window_size=args.seq_len, prefix_tokens=args.eval_prefix_tokens
        )
        hier_excess = bootstrap_paired_excess_nll(hier_paired_eval, stock_paired_eval)
        recgen_excess = bootstrap_paired_excess_nll(recgen_paired_eval, stock_paired_eval)
        post_ppl = float(hier_full_eval["ppl"])
        recgen_ppl = float(recgen_paired_eval["ppl"])

        # G1 Fork Test
        B = student.meta_block_size
        fork_res = recgen_fork_test(
            student,
            prompt_ids=test_ids[: B * 4].unsqueeze(0),
            block_a=test_ids[B * 4 : B * 5].unsqueeze(0),
            block_b=test_ids[B * 8 : B * 9].unsqueeze(0),
        )
        print(
            f"[eval] WikiText-2 PPL: Stock={stock_ppl:.3f} (paired={stock_paired_eval['ppl']:.3f}) | "
            f"HierGen={post_ppl:.3f} (paired={hier_paired_eval['ppl']:.3f}, excess={hier_excess['excess_nll']:+.4f} nats) | "
            f"RecGen(paired)={recgen_ppl:.3f} (excess={recgen_excess['excess_nll']:+.4f} nats) | "
            f"ForkTest={fork_res['passed']} (logit_diff={fork_res['next_block_logit_max_diff']:.4f})",
            flush=True,
        )

        # Sample continuations
        sample_prompts = [
            "The history of modern computing began in the twentieth century when",
            "Explain why long-context language models become memory-bandwidth bound during decoding:",
        ]
        sample_lines = []
        for sp in sample_prompts:
            pids = tokenizer.encode(sp, return_tensors="pt").to(device)
            gen_ids, _ = student.generate(pids, max_new_tokens=96, mode="recgen", temperature=0.0)
            decoded = tokenizer.decode(gen_ids[0], skip_special_tokens=True)
            sample_lines.append(f"=== PROMPT ===\n{sp}\n=== RecGen recursive generation ===\n{decoded}\n")
        (out_dir / "samples.txt").write_text("\n".join(sample_lines), encoding="utf-8")

        if not args.skip_bench:
            _ = benchmark_recgen(
                student,
                torch.randint(0, student.config.vocab_size, (1, 128), device=device),
                16,
                mode="recgen",
                name="warmup",
            )
            chunk_tag = "x".join(str(c) for c in args.chunk_sizes)
            for ctx in args.bench_contexts:
                prompt = torch.randint(0, student.config.vocab_size, (1, ctx), device=device)
                for mode in ("hiergen", "recgen"):
                    try:
                        row = benchmark_recgen(
                            student,
                            prompt,
                            args.bench_decode_len,
                            mode=mode,
                            name=f"RecGen-{chunk_tag}-Qwen3-1.7B",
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

        md = format_markdown_table(bench_rows) if bench_rows else ""
        scaling = analytical_kv_scaling_table(stock_blk_cfg, student.config)
        summary = {
            "teacher_id": args.teacher_id,
            "chunk_sizes": args.chunk_sizes,
            "max_steps": args.max_steps,
            "corpus": corpus_desc,
            "gain_calibration": gain_calibration,
            "stock_wikitext2_ppl": stock_ppl,
            "recgen_pre_distill_ppl": pre_ppl,
            "recgen_post_distill_ppl": post_ppl,
            "recgen_post_recgen_ppl": recgen_ppl,
            "paired_eval": {
                "window_size": args.seq_len,
                "prefix_tokens": args.eval_prefix_tokens,
                "token_count": stock_paired_eval["token_count"],
                "corpus_sha256": stock_paired_eval["corpus_sha256"],
                "stock_ppl": stock_paired_eval["ppl"],
                "hiergen_ppl": hier_paired_eval["ppl"],
                "recgen_ppl": recgen_paired_eval["ppl"],
                "hiergen_excess": hier_excess,
                "recgen_excess": recgen_excess,
            },
            "recgen_fork_test": fork_res,
            "total_wall_seconds": time.perf_counter() - t_start_all,
            "bench_rows": [asdict(r) for r in bench_rows],
            "analytical_kv_scaling": scaling,
        }
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        if md:
            (out_dir / "benchmark.md").write_text(md + "\n", encoding="utf-8")
            print("\n=== FINAL SIDE-BY-SIDE BENCHMARK ===", flush=True)
            print(md, flush=True)
        print(f"\n[done] Total wall time: {summary['total_wall_seconds']/60:.1f} min. Saved to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
