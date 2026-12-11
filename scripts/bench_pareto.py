#!/usr/bin/env python3
"""Benchmark stock causal LMs and RecGen on CPU, CUDA, or ROCm."""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from recgen.bench import _sync
from recgen.cache import HFHybridCacheAdapter
from recgen.config import LoRAConfig, RecGenConfig, TransformerBlockConfig
from recgen.convert import ConversionSpec, HFHybridBackboneWrapper, convert_from_toy_transformer
from recgen.distill import MemoryWatchdog
from recgen.layers import RMSNorm
from recgen.model import RecGenModel, VanillaCausalLM


PARETO = (
    "PF_2048_128_B1",
    "DE_128_2048_B1",
    "DE_2048_256_B8",
    "DE_2048_256_B32",
    "DE_8192_256_B1",
    "DE_8192_256_B8",
)
LONGCTX = ("DE_32768_128_B1", "DE_65536_128_B1")
SUITES = {
    "pareto": PARETO,
    "longctx": LONGCTX,
    "all": PARETO + LONGCTX,
    "quick": (PARETO[0], PARETO[2], PARETO[4]),
}
PREFILL_CHUNK_SIZE = 512
WARMUP_PROMPT_LIMIT = 32


@dataclass(frozen=True)
class Workload:
    name: str
    prompt_len: int
    decode_len: int
    batch_size: int

    @classmethod
    def parse(cls, name: str) -> Workload:
        match = re.fullmatch(r"(?:PF|DE)_([1-9][0-9]*)_([1-9][0-9]*)_B([1-9][0-9]*)", name)
        if match is None:
            raise ValueError(
                f"Invalid workload {name!r}. Expected PF_<prompt>_<decode>_B<batch> "
                "or DE_<prompt>_<decode>_B<batch>."
            )
        prompt_len, decode_len, batch_size = map(int, match.groups())
        return cls(name, prompt_len, decode_len, batch_size)


@dataclass(frozen=True)
class ModelSpec:
    name: str
    kind: Literal["hf", "toy_stock", "toy_recgen", "checkpoint", "config"]
    source: str | None = None


def load_hf_model(source: str) -> torch.nn.Module:
    from transformers import AutoModelForCausalLM

    try:
        return AutoModelForCausalLM.from_pretrained(
            source, dtype=torch.bfloat16, attn_implementation="sdpa", trust_remote_code=True
        ).eval()
    except TypeError:
        return AutoModelForCausalLM.from_pretrained(
            source, torch_dtype=torch.bfloat16, attn_implementation="sdpa", trust_remote_code=True
        ).eval()


def make_recgen(config: RecGenConfig) -> RecGenModel:
    if config.backbone_mode == "native":
        return RecGenModel(config)

    from transformers import AutoConfig, AutoModelForCausalLM

    if not config.source_model_name:
        raise ValueError("An HF hybrid RecGen config needs source_model_name to reconstruct its backbone.")
    hf_config = AutoConfig.from_pretrained(config.source_model_name)
    hf_model = AutoModelForCausalLM.from_config(hf_config, attn_implementation="sdpa")
    backbone = getattr(hf_model, "model", hf_model)
    backbone = getattr(backbone, "language_model", backbone)
    top = config.encoders[-1]
    return RecGenModel(config, top_encoder_override=HFHybridBackboneWrapper(
        backbone, hidden_size=top.hidden_size, num_layers=top.num_layers
    ))


def checkpoint_file(path: Path) -> Path:
    if path.is_file():
        return path
    for folder in (path / "export_bf16", path, path / "checkpoints"):
        for name in ("model_bf16.pt", "model.pt", "recgen_bf16.pt", "best_weights.pt", "latest.pt"):
            candidate = folder / name
            if candidate.is_file():
                return candidate
    raise FileNotFoundError(f"No supported RecGen checkpoint found at {path}")


def load_recgen_checkpoint(path: Path, stock_source: str | None) -> tuple[RecGenModel, int]:
    payload = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    weights = payload.get("model_state_dict", payload.get("model", payload))
    config_path = next(
        (parent / "recgen_config.json" for parent in (path.parent, path.parent.parent)
         if (parent / "recgen_config.json").is_file()),
        None,
    )
    if "recgen_config" in payload:
        config = RecGenConfig.from_dict(payload["recgen_config"])
    elif config_path is not None:
        config = RecGenConfig.load_json(config_path)
    elif stock_source is not None:
        # Older grounded Qwen3 checkpoints need the stock model to reconstruct their config.
        merged = sum(name.endswith(".lora_a") for name in weights)
        del weights, payload
        from eval_qwen3_06b import load_checkpoint

        model = load_checkpoint(path, load_hf_model(stock_source))
        return model, merged
    else:
        raise ValueError(f"{path} needs recgen_config metadata or --model-dir for a legacy Qwen3 checkpoint.")

    model = make_recgen(config)
    if (
        stock_source is not None
        and any(k not in weights for k in ("enc_embed.weight", "dec_embed.weight", "lm_head.weight"))
    ):
        stock_ref = load_hf_model(stock_source)
        emb_w = stock_ref.model.embed_tokens.weight.detach().to(device="cpu", dtype=torch.bfloat16)
        head_w = stock_ref.lm_head.weight.detach().to(device="cpu", dtype=torch.bfloat16)
        weights = dict(weights)
        weights.setdefault("enc_embed.weight", emb_w)
        weights.setdefault("dec_embed.weight", emb_w)
        weights.setdefault("lm_head.weight", head_w)
        del stock_ref
    if "decoders.0.norm.weight" in weights:
        model.decoders[0].norm = RMSNorm(config.decoder_embed_dim, eps=config.rms_norm_eps)
    if any(name.endswith(".lora_a") for name in weights):
        model.encoders[-1].inject_lora(config.lora, freeze_base=True)
    model.load_state_dict(weights, strict=True)
    return model, model.merge_lora()


def load_model(
    spec: ModelSpec, stock_source: str | None, dtype: torch.dtype
) -> tuple[torch.nn.Module, dict[str, Any]]:
    metadata = asdict(spec)
    if spec.kind == "hf":
        model = load_hf_model(spec.source)
        return model, {**metadata, "config": model.config.to_dict(), "attention": "sdpa"}
    if spec.kind == "checkpoint":
        path = checkpoint_file(Path(spec.source)).resolve()
        model, merged = load_recgen_checkpoint(path, stock_source)
        metadata.update(checkpoint=str(path), merged_lora_modules=merged)
    elif spec.kind == "config":
        model = make_recgen(RecGenConfig.load_json(spec.source))
    else:
        block = TransformerBlockConfig(
            hidden_size=32, intermediate_size=64, num_layers=4,
            num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=2048,
        )
        stock = VanillaCausalLM(vocab_size=64, block_cfg=block).to(dtype=dtype)
        if spec.kind == "toy_stock":
            config = {"vocab_size": stock.vocab_size, "block": asdict(block),
                      "tie_word_embeddings": stock.tie_word_embeddings}
            return stock, {**metadata, "config": config}
        model, _ = convert_from_toy_transformer(
            stock, ConversionSpec(chunk_sizes=(2, 2), lora=LoRAConfig(enabled=False))
        )
    return model, {**metadata, "config": model.config.to_dict()}


def decode_stock(
    model: torch.nn.Module, prompt: torch.Tensor, decode_len: int
) -> tuple[float, float, int]:
    if isinstance(model, VanillaCausalLM):
        def forward(ids, cache):
            output = model(ids, past_kv=cache, use_cache=True, return_hidden_states=True, return_logits=False)
            return model.lm_head(output["hidden_states"][:, -1:, :]), output["past_kv"]
    else:
        def forward(ids, cache):
            output = model(input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
            return output.logits, output.past_key_values

    cache = None
    for chunk in prompt.split(PREFILL_CHUNK_SIZE, dim=1):
        logits, cache = forward(chunk, cache)
    _sync(prompt.device)
    decode_start = time.perf_counter()
    token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
    del logits
    _sync(prompt.device)
    first = time.perf_counter()

    # Commit every emitted token, including the last, to measure prompt + decode cache.
    for step in range(decode_len):
        logits, cache = forward(token, cache)
        if step + 1 < decode_len:
            token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        del logits
    _sync(prompt.device)
    decode_s = time.perf_counter() - decode_start
    if cache is None:
        raise RuntimeError("The stock model did not return a KV cache.")
    peak_kv_bytes = (
        cache.nbytes() if isinstance(model, VanillaCausalLM) else HFHybridCacheAdapter(cache).nbytes()
    )
    return first, decode_s, peak_kv_bytes


def decode_recgen(
    model: RecGenModel, prompt: torch.Tensor, decode_len: int, mtp_strategy: str | None = None
) -> tuple[float, float, int, float | None]:
    state = model.prefill(prompt, mode="recgen")
    blocks = math.ceil((decode_len + state.trailing_tokens.shape[1]) / model.meta_block_size)
    use_mtp = bool(mtp_strategy and mtp_strategy != "none" and getattr(model, "mtp_drafter", None) is not None)
    _sync(prompt.device)
    decode_start = time.perf_counter()
    if use_mtp:
        model.decode_meta_block_recgen_mtp(state, temperature=0.0, strategy=mtp_strategy)
    else:
        model.decode_meta_block_recgen(state, temperature=0.0, return_logits=False)
    _sync(prompt.device)
    first = time.perf_counter()
    for _ in range(blocks - 1):
        if use_mtp:
            model.decode_meta_block_recgen_mtp(state, temperature=0.0, strategy=mtp_strategy)
        else:
            model.decode_meta_block_recgen(state, temperature=0.0, return_logits=False)
    _sync(prompt.device)
    accept_rate = None
    if use_mtp and state.mtp_drafted_tokens > 0:
        accept_rate = state.mtp_accepted_tokens / float(state.mtp_drafted_tokens)
    return first, time.perf_counter() - decode_start, state.kv_cache.peak_total_kv_bytes(), accept_rate


def measure(
    model: torch.nn.Module, prompt: torch.Tensor, workload: Workload, mtp_strategy: str | None = None
) -> dict[str, Any]:
    device = prompt.device
    is_recgen = isinstance(model, RecGenModel)
    warmup_decode = model.meta_block_size + 1 if is_recgen else 2
    if is_recgen:
        decode_recgen(model, prompt[:, :WARMUP_PROMPT_LIMIT], min(warmup_decode, workload.decode_len), mtp_strategy)
    else:
        decode_stock(model, prompt[:, :WARMUP_PROMPT_LIMIT], min(warmup_decode, workload.decode_len))

    _sync(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    mtp_accept_rate = None
    if is_recgen:
        first, decode_s, peak_kv_bytes, mtp_accept_rate = decode_recgen(
            model, prompt, workload.decode_len, mtp_strategy
        )
    else:
        first, decode_s, peak_kv_bytes = decode_stock(model, prompt, workload.decode_len)
    peak_vram_gib = torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else 0.0
    decode_tok_s = workload.batch_size * workload.decode_len / decode_s
    kv_bytes_per_sample = peak_kv_bytes / workload.batch_size
    out = {
        "status": "OK",
        "ttft_ms": (first - start) * 1000,
        "decode_s": decode_s,
        "decode_tok_s": decode_tok_s,
        "decode_tok_s_per_stream": decode_tok_s / workload.batch_size,
        "peak_kv_bytes": peak_kv_bytes,
        "kv_bytes_per_sample": kv_bytes_per_sample,
        "kv_mib_per_sample": kv_bytes_per_sample / 2**20,
        "kv_bytes_per_token": kv_bytes_per_sample / (workload.prompt_len + workload.decode_len),
        "peak_vram_gib": peak_vram_gib,
        "peak_vram_ktpm": (decode_tok_s / 1000) / peak_vram_gib if peak_vram_gib else 0.0,
        "kv_tpm": decode_tok_s / (peak_kv_bytes / 2**30) if peak_kv_bytes else None,
    }
    if mtp_accept_rate is not None:
        out["mtp_accept_rate"] = mtp_accept_rate
    return out


@torch.no_grad()
def benchmark_model(
    spec: ModelSpec, workloads: list[Workload], device: torch.device, args: argparse.Namespace,
    watchdog: MemoryWatchdog | None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    dtype = torch.float32 if spec.kind.startswith("toy_") and device.type == "cpu" else torch.bfloat16
    torch.manual_seed(args.seed)
    model, metadata = load_model(spec, args.model_dir, dtype)
    metadata.update(dtype=str(dtype), packed_projections=0)
    try:
        model.to(device=device, dtype=dtype).eval()
        if isinstance(model, RecGenModel) and args.pack_projections:
            metadata["packed_projections"] = model.pack_inference_projections()
    except torch.cuda.OutOfMemoryError as exc:
        setup_error = str(exc)
    else:
        setup_error = None

    if setup_error is not None:
        del model
        torch.cuda.empty_cache()
        return metadata, [
            {"model": spec.name, "workload": w.name, "status": "OOM", "error": setup_error}
            for w in workloads
        ]

    vocab_size = model.vocab_size if isinstance(model, VanillaCausalLM) else model.config.vocab_size
    rows = []
    for index, workload in enumerate(workloads):
        if watchdog is not None:
            watchdog.check()
        row = {"model": spec.name, "workload": workload.name}
        try:
            generator = torch.Generator().manual_seed(args.seed + index)
            prompt = torch.randint(
                vocab_size, (workload.batch_size, workload.prompt_len), generator=generator, device="cpu"
            )
            row.update(measure(model, prompt.to(device), workload, mtp_strategy=getattr(args, "mtp_strategy", "none")))
        except torch.cuda.OutOfMemoryError as exc:
            row.update(status="OOM", error=str(exc))
        if row["status"] == "OOM":
            # Release the failed run's traceback and tensors before clearing the allocator.
            torch.cuda.empty_cache()
        rows.append(row)
    return metadata, rows


def compare_to_stock(rows: list[dict[str, Any]]) -> None:
    stock = {row["workload"]: row for row in rows if row["model"] == "Stock" and row["status"] == "OK"}
    for row in rows:
        baseline = stock.get(row["workload"])
        row.update(speedup_vs_stock=None, kv_compression_vs_stock=None)
        if row["status"] == "OK" and baseline is not None:
            row["speedup_vs_stock"] = row["decode_tok_s"] / baseline["decode_tok_s"]
            if row["peak_kv_bytes"]:
                row["kv_compression_vs_stock"] = baseline["peak_kv_bytes"] / row["peak_kv_bytes"]


def markdown(report: dict[str, Any]) -> str:
    columns = (
        ("TTFT (ms)", "ttft_ms", ",.2f"),
        ("Decode (s)", "decode_s", ",.4f"),
        ("Decode (tok/s)", "decode_tok_s", ",.1f"),
        ("Per stream (tok/s)", "decode_tok_s_per_stream", ",.1f"),
        ("Speedup", "speedup_vs_stock", ".2f"),
        ("Peak KV (B)", "peak_kv_bytes", ",d"),
        ("KV (B/sample)", "kv_bytes_per_sample", ",.1f"),
        ("KV (MiB/sample)", "kv_mib_per_sample", ".4f"),
        ("KV (B/token)", "kv_bytes_per_token", ",.1f"),
        ("KV compression", "kv_compression_vs_stock", ".2f"),
        ("Peak VRAM (GiB)", "peak_vram_gib", ".3f"),
        ("Peak VRAM kTPM", "peak_vram_ktpm", ".3f"),
        ("KV TPM", "kv_tpm", ",.1f"),
    )
    by_workload = {w["name"]: [] for w in report["workloads"]}
    for row in report["results"]:
        cells = [row["workload"], row["model"], row["status"]]
        for _, key, fmt in columns:
            value = row.get(key)
            suffix = "×" if key.endswith("_vs_stock") else ""
            cells.append("—" if value is None else format(value, fmt) + suffix)
        by_workload[row["workload"]].append("| " + " | ".join(cells) + " |")
    lines = [
        "# RecGen Pareto benchmark", "",
        "| Workload | Model | Status | " + " | ".join(label for label, _, _ in columns) + " |",
        "|---|---|---|" + "---:|" * len(columns),
    ]
    for rows in by_workload.values():
        lines.extend(rows)
    lines += [
        "",
        "Speedup and KV compression are relative to stock at the same workload. "
        "Decode timing starts after prefill and includes the first emission and final cache update. "
        "RecGen executes whole blocks and throughput counts the requested tokens. "
        "KV bytes count live cache tensors. Peak VRAM uses PyTorch peak allocated memory.",
        "",
        "<details><summary>Environment, workloads, and model configurations</summary>", "",
        "```json",
        json.dumps({key: value for key, value in report.items() if key != "results"}, indent=2),
        "```", "", "</details>",
    ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", help="Stock Hugging Face model path or repository ID")
    parser.add_argument("--ckpt-dir", action="extend", nargs="+", type=Path, default=[],
                        help="RecGen checkpoint directories or weight files")
    parser.add_argument("--recgen-config", action="extend", nargs="+", type=Path, default=[],
                        help="RecGen JSON configs for random-weight runs")
    parser.add_argument("--toy", action="store_true", help="Benchmark a tiny stock model and its RecGen conversion")
    parser.add_argument("--pack-projections", action="store_true", help="Pack RecGen inference projections")
    parser.add_argument("--mtp-strategy", choices=("none", "h0_mtp2", "boundary_mtp3"), default="none",
                        help="Optional lossless in-block MTP speculative decoding strategy for RecGen models")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda[:index], or rocm[:index]")
    parser.add_argument("--suite", choices=SUITES, default="pareto")
    parser.add_argument("--workloads", help="Comma-separated workload names that replace the suite")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--check-host-ram", action="store_true", help="Enable the host MemoryWatchdog")
    parser.add_argument("--out-json", type=Path)
    parser.add_argument("--out-md", type=Path)
    args = parser.parse_args(argv)
    if args.toy and args.model_dir:
        parser.error("--toy provides its own stock model. Choose --toy or --model-dir.")
    if not (args.toy or args.model_dir or args.ckpt_dir or args.recgen_config):
        parser.error("Choose at least one of --model-dir, --ckpt-dir, --recgen-config, or --toy.")

    names = SUITES[args.suite] if args.workloads is None else args.workloads.split(",")
    try:
        workloads = [Workload.parse(name.strip()) for name in names]
    except ValueError as exc:
        parser.error(str(exc))
    if len({w.name for w in workloads}) != len(workloads):
        parser.error("Workload names must be unique.")

    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device_name = re.sub(r"^rocm(?=:|$)", "cuda", device_name)
    if re.fullmatch(r"cpu|cuda(?::[0-9]+)?", device_name) is None:
        parser.error("--device must be auto, cpu, cuda[:index], or rocm[:index].")
    device = torch.device(device_name)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            parser.error("No CUDA or ROCm accelerator is available.")
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        torch.cuda.set_device(device)
    elif args.toy:
        torch.set_num_threads(1)

    watchdog = MemoryWatchdog() if args.check_host_ram else None
    if watchdog is not None:
        watchdog.check(phase="start")

    specs = []
    if args.toy:
        specs.extend((ModelSpec("Stock", "toy_stock"), ModelSpec("RecGen (toy)", "toy_recgen")))
    elif args.model_dir:
        specs.append(ModelSpec("Stock", "hf", args.model_dir))
    specs.extend(ModelSpec(f"RecGen checkpoint {i}", "checkpoint", str(path.resolve()))
                 for i, path in enumerate(args.ckpt_dir, 1))
    specs.extend(ModelSpec(f"RecGen config {i}", "config", str(path.resolve()))
                 for i, path in enumerate(args.recgen_config, 1))

    report = {
        "environment": {
            "device": str(device),
            "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "pytorch_version": str(torch.__version__),
            "cuda_version": torch.version.cuda,
            "hip_version": torch.version.hip,
            "cpu_threads": torch.get_num_threads(),
        },
        "benchmark": {
            "suite": args.suite,
            "custom_workloads": args.workloads is not None,
            "seed": args.seed,
            "prefill_chunk_size": PREFILL_CHUNK_SIZE,
            "logits_to_keep": 1,
            "warmup_prompt_limit": WARMUP_PROMPT_LIMIT,
            "pack_projections": args.pack_projections,
            "check_host_ram": args.check_host_ram,
        },
        "workloads": [asdict(workload) for workload in workloads],
        "models": [],
        "results": [],
    }
    for spec in specs:
        metadata, rows = benchmark_model(spec, workloads, device, args, watchdog)
        report["models"].append(metadata)
        report["results"].extend(rows)
        if device.type == "cuda":
            torch.cuda.empty_cache()
    compare_to_stock(report["results"])
    md = markdown(report)
    print(md, end="")
    for path, content in ((args.out_json, json.dumps(report, indent=2) + "\n"), (args.out_md, md)):
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")


if __name__ == "__main__":
    main()
