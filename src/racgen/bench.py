"""Side-by-side throughput, TTFT, KV-cache memory, TPM, and PPL benchmark runtime."""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import torch
import torch.nn.functional as F

from racgen.config import RacgenConfig, TransformerBlockConfig
from racgen.convert import ConversionSpec, convert_from_toy_transformer
from racgen.model import RacgenModel, VanillaCausalLM


@dataclass
class BenchRow:
    model_name: str
    mode: str
    prompt_len: int
    decode_len: int
    ttft_ms: float
    decode_ms: float
    decode_tok_per_s: float
    peak_kv_bytes: int
    peak_kv_mib: float
    kv_bytes_per_token: float
    tpm_tok_s_per_gib: float


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.no_grad()
def benchmark_vanilla(
    model: VanillaCausalLM,
    prompt_ids: torch.Tensor,
    decode_len: int,
    name: str = "VanillaTransformer",
) -> BenchRow:
    device = prompt_ids.device
    bsz, prompt_len = prompt_ids.shape
    model.eval()

    _sync(device)
    t0 = time.perf_counter()
    out = model(prompt_ids, use_cache=True)
    _sync(device)
    ttft_s = time.perf_counter() - t0

    cache = out["past_kv"]
    assert cache is not None
    logits = out["logits"][:, -1, :]  # type: ignore[index]

    _sync(device)
    t1 = time.perf_counter()
    for _ in range(decode_len):
        next_tok = logits.argmax(dim=-1, keepdim=True)
        step = model(next_tok, past_kv=cache, use_cache=True)
        cache = step["past_kv"]
        logits = step["logits"][:, -1, :]  # type: ignore[index]
    _sync(device)
    decode_s = max(time.perf_counter() - t1, 1e-9)

    total_tokens = prompt_len + decode_len
    peak_bytes = cache.nbytes()
    decode_tps = (bsz * decode_len) / decode_s
    peak_gib = max(peak_bytes / (1024.0**3), 1e-12)

    return BenchRow(
        model_name=name,
        mode="vanilla",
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


@torch.no_grad()
def benchmark_racgen(
    model: RacgenModel,
    prompt_ids: torch.Tensor,
    decode_len: int,
    mode: Literal["racgen", "hiergen"] = "racgen",
    name: str = "RACGEN",
) -> BenchRow:
    device = prompt_ids.device
    bsz, prompt_len = prompt_ids.shape
    model.eval()

    _sync(device)
    t0 = time.perf_counter()
    state = model.prefill(prompt_ids, mode=mode)
    _sync(device)
    ttft_s = time.perf_counter() - t0

    B = model.meta_block_size
    blocks_needed = math.ceil((decode_len + state.trailing_tokens.shape[1]) / float(B))

    _sync(device)
    t1 = time.perf_counter()
    for _ in range(blocks_needed):
        if mode == "racgen":
            model.decode_meta_block_racgen(state, temperature=0.0)
        else:
            model.decode_meta_block_hiergen(state, temperature=0.0)
    _sync(device)
    decode_s = max(time.perf_counter() - t1, 1e-9)

    produced = blocks_needed * B
    total_tokens = state.total_tokens_seen
    peak_bytes = state.kv_cache.peak_total_kv_bytes()
    decode_tps = (bsz * produced) / decode_s
    peak_gib = max(peak_bytes / (1024.0**3), 1e-12)

    return BenchRow(
        model_name=name,
        mode=mode,
        prompt_len=prompt_len,
        decode_len=produced,
        ttft_ms=ttft_s * 1000.0,
        decode_ms=decode_s * 1000.0,
        decode_tok_per_s=decode_tps,
        peak_kv_bytes=peak_bytes,
        peak_kv_mib=peak_bytes / (1024.0**2),
        kv_bytes_per_token=peak_bytes / float(bsz * max(total_tokens, 1)),
        tpm_tok_s_per_gib=decode_tps / peak_gib,
    )


@torch.no_grad()
def evaluate_perplexity(
    model: RacgenModel | VanillaCausalLM,
    token_ids: torch.Tensor,
    window_size: int = 256,
) -> float:
    """Compute next-token perplexity over a 1D or (1, N) token sequence."""
    if token_ids.dim() == 1:
        token_ids = token_ids.unsqueeze(0)
    model.eval()
    total_nll = 0.0
    total_count = 0
    seq_len = token_ids.shape[1]

    for start in range(0, seq_len - 1, window_size):
        chunk = token_ids[:, start : min(seq_len, start + window_size)]
        if chunk.shape[1] < 2:
            continue
        if isinstance(model, RacgenModel):
            out = model(chunk, labels=None, return_states=False)
            assert out.logits is not None
            logits = out.logits[:, 1:, :].float()
            targets = chunk[:, 1:]
        else:
            out_v = model(chunk, use_cache=False)
            logits = out_v["logits"][:, :-1, :].float()  # type: ignore[index]
            targets = chunk[:, 1:]
        nll = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            targets.reshape(-1),
            reduction="sum",
        )
        total_nll += float(nll.item())
        total_count += int(targets.numel())

    if total_count == 0:
        raise ValueError(f"Zero evaluation targets scored (seq_len={seq_len}, window_size={window_size}).")
    return math.exp(total_nll / float(total_count))


def analytical_kv_scaling_table(
    stock_cfg: TransformerBlockConfig,
    racgen_cfg: RacgenConfig,
    context_lengths: tuple[int, ...] = (2048, 8192, 32768, 65536, 131072, 1048576),
    dtype_bytes: int = 2,
) -> list[dict[str, Any]]:
    """Compute exact analytical KV-cache comparison from 2K to 1M tokens."""
    rows: list[dict[str, Any]] = []
    local_o1 = racgen_cfg.theoretical_peak_local_kv_bytes(batch_size=1, dtype_bytes=dtype_bytes)
    for ctx in context_lengths:
        stock_b = ctx * stock_cfg.kv_bytes_per_position(dtype_bytes)
        hier_b = racgen_cfg.theoretical_global_kv_bytes(ctx, mode="hiergen", dtype_bytes=dtype_bytes) + local_o1
        rec_b = racgen_cfg.theoretical_global_kv_bytes(ctx, mode="racgen", dtype_bytes=dtype_bytes) + local_o1
        rows.append(
            {
                "context_len": ctx,
                "stock_mib": round(stock_b / (1024.0**2), 3),
                "racgen_hiergen_mib": round(hier_b / (1024.0**2), 3),
                "racgen_recursive_mib": round(rec_b / (1024.0**2), 3),
                "racgen_compression_ratio": round(stock_b / max(rec_b, 1), 2),
                "local_o1_kib": round(local_o1 / 1024.0, 2),
            }
        )
    return rows


def format_markdown_table(rows: list[BenchRow]) -> str:
    header = (
        "| Model | Mode | Prompt | Decode | TTFT (ms) | Decode (tok/s) | "
        "Peak KV (MiB) | KV (B/tok) | TPM (tok/s/GiB) |\n"
        "|---|---|---:|---:|---:|---:|---:|---:|---:|"
    )
    lines = [header]
    for r in rows:
        lines.append(
            f"| {r.model_name} | {r.mode} | {r.prompt_len} | {r.decode_len} | "
            f"{r.ttft_ms:.2f} | {r.decode_tok_per_s:.1f} | {r.peak_kv_mib:.4f} | "
            f"{r.kv_bytes_per_token:.1f} | {r.tpm_tok_s_per_gib:.1f} |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="RACGEN vs Vanilla Transformer Benchmark")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--prompt-lens", type=int, nargs="+", default=[128, 512, 1024])
    parser.add_argument("--decode-len", type=int, default=64)
    parser.add_argument("--chunk-sizes", type=int, nargs="+", default=[4, 4])
    parser.add_argument("--json-out", type=str, default=None)
    args = parser.parse_args()

    device = torch.device(args.device)
    stock_cfg = TransformerBlockConfig(
        hidden_size=128,
        intermediate_size=256,
        num_layers=8,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=8192,
    )
    vanilla = VanillaCausalLM(vocab_size=512, block_cfg=stock_cfg).to(device)
    racgen, _ = convert_from_toy_transformer(
        vanilla, ConversionSpec(chunk_sizes=tuple(args.chunk_sizes))
    )
    racgen = racgen.to(device)

    rows: list[BenchRow] = []
    for plen in args.prompt_lens:
        prompt = torch.randint(0, 512, (1, plen), device=device)
        rows.append(benchmark_vanilla(vanilla, prompt, args.decode_len, name="Vanilla-8L"))
        rows.append(
            benchmark_racgen(racgen, prompt, args.decode_len, mode="hiergen", name="RACGEN-HierGen")
        )
        rows.append(
            benchmark_racgen(racgen, prompt, args.decode_len, mode="racgen", name="Racgen recursive generation")
        )

    print(format_markdown_table(rows))
    if args.json_out:
        Path(args.json_out).write_text(
            json.dumps([asdict(r) for r in rows], indent=2), encoding="utf-8"
        )


if __name__ == "__main__":
    main()
