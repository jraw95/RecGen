"""Paired evaluation of a reloaded grounded L1/B4 RecGen checkpoint (CPU or GPU)."""
import argparse
import hashlib
import html
import json
import math
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

os.environ["TOKENIZERS_PARALLELISM"] = "false"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from recgen.bench import BenchRow, format_markdown_table
from recgen.config import RecGenConfig
from recgen.distill import MemoryWatchdog
from recgen.eval_harness import bootstrap_paired_excess_nll, compute_target_alignment_sha256
from recgen.layers import RMSNorm
from recgen.model import RecGenModel

PROMPTS = [
    "Explain in simple terms how photosynthesis converts sunlight into energy in plants:\n",
    "A bookstore sells notebooks for $4 each and pens for $1.50 each. Maya buys 5 notebooks and 4 pens and pays with a $50 bill. Step by step, how much change does she get?\n",
    "Write a clean Python function `is_palindrome(text: str) -> bool` that ignores spaces, punctuation, and case, with two example assertions:\n```python\n",
    "The lighthouse keeper noticed the foghorn had stopped just before midnight. Climbing the iron spiral stairs with a brass lantern, he opened the heavy door and saw",
    "List three major causes of the Industrial Revolution in Britain and briefly explain each one:\n1.",
]
WIKI = Path("data/wikitext-2-raw/wiki.test.raw")


def load_checkpoint(path, stock):
    if path.is_dir():
        path = next((path / n for n in ("model_bf16.pt", "model.pt", "recgen_bf16.pt", "best_weights.pt")
                     if (path / n).is_file()), path / "recgen_bf16.pt")
    payload = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    if isinstance(payload, dict) and "model_state_dict" in payload:
        weights = payload["model_state_dict"]
    elif isinstance(payload, dict) and "model" in payload and isinstance(payload["model"], dict):
        weights = payload["model"]
    else:
        weights = payload
    config_path = next((d / "recgen_config.json" for d in [path.parent, path.parent.parent]
                        if (d / "recgen_config.json").exists()), None)
    if "recgen_config" in payload or config_path:
        cfg = (RecGenConfig.from_dict(payload["recgen_config"]) if "recgen_config" in payload
               else RecGenConfig.load_json(config_path))
        if cfg.backbone_mode != "native":
            raise ValueError(f"eval_qwen3_06b.py only supports native backbone_mode, got {cfg.backbone_mode!r}")
        model = RecGenModel(cfg)
    else:
        # The trainer can save a bare best_weights.pt before its first configured export.
        from recgen.convert import ConversionSpec, convert_from_hf_causal_lm
        from recgen.config import LoRAConfig
        layers = {key.split(".")[3] for key in weights if key.startswith("decoders.0.layers.")}
        early_layers = {key.split(".")[2] for key in weights if key.startswith("early_token_decoder.layers.")}
        overlap_w = int(weights["start_overlap_embed"].shape[0]) if "start_overlap_embed" in weights else 0
        adapters = [(key, value) for key, value in weights.items() if key.endswith(".lora_a")]
        has_swiglu = "dec_token_adapter.gate_proj.weight" in weights
        swiglu_dim = int(weights["dec_token_adapter.gate_proj.weight"].shape[0]) if has_swiglu else None
        total_dec = len(layers) + len(early_layers)
        spec = ConversionSpec(chunk_sizes=(4,), converter_prefix_lengths=(2,),
                              decoder_layers=(total_dec,),
                              encoder_layers=(stock.config.num_hidden_layers - total_dec,),
                              grounded_l1_recgen=True,
                              token_adapter_type="swiglu_residual" if has_swiglu else "linear",
                              token_adapter_hidden_dim=swiglu_dim,
                              decoder_overlap_tokens=overlap_w,
                              early_token_layers=len(early_layers),
                              lora=LoRAConfig(
                                  enabled=bool(adapters), rank=adapters[0][1].shape[0] if adapters else 0,
                                  alpha=64., target_modules=tuple(sorted({key.split(".")[-2]
                                                                        for key, _ in adapters}))))
        model, _ = convert_from_hf_causal_lm(stock, spec)
        cfg = model.config
    if tuple(cfg.chunk_sizes) != (4,) or not cfg.grounded_l1_recgen:
        raise ValueError("This evaluation requires grounded L1 with block size 4.")
    if "decoders.0.norm.weight" in weights:
        model.decoders[0].norm = RMSNorm(cfg.decoder_embed_dim, eps=cfg.rms_norm_eps)
    if any(".lora_a" in name for name in weights) and not any(
            name.endswith(".lora_a") for name, _ in model.named_parameters()):
        model.encoders[-1].inject_lora(cfg.lora, freeze_base=True)
    model.load_state_dict(weights, strict=True)
    model.merge_lora()
    return model.bfloat16().eval()


def parity(model, ids, device):
    original = ids[:16][None].to(device)
    changed = original.clone()
    changed[0, 7] = (changed[0, 7] + 1) % model.config.vocab_size
    logits = {}
    for mode in ("hiergen", "recgen"):
        logits[mode] = [model.score_stepwise(x, prefix_len=4, mode=mode)[0].float()
                        for x in (original, changed)]
    hier, rec = logits.values()
    # Returned index 4 is the prediction for absolute target 8.
    dh, dr = (pair[1][:, 4] - pair[0][:, 4] for pair in (hier, rec))
    diff = max((a-b).abs().max().item() for a, b in zip(hier, rec))
    shift = dh.abs().max().item()
    shift_error = (dh-dr).abs().max().item()
    return dict(max_abs_diff=diff, changed_index=7, target_index=8, hier_shift=shift,
                rec_shift=dr.abs().max().item(), shift_max_abs_diff=shift_error,
                passed=diff < 1e-3 and shift > 0 and shift_error < 1e-3)


def score(model, ids, mode, device):
    windows = ids.reshape(-1, 512)
    sums = []
    offset_sum = torch.zeros(4, dtype=torch.float64)
    for window in windows:
        x = window.unsqueeze(0).to(device)
        if mode == "stock":
            logits = model(input_ids=x, use_cache=False).logits[:, 31:-1]
        elif mode == "hiergen":
            logits = model(x, return_states=False).logits[:, 32:]
        else:
            logits = model.score_stepwise(x, prefix_len=32, mode="recgen")[0]
        losses = F.cross_entropy(logits[0].float(), x[0, 32:], reduction="none")
        per_offset = losses.double().reshape(-1, 4).sum(dim=0).cpu()
        sums.append(per_offset.sum().item())
        offset_sum += per_offset
        del logits
    count = len(windows) * 480
    mean = sum(sums) / count
    corpus_sha = hashlib.sha256(ids.numpy().astype("<i4").tobytes()).hexdigest()
    window_starts = [i * 512 for i in range(len(windows))]
    target_intervals = [[i * 512 + 32, (i + 1) * 512] for i in range(len(windows))]
    align_sha = compute_target_alignment_sha256(
        corpus_sha256=corpus_sha,
        input_shape=[1, int(ids.numel())],
        window_size=512,
        prefix_tokens=32,
        target_intervals=target_intervals,
    )
    return dict(window_nlls=sums, window_counts=[480]*len(windows), token_count=count,
                input_shape=[1, int(ids.numel())], window_size=512, prefix_tokens=32,
                window_starts=window_starts, target_intervals=target_intervals,
                corpus_sha256=corpus_sha, target_alignment_sha256=align_sha,
                total_nll=sum(sums), mean_nll=mean, ppl=math.exp(mean),
                offset_ppl={f"off{i}": math.exp(v/(count//4)) for i, v in enumerate(offset_sum.tolist())})


def repetition_metrics(token_ids: list[int], stop_ids: set[int]) -> dict[str, float | int | bool]:
    """Compute greedy repetition diagnostics (astra6 Exp #5): repeated 4-gram fraction & >=3x adjacent phrase loops."""
    trimmed = [t for t in token_ids if t not in stop_ids]
    n = len(trimmed)
    terminated_eos = bool(token_ids and token_ids[-1] in stop_ids)
    if n < 4:
        return dict(length=n, rep4_frac=0.0, has_adjacent_loop_3x=False, terminated_eos=terminated_eos)
    ngrams = [tuple(trimmed[i : i + 4]) for i in range(n - 3)]
    rep4_frac = 1.0 - (len(set(ngrams)) / float(len(ngrams)))
    has_loop = False
    for p in range(1, min(17, n // 3 + 1)):
        for i in range(0, n - 3 * p + 1):
            phrase = trimmed[i : i + p]
            if trimmed[i + p : i + 2 * p] == phrase and trimmed[i + 2 * p : i + 3 * p] == phrase:
                has_loop = True
                break
        if has_loop:
            break
    return dict(
        length=n,
        rep4_frac=round(rep4_frac, 4),
        has_adjacent_loop_3x=has_loop,
        terminated_eos=terminated_eos,
    )


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def generate(model, prompt, mode, limit, stop_ids, device):
    """Time until first available output and total generation, including cache construction."""
    prompt = prompt.to(device)
    tokens = []
    _sync(device)
    start = time.perf_counter()
    first = None
    peak = 0
    if mode == "stock":
        cache = None
        # Bound prefilling workspace even for the 64K extrapolation.
        for chunk in prompt.split(512, dim=1):
            out = model(input_ids=chunk, past_key_values=cache, use_cache=True, logits_to_keep=1)
            cache = out.past_key_values
        logits = out.logits
    else:
        state = model.prefill(prompt, mode="recgen")
    while len(tokens) < limit:
        if mode == "stock":
            if tokens:
                out = model(input_ids=token, past_key_values=cache, logits_to_keep=1, use_cache=True)
                cache = out.past_key_values
                logits = out.logits
            token = logits[:, -1].argmax(dim=-1, keepdim=True)
            block = [token.item()]
        else:
            trailing = state.trailing_tokens.shape[1]
            block = model.decode_meta_block_recgen(state, temperature=0.0)[0][0, trailing:].tolist()
        if first is None:
            _sync(device)
            first = time.perf_counter()
            first_count = min(len(block), limit)
        for t in block[:limit-len(tokens)]:
            tokens.append(t)
            if t in stop_ids:
                break
        if tokens[-1] in stop_ids:
            break
    _sync(device)
    end = time.perf_counter()
    if mode == "stock":
        peak = sum(t.numel()*t.element_size() for layer in cache.layers for t in (layer.keys, layer.values))
    else:
        peak = getattr(state.kv_cache, "peak_simultaneous_bytes", state.kv_cache.peak_total_kv_bytes())
        if callable(peak):
            peak = peak()
    decode_s = end-first
    return dict(ids=tokens, ttft_ms=1000*(first-start), tok_s=len(tokens)/(end-start),
                decode_tok_s=max(0, len(tokens)-first_count)/max(decode_s, 1e-12),
                decode_ms=decode_s*1000, peak_kv_bytes=peak)


def markdown(report):
    g = report["parity"]
    lines = ["# Paired Qwen3-0.6B evaluation", "", f"Checkpoint: `{report['checkpoint']}`",
             "", f"Grounded parity and G1 fork passed: **{g['passed']}**. Maximum logit difference "
             f"{g['max_abs_diff']:.6g}. Changing token 7 shifted token 8 logits by "
             f"{g['hier_shift']:.6g} (HierGen) and {g['rec_shift']:.6g} (RecGen), "
             f"with maximum shift difference {g['shift_max_abs_diff']:.6g}."]
    for name, modes in report["paired"].items():
        lines.extend(["", f"## {name}", "", f"{len(modes['stock']['window_counts'])} paired 512-token windows, "
                      "32-token prefix. Intervals use paired window bootstrap resampling.",
                      "", "| Model | NLL (nats/token) | PPL | Excess NLL [95% CI] | off0 | off1 | off2 | off3 |",
                      "|---|---:|---:|---:|---:|---:|---:|---:|"])
        for mode, r in modes.items():
            b = r["paired_bootstrap"]
            lines.append(f"| {mode} | {r['mean_nll']:.4f} | {r['ppl']:.3f} | {b['excess_nll']:.4f} "
                         f"[{b['ci95_low']:.4f}, {b['ci95_high']:.4f}] | " +
                         " | ".join(f"{p:.2f}" for p in r["offset_ppl"].values()) + " |")
    for s in report["samples"]:
        lines += ["", f"<h3>Prompt</h3><pre>{html.escape(s['prompt'])}</pre>", "",
                  "<table><tr><th>Stock Qwen3</th><th>RecGen Grounded RecGen</th></tr><tr>"]
        for mode in ("stock", "recgen"):
            v = s[mode]
            lines.append(f"<td>{v['ttft_ms']:.1f} ms TTFT, {v['tok_s']:.2f} tok/s overall"
                         f"<pre>{html.escape(v['text'])}</pre></td>")
        lines += ["</tr></table>"]
    if report["speed"]:
        lines += ["", f"## {report.get('device', 'cpu').upper()} speed", "", "64K exceeds the stock model's configured context length. "
                  "That row measures speed under RoPE extrapolation.", "",
                  format_markdown_table([BenchRow(**v) for v in report["speed"]])]
    return "\n".join(lines) + "\n"


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt-dir", required=True, type=Path)
    parser.add_argument("--model-dir", type=Path, default="models/Qwen3-0.6B")
    parser.add_argument("--corpus-dir", type=Path, default=ROOT / "data/corpus_qwen3_24m_512")
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--wiki-test", type=Path, default=WIKI)
    parser.add_argument("--windows", type=int, default=128, choices=range(1, 129), metavar="1..128")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--with-speed-bench", action="store_true")
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(2)
        torch.set_num_interop_threads(1)
    guard = MemoryWatchdog(min_start_ram_gib=8, min_runtime_ram_gib=4)
    guard.check(phase="start")
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    meta = json.loads((args.corpus_dir / "corpus_meta.json").read_text())
    raw = (args.corpus_dir / "eval_c4_test.int32").read_bytes()
    if hashlib.sha256(raw).hexdigest() != meta["splits"]["test"]["sha256"]:
        raise ValueError("C4 test file hash differs from corpus metadata")
    if hashlib.sha256((args.model_dir/"tokenizer.json").read_bytes()).hexdigest() != meta["tokenizer_sha256"]:
        raise ValueError("Tokenizer differs from corpus tokenizer")
    n = args.windows*512
    c4 = torch.from_numpy(np.frombuffer(raw, dtype="<i4").astype(np.int64))
    wiki = torch.tensor(tokenizer.encode(args.wiki_test.read_text(), add_special_tokens=False))
    if min(len(c4), len(wiki)) < n:
        raise ValueError("Insufficient tokens for requested paired windows")
    stock = AutoModelForCausalLM.from_pretrained(args.model_dir, dtype=torch.bfloat16,
                                                 local_files_only=True, attn_implementation="sdpa").to(device).eval()
    recgen = load_checkpoint(args.ckpt_dir, stock).to(device)
    report = dict(checkpoint=str(args.ckpt_dir.resolve()), model=str(args.model_dir.resolve()),
                  device=args.device, parity=parity(recgen, c4, device), paired={}, samples=[], speed=[])
    for name, ids in (("WikiText-2 test", wiki[:n]), ("C4 test", c4[:n])):
        modes = {}
        for mode in ("stock", "hiergen", "recgen"):
            item = score(stock if mode == "stock" else recgen, ids, mode, device)
            modes[mode] = item
            item["paired_bootstrap"] = bootstrap_paired_excess_nll(item, modes["stock"])
        report["paired"][name] = modes
    stop = stock.generation_config.eos_token_id
    stop_ids = set(stop if isinstance(stop, list) else [stop])
    for prompt in PROMPTS:
        ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).input_ids
        sample = dict(prompt=prompt)
        for mode, model in (("stock", stock), ("recgen", recgen)):
            result = generate(model, ids, mode, 160, stop_ids, device)
            result["text"] = tokenizer.decode(result["ids"], skip_special_tokens=False,
                                              clean_up_tokenization_spaces=False)
            result["repetition"] = repetition_metrics(result["ids"], stop_ids)
            sample[mode] = result
        report["samples"].append(sample)
    if args.with_speed_bench:
        # Warm up kernels before timing
        _ = generate(stock, c4[:256][None], "stock", 8, set(), device)
        _ = generate(recgen, c4[:256][None], "recgen", 8, set(), device)
        for size in (2048, 16384, 32768, 65536):
            for mode, model in (("stock", stock), ("recgen", recgen)):
                # Reserve headroom for cached keys/values, reallocation and attention workspace.
                cfg = stock.config
                kv_bytes = (size + 64) * 2 * cfg.num_hidden_layers * cfg.num_key_value_heads * cfg.head_dim * 2
                estimate = kv_bytes if mode == "stock" else kv_bytes / 4
                available = guard.check()["available_gib"]
                if available < 5 + 1.25 * estimate / 2**30:
                    raise MemoryError(f"Insufficient RAM headroom for {mode} at {size} tokens")
                r = generate(model, c4[:size][None], mode, 64, set(), device)
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                peak = r["peak_kv_bytes"]
                report["speed"].append(asdict(BenchRow(mode, mode, size, 64, r["ttft_ms"],
                    r["decode_ms"], r["decode_tok_s"], peak, peak/2**20, peak/(size+64),
                    r["decode_tok_s"]/(peak/2**30))))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "eval_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False)+"\n")
    (args.out_dir / "eval_report.md").write_text(markdown(report))
    if not report["parity"]["passed"]:
        raise SystemExit("Grounded parity/fork test failed; see report.")


if __name__ == "__main__":
    main()
