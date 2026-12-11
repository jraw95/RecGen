#!/usr/bin/env python3
"""Colab GPU driver: run paired WT-2/C4 eval + 30-prompt greedy loop eval on a RecGen checkpoint.

Restores frozen `enc_embed.weight`, `dec_embed.weight`, and `lm_head.weight` from the HF teacher
automatically if the uploaded checkpoint was stripped to save upload bandwidth.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def restore_and_load_recgen(ckpt_path: Path, config_path: Path, stock: torch.nn.Module):
    from recgen.config import RecGenConfig
    from recgen.layers import RMSNorm
    from recgen.model import RecGenModel

    cfg = RecGenConfig.load_json(config_path)
    model = RecGenModel(cfg)
    weights = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if isinstance(weights, dict) and "model_state_dict" in weights:
        weights = weights["model_state_dict"]
    elif isinstance(weights, dict) and "model" in weights and isinstance(weights["model"], dict):
        weights = weights["model"]

    # Restore frozen teacher embeddings/head if stripped before upload
    emb_w = stock.model.embed_tokens.weight.detach().to(dtype=torch.bfloat16, device="cpu")
    head_w = stock.lm_head.weight.detach().to(dtype=torch.bfloat16, device="cpu")
    if "enc_embed.weight" not in weights:
        weights["enc_embed.weight"] = emb_w
    if "dec_embed.weight" not in weights:
        weights["dec_embed.weight"] = emb_w
    if "lm_head.weight" not in weights:
        weights["lm_head.weight"] = head_w

    if "decoders.0.norm.weight" in weights:
        model.decoders[0].norm = RMSNorm(cfg.decoder_embed_dim, eps=cfg.rms_norm_eps)
    if any(".lora_a" in name for name in weights) and not any(
        name.endswith(".lora_a") for name, _ in model.named_parameters()
    ):
        model.encoders[-1].inject_lora(cfg.lora, freeze_base=True)

    model.load_state_dict(weights, strict=True)
    model.merge_lora()
    return model.bfloat16().eval()


@torch.inference_mode()
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--repo-root", type=Path, default=Path("/content/recgen"))
    p.add_argument("--model-id", type=str, default="Qwen/Qwen3-0.6B")
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--wiki-test", type=Path, required=True)
    p.add_argument("--c4-test", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--windows", type=int, default=64)
    p.add_argument("--max-new-tokens", type=int, default=160)
    args = p.parse_args()

    sys.path.insert(0, str(args.repo_root / "src"))
    sys.path.insert(0, str(args.repo_root / "scripts"))

    from eval_qwen3_06b import PROMPTS, generate, markdown, parity, repetition_metrics
    from eval_repetition_loops import STRATIFIED_PROMPTS
    from recgen.eval_harness import bootstrap_paired_excess_nll, compute_target_alignment_sha256
    import math
    import torch.nn.functional as F

    def score_batched(model, ids, mode, device, batch_size=16):
        windows = ids.reshape(-1, 512)
        sums = []
        offset_sum = torch.zeros(4, dtype=torch.float64)
        for start in range(0, len(windows), batch_size):
            batch = windows[start : start + batch_size].to(device)
            if mode == "stock":
                logits = model(input_ids=batch, use_cache=False).logits[:, 31:-1]
            elif mode == "hiergen":
                logits = model(batch, return_states=False).logits[:, 32:]
            else:
                logits = model.score_stepwise(batch, prefix_len=32, mode="recgen")[0]
            # Per-window exact CE loss matching eval_qwen3_06b.score
            bsz = batch.shape[0]
            losses = F.cross_entropy(
                logits.float().reshape(-1, logits.shape[-1]),
                batch[:, 32:].reshape(-1),
                reduction="none",
            ).view(bsz, 480)
            for row_loss in losses:
                per_offset = row_loss.double().reshape(-1, 4).sum(dim=0).cpu()
                sums.append(per_offset.sum().item())
                offset_sum += per_offset
            del logits, losses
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
        return dict(
            window_nlls=sums,
            window_counts=[480] * len(windows),
            token_count=count,
            input_shape=[1, int(ids.numel())],
            window_size=512,
            prefix_tokens=32,
            window_starts=window_starts,
            target_intervals=target_intervals,
            corpus_sha256=corpus_sha,
            target_alignment_sha256=align_sha,
            total_nll=sum(sums),
            mean_nll=mean,
            ppl=math.exp(mean),
            offset_ppl={f"off{i}": math.exp(v / (count // 4)) for i, v in enumerate(offset_sum.tolist())},
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    print(f"[eval] device={device} ({gpu_name}), torch={torch.__version__}", flush=True)

    t0 = time.perf_counter()
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            args.model_id,
            use_fast=("nanbeige" not in args.model_id.lower()),
            trust_remote_code=True,
        )
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(args.model_id, use_fast=False, trust_remote_code=True)
    stock = AutoModelForCausalLM.from_pretrained(
        args.model_id, torch_dtype=torch.bfloat16, attn_implementation="sdpa", trust_remote_code=True
    ).to(device).eval()
    recgen = restore_and_load_recgen(args.ckpt, args.config, stock).to(device)
    print(f"[eval] loaded models in {time.perf_counter() - t0:.1f}s", flush=True)

    n = args.windows * 512
    c4_raw = args.c4_test.read_bytes()
    c4 = torch.from_numpy(np.frombuffer(c4_raw, dtype="<i4").astype(np.int64))
    wiki = torch.tensor(tokenizer.encode(args.wiki_test.read_text(), add_special_tokens=False))
    assert min(len(c4), len(wiki)) >= n, f"Need {n} tokens, got wiki={len(wiki)}, c4={len(c4)}"

    par = parity(recgen, c4, device)
    print(f"[eval] parity={par}", flush=True)

    report = dict(
        checkpoint=str(args.ckpt),
        model=args.model_id,
        device=f"{device} ({gpu_name})",
        parity=par,
        paired={},
        samples=[],
        speed=[],
    )
    for name, ids in (("WikiText-2 test", wiki[:n]), ("C4 test", c4[:n])):
        modes = {}
        for mode in ("stock", "hiergen", "recgen"):
            item = score_batched(stock if mode == "stock" else recgen, ids, mode, device, batch_size=16)
            modes[mode] = item
            item["paired_bootstrap"] = bootstrap_paired_excess_nll(item, modes["stock"])
            print(
                f"[eval] {name} {mode}: ppl={item['ppl']:.3f} nll={item['mean_nll']:.4f} "
                f"excess={item['paired_bootstrap']['excess_nll']:.4f} "
                f"offsets={item['offset_ppl']}",
                flush=True,
            )
        report["paired"][name] = modes

    stop = stock.generation_config.eos_token_id
    stop_ids = set(stop if isinstance(stop, list) else [stop])
    if tokenizer.eos_token_id is not None:
        stop_ids.add(int(tokenizer.eos_token_id))

    for prompt in PROMPTS:
        ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).input_ids
        sample = dict(prompt=prompt)
        for mode, mdl in (("stock", stock), ("recgen", recgen)):
            res = generate(mdl, ids, mode, args.max_new_tokens, stop_ids, device)
            res["text"] = tokenizer.decode(res["ids"], skip_special_tokens=False, clean_up_tokenization_spaces=False)
            res["repetition"] = repetition_metrics(res["ids"], stop_ids)
            sample[mode] = res
        report["samples"].append(sample)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "eval_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    (args.out_dir / "eval_report.md").write_text(markdown(report))

    # 30-prompt stratified greedy loop benchmark
    rows = []
    for idx, (cat, prompt) in enumerate(STRATIFIED_PROMPTS):
        ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).input_ids
        item = {"idx": idx, "category": cat, "prompt": prompt}
        for label, mode, mdl in (("stock", "stock", stock), ("candidate", "recgen", recgen)):
            res = generate(mdl, ids, mode, args.max_new_tokens, stop_ids, device)
            rep = repetition_metrics(res["ids"], stop_ids)
            text = tokenizer.decode(res["ids"], skip_special_tokens=False, clean_up_tokenization_spaces=False)
            item[label] = {**rep, "text": text}
        rows.append(item)

    summary = {}
    for label in ("stock", "candidate"):
        recs = [r[label] for r in rows]
        by_cat = {}
        for cat in sorted({r["category"] for r in rows}):
            c_recs = [r[label] for r in rows if r["category"] == cat]
            by_cat[cat] = {
                "n": len(c_recs),
                "loop_rate": sum(1 for x in c_recs if x["has_adjacent_loop_3x"]) / len(c_recs),
                "mean_rep4": sum(x["rep4_frac"] for x in c_recs) / len(c_recs),
                "eos_rate": sum(1 for x in c_recs if x["terminated_eos"]) / len(c_recs),
            }
        summary[label] = {
            "n": len(recs),
            "loop_count": sum(1 for x in recs if x["has_adjacent_loop_3x"]),
            "loop_rate": sum(1 for x in recs if x["has_adjacent_loop_3x"]) / len(recs),
            "mean_rep4": sum(x["rep4_frac"] for x in recs) / len(recs),
            "eos_rate": sum(1 for x in recs if x["terminated_eos"]) / len(recs),
            "mean_len": sum(x["length"] for x in recs) / len(recs),
            "by_category": by_cat,
        }

    loop_report = {
        "ckpt": str(args.ckpt),
        "max_new_tokens": args.max_new_tokens,
        "summary": summary,
        "prompts": rows,
    }
    (args.out_dir / "repetition_loops_30.json").write_text(json.dumps(loop_report, indent=2, ensure_ascii=False) + "\n")
    print("[eval] 30-prompt loop summary:", json.dumps(summary, indent=2), flush=True)
    if not par["passed"]:
        raise SystemExit("Parity/G1 fork test failed!")


if __name__ == "__main__":
    main()
