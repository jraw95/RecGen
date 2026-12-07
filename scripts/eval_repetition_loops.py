#!/usr/bin/env python3
"""Stratified 30-prompt greedy repetition loop benchmark: Stock vs Baseline RecGen vs New RecGen."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ["TOKENIZERS_PARALLELISM"] = "false"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from eval_qwen3_06b import generate, load_checkpoint, repetition_metrics
from recgen.distill import MemoryWatchdog

STRATIFIED_PROMPTS: list[tuple[str, str]] = [
    # 1. Prose / narrative (6)
    ("prose", "The lighthouse keeper noticed the foghorn had stopped just before midnight. Climbing the iron spiral stairs with a brass lantern, he opened the heavy door and saw"),
    ("prose", "The old lighthouse keeper opened the letter and"),
    ("prose", "Rain tapped steadily against the train window as Clara unfolded the faded map of the coastal railway. Three stations had been crossed out in red ink, and"),
    ("prose", "By the time the baker unlocked the front door at five in the morning, the scent of sourdough and cinnamon had already drifted down the narrow cobblestone street, where"),
    ("prose", "Dr. Alvarez stepped onto the observation deck of the telescope dome and checked the barometric reading. The clouds over the ridge were clearing faster than expected, so"),
    ("prose", "After three winters in the mountain cabin, Jonas knew every creak of the floorboards by heart. That was why the sudden silence outside the porch made him"),
    # 2. Factual / encyclopedic (6)
    ("factual", "Explain in simple terms how photosynthesis converts sunlight into energy in plants:\n"),
    ("factual", "List three major causes of the Industrial Revolution in Britain and briefly explain each one:\n1."),
    ("factual", "The capital of France is"),
    ("factual", "Briefly explain the difference between HTTP and HTTPS, including what TLS provides:\n"),
    ("factual", "How do tectonic plates cause earthquakes along fault lines? Explain clearly:\n"),
    ("factual", "Summarize the main role of mitochondria in eukaryotic cells in one short paragraph:\n"),
    # 3. Math / arithmetic (6)
    ("math", "A bookstore sells notebooks for $4 each and pens for $1.50 each. Maya buys 5 notebooks and 4 pens and pays with a $50 bill. Step by step, how much change does she get?\n"),
    ("math", "I have 12 apples and give away 5. I have"),
    ("math", "A train travels at 75 kilometers per hour for 2 hours and 20 minutes. How many kilometers does it travel in total? Show your steps:\n"),
    ("math", "Solve for x: 3x + 7 = 28. Step by step:\n"),
    ("math", "A rectangle has a length of 14 cm and a width of 9 cm. What are its perimeter and area?\n"),
    ("math", "If a jacket originally costs $80 and is discounted by 25%, what is the final sale price? Show the calculation:\n"),
    # 4. Python / code (6)
    ("code", "Write a clean Python function `is_palindrome(text: str) -> bool` that ignores spaces, punctuation, and case, with two example assertions:\n```python\n"),
    ("code", "Write a Python function `fibonacci(n: int) -> list[int]` that returns the first `n` Fibonacci numbers iteratively:\n```python\n"),
    ("code", "Write a Python function `merge_sorted(a: list[int], b: list[int]) -> list[int]` that merges two sorted lists in O(len(a) + len(b)) time:\n```python\n"),
    ("code", "Write a Python function `word_frequencies(text: str) -> dict[str, int]` that counts lowercase words:\n```python\n"),
    ("code", "Write a Python function `binary_search(nums: list[int], target: int) -> int` returning the index or -1:\n```python\n"),
    ("code", "Write a Python function `flatten(nested: list) -> list` that recursively flattens arbitrarily nested lists:\n```python\n"),
    # 5. Proper names / structured recall (6)
    ("names", "Name the four inner rocky planets of the Solar System in order from the Sun:\n1."),
    ("names", "Who wrote the novels Pride and Prejudice, Moby-Dick, and Crime and Punishment? List each author:\n- Pride and Prejudice:"),
    ("names", "Match each country to its capital city:\n- Japan: Tokyo\n- Germany: Berlin\n- Brazil:"),
    ("names", "List five programming languages created before the year 2000 and one primary use case for each:\n1."),
    ("names", "What are the chemical symbols for gold, iron, potassium, and sodium?\n- Gold:"),
    ("names", "Name three famous physicists from the 20th century and one discovery associated with each:\n1."),
]


@torch.inference_mode()
def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-dir", type=Path, default=Path("models/Qwen3-0.6B"))
    p.add_argument("--baseline-ckpt", type=Path, required=True)
    p.add_argument("--candidate-ckpt", type=Path, required=True)
    p.add_argument("--out-json", type=Path, required=True)
    p.add_argument("--max-new-tokens", type=int, default=160)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = p.parse_args()

    device = torch.device(args.device)
    guard = MemoryWatchdog()
    guard.check("start", device if device.type == "cuda" else None)

    tok = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    stock = AutoModelForCausalLM.from_pretrained(
        args.model_dir, dtype=torch.bfloat16, local_files_only=True, attn_implementation="sdpa"
    ).to(device).eval()
    stop = stock.generation_config.eos_token_id
    stop_ids = set(stop if isinstance(stop, list) else [stop])
    if tok.eos_token_id is not None:
        stop_ids.add(int(tok.eos_token_id))

    baseline = load_checkpoint(args.baseline_ckpt, stock).to(device)
    candidate = load_checkpoint(args.candidate_ckpt, stock).to(device)

    models = [
        ("stock", "stock", stock),
        ("baseline_20x8", "recgen", baseline),
        ("candidate_20x8", "recgen", candidate),
    ]

    rows = []
    for idx, (cat, prompt) in enumerate(STRATIFIED_PROMPTS):
        ids = tok(prompt, return_tensors="pt", add_special_tokens=False).input_ids
        item: dict = {"idx": idx, "category": cat, "prompt": prompt}
        for label, mode, mdl in models:
            res = generate(mdl, ids, mode, args.max_new_tokens, stop_ids, device)
            rep = repetition_metrics(res["ids"], stop_ids)
            text = tok.decode(res["ids"], skip_special_tokens=False, clean_up_tokenization_spaces=False)
            item[label] = {**rep, "text": text}
        rows.append(item)

    summary = {}
    for label, _, _ in models:
        recs = [r[label] for r in rows]
        n = len(recs)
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
            "n": n,
            "loop_count": sum(1 for x in recs if x["has_adjacent_loop_3x"]),
            "loop_rate": sum(1 for x in recs if x["has_adjacent_loop_3x"]) / n,
            "mean_rep4": sum(x["rep4_frac"] for x in recs) / n,
            "eos_rate": sum(1 for x in recs if x["terminated_eos"]) / n,
            "mean_len": sum(x["length"] for x in recs) / n,
            "by_category": by_cat,
        }

    report = {
        "baseline_ckpt": str(args.baseline_ckpt.resolve()),
        "candidate_ckpt": str(args.candidate_ckpt.resolve()),
        "max_new_tokens": args.max_new_tokens,
        "summary": summary,
        "prompts": rows,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
