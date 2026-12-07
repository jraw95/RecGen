# RecGen

A big thanks to Neon and Astra6.2

RecGen converts pretrained causal Transformers into hierarchical autoregressive generators. It is an independent PyTorch implementation based on research by Ichikawa et al. Start with the [interactive architecture diagram](docs/recgen_flow.html), the [design notes](DESIGN.md), or the [reference paper by Ichikawa et al.](https://arxiv.org/abs/2512.20687).

## How it works

The converter transplants Transformer layers into a hierarchy that processes chunks at different resolutions. HierGen runs the hierarchy during generation. RecGen uses recursive representations to reduce encoder work. In the grounded single-level variant (`L=1`), each completed block feeds its realized token embeddings back into the coarse encoder so that the next block can depend on the actual tokens emitted.

Distillation matches student and teacher states at causal chunk boundaries. Directional matching aligns representations, while RMS gain calibration addresses their scale. Tiled linear cross-entropy and knowledge distillation compute the vocabulary projection over small groups of positions. An optional offline top-k teacher cache stores the leading probabilities and remaining probability mass for training without a resident teacher.

The paired evaluation harness scores models on identical continuations and estimates uncertainty in excess negative log-likelihood. Fork tests probe whether changing generated tokens affects subsequent predictions.

## Recent Architecture & Runtime Advances

- **Flattened in-block offset slope (`off3/off0` `1.47× → 1.06×`):** Combining 1-token decoder overlap (`decoder_overlap_tokens=1`), early-2 token contextualization (`early_token_layers=2`), a SwiGLU residual `TokenEmbeddingAdapter`, and Multi-Tap encoder prefix extraction (`encoder_tap_layers` + `MultiTapContextConverter`, `R=4`) eliminates the late-offset quality drop across 4-token blocks while preserving strict causality and exact parallel/streaming parity.
- **Hybrid Sliding-Window + Global KV (`2G+18SW`, `W=32`):** Mixed full-attention and sliding-window coarse encoder layers (`sliding_window`, `global_layer_indices`) with O(W) `LayerKVCache` exact RoPE and chunked 512-block prefill deliver `35.7×–55.0×` KV compression and `26.4×` Peak-VRAM kTPM (`DE_2048_256_B32`) on NVIDIA L4 (`scripts/bench_pareto.py`).
- **Lossless In-Block Speculative Decoding (`MTP-3`, `KL = 0.0`):** `RecGenMTPDrafter` paired with exact Leviathan rejection sampling (`decode_meta_block_recgen_mtp`) accelerates in-block decoding with zero distribution drift, supported by tiled `compute_mtp_losses` and EAGLE-style post-hoc self-distillation (`scripts/train_mtp_posthoc.py`).
- **Colab training & Needle-in-a-Haystack evaluation:** End-to-end training, checkpoint evaluation, and long-context Needle-in-a-Haystack scripts live under `scripts/colab/` (`train_qwen3_colab.py`, `eval_ckpt_colab.py`, `eval_needle.py`), alongside greedy loop diagnostics (`scripts/eval_repetition_loops.py`) and research notes ([`docs/research/astra6_architecture_quality.md`](docs/research/astra6_architecture_quality.md)).

## Quickstart

From the repository root, install the package in a Python 3.10+ environment and run the synthetic CPU tests. These exercise conversion, distillation, causality and cache equivalence without downloading a checkpoint.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[hf]'
ROCR_VISIBLE_DEVICES="" HIP_VISIBLE_DEVICES="" CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 python -m unittest discover -s tests -q
```

For pretrained conversion, inspect the available options with `python scripts/run_r9700_poc.py --help`. The Qwen3-0.6B scripts expect a local model directory under `models/Qwen3-0.6B`. WikiText scripts use the raw train and test splits under `data/wikitext-2-raw/`. **Model weights, checkpoints and datasets are excluded.** Supply them separately for training or pretrained evaluation.

## Live visualizer

Run `RECGEN_VIZ_HOST=localhost python viz/server.py` and open <http://localhost:8775>. The dashboard reads training logs and benchmark results under `runs/`. The Architecture view works before any runs exist.
