# RecGen

A big thanks to Neon and Astra6.2

RecGen converts pretrained causal Transformers into hierarchical autoregressive generators. It is an independent PyTorch implementation based on research by Ichikawa et al. Start with the [interactive architecture diagram](docs/recgen_flow.html), the [design notes](DESIGN.md), or the [reference paper by Ichikawa et al.](https://arxiv.org/abs/2512.20687).

## How it works

The converter transplants Transformer layers into a hierarchy that processes chunks at different resolutions. HierGen runs the hierarchy during generation. RecGen uses recursive representations to reduce encoder work. In the grounded single-level variant (`L=1`), each completed block feeds its realized token embeddings back into the coarse encoder so that the next block can depend on the actual tokens emitted.

Distillation matches student and teacher states at causal chunk boundaries. Directional matching aligns representations, while RMS gain calibration addresses their scale. Tiled linear cross-entropy and knowledge distillation compute the vocabulary projection over small groups of positions. An optional offline top-k teacher cache stores the leading probabilities and remaining probability mass for training without a resident teacher.

The paired evaluation harness scores models on identical continuations and estimates uncertainty in excess negative log-likelihood. Fork tests probe whether changing generated tokens affects subsequent predictions.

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
