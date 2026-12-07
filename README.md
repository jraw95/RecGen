# RecGen

A big thanks to Neon and Astra6.2

RecGen converts pretrained causal Transformers into hierarchical autoregressive generators. It is an independent PyTorch implementation based on research by Ichikawa et al. Start with the [interactive architecture diagram](docs/recgen_flow.html), the [design notes](DESIGN.md), or the [reference paper by Ichikawa et al.](https://arxiv.org/abs/2512.20687).

## How it works

The converter transplants Transformer layers into a hierarchy that processes chunks at different resolutions. HierGen runs the hierarchy during generation. RecGen uses recursive representations to reduce encoder work. In the grounded single-level variant (`L=1`), each completed block feeds its realized token embeddings back into the coarse encoder so that the next block can depend on the actual tokens emitted.

Distillation matches student and teacher states at causal chunk boundaries. Directional matching aligns representations, while RMS gain calibration addresses their scale. Tiled linear cross-entropy and knowledge distillation compute the vocabulary projection over small groups of positions. An optional offline top-k teacher cache stores the leading probabilities and remaining probability mass for training without a resident teacher.

The paired evaluation harness scores models on identical continuations and estimates uncertainty in excess negative log-likelihood. Fork tests probe whether changing generated tokens affects subsequent predictions.

## Recent Architecture & Runtime Advances

- **Flattened in-block offset slope (`off3/off0` `1.47× → 0.99×`):** Combining 1-token decoder overlap (`decoder_overlap_tokens=1`), early-2 token contextualization (`early_token_layers=2`), a SwiGLU residual `TokenEmbeddingAdapter`, and Multi-Tap encoder prefix extraction (`encoder_tap_layers=(8,17)` + `MultiTapContextConverter`, `R=4`) eliminates the late-offset quality drop across 4-token blocks while preserving strict causality and exact parallel/streaming parity (`0.0` drift).
- **Converged Hybrid Sliding-Window + Global KV (`2G+16SW`, `W=32`):** Mixed full-attention and sliding-window coarse encoder layers (`sliding_window=32`, `global_layer_indices=(8,17)`) with O(W) `LayerKVCache` exact RoPE and chunked 512-block prefill achieve **`36.5×–55.0×` KV compression** (`130.5 MiB` vs `7,182 MiB` @ 64K) and **`16.9×` faster TTFT @ 64K** (`941 ms` vs `15.9 s` on A100) while reaching our best converged paired quality on `Qwen3-0.6B` (**WT-2 `33.30`** vs Stock `25.50`, `off3=32.37 < off0=32.75`; **C4 `51.79`** vs Stock `33.13`).
- **Lossless In-Block Speculative Decoding (`MTP-3`, `KL = 0.0`):** `RecGenMTPDrafter` paired with exact Leviathan rejection sampling (`decode_meta_block_recgen_mtp`) accelerates single-stream (`B=1`) decoding by **+14% to +38.5%** losslessly on top of RecGen (`85.3 tok/s` = `2.69×` Stock on A100, `155.5 tok/s` = `3.03×` Stock @ 8K on R9700), while standard batched RecGen reaches **`3,985 tok/s` (`8.22×` Stock, `23.9×` Peak-VRAM kTPM)** at `DE_2048_256_B32`. Includes tiled `compute_mtp_losses` and EAGLE-style post-hoc self-distillation (`scripts/train_mtp_posthoc.py`, with reduced-precision ULP-tie verification).
- **Training, Pareto & Needle evaluation:** End-to-end training, checkpoint evaluation, and long-context Needle-in-a-Haystack scripts live under `scripts/colab/` (`train_qwen3_colab.py`, `eval_ckpt_colab.py`, `eval_needle.py`), alongside unified Pareto benchmarking (`scripts/bench_pareto.py`), greedy loop diagnostics (`scripts/eval_repetition_loops.py`), and research notes ([`docs/research/astra6_architecture_quality.md`](docs/research/astra6_architecture_quality.md)).

### Measured Benchmarks (`Qwen3-0.6B`, Grounded `L=1`, `18/(2+8)` + `w=1` + Multi-Tap `R=4`)

| Run / Config | Paired WT-2 Test (`off0/1/2/3`) | Paired C4 Test | Parity & Fork | Key Speed & KV Pareto (`bench_pareto.py`, BF16) |
|---|---:|---:|---|---|
| **Stock `Qwen3-0.6B`** | `25.50` (`25.7/27.1/25.6/23.7`) | `33.13` | — | `1.00×` baseline (`7,182 MiB` KV @ 64K) |
| **E1 Full-Attn `18/(2+8)` + `MTP-3`** (`45M` tok) | `35.13` (`33.2/32.6/36.9/38.2`) | `55.64` | PASS (`0.0`, shift `10.74`) | R9700: `B=1 @ 8K` **`155.5 tok/s` (`3.03×`)** w/ `boundary_mtp3`; `B=32 @ 2K` **`3,985 tok/s` (`8.22×`, `23.9×` kTPM)** |
| **E2 Hybrid `2G+16SW W=32` + `MTP-3`** (`90M` tok) | **`33.30`** (`32.7/34.5/33.7/32.4`) | **`51.79`** | PASS (`0.0`, shift `11.65`) | A100: **`55.0×` KV** (`130.5 MiB` @ 64K, `2.88 GiB` VRAM, **`16.9×` TTFT**); `B=1` **`+28.6%–38.5%`** lossless `MTP-3` speedup (**`131.5×` KV TPM** @ 32K) |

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
