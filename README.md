<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/recgen-banner-dark.svg">
  <img src="assets/recgen-banner-light.svg" width="100%" alt="RecGen · Hierarchical generation in PyTorch · Four tokens per coarse step">
</picture>

<p align="center">
  <a href="https://github.com/jraw95/RecGen/actions/workflows/ci.yml"><img alt="CPU tests" src="https://github.com/jraw95/RecGen/actions/workflows/ci.yml/badge.svg"></a>
  <a href="pyproject.toml"><img alt="Python 3.10+" src="https://img.shields.io/badge/Python-3.10%2B-395fc7?style=flat-square"></a>
  <a href="LICENSE"><img alt="MIT license" src="https://img.shields.io/badge/License-MIT-00796a?style=flat-square"></a>
  <a href="https://arxiv.org/abs/2512.20687"><img alt="Inspiration, arXiv 2512.20687" src="https://img.shields.io/badge/arXiv-2512.20687-476074?style=flat-square"></a>
</p>

**RecGen** distills a pretrained Transformer into a model that reads four committed tokens at a time and generates each new block with a small local decoder. The coarse encoder runs at one quarter of the token rate. Its key–value (KV) cache stays on the GPU.

On Qwen3-0.6B at a 64K prompt, the hybrid model cut KV memory from **7,182 to 130.5 MiB** and time to first token from **15.90 to 0.94 seconds** on an A100. Compression costs quality. WikiText-2 perplexity rose from 25.50 to 33.30, and the model missed all 25 random passkeys.

[Quickstart](#quickstart) · [Architecture](#architecture) · [Quality](#quality) · [Inference](#inference) · [Limitations](#limitations) · [Social card](assets/recgen-social-card.png)

## Quickstart

Use Python 3.10 or newer. After installation, the CPU example needs no model or dataset downloads.

```bash
git clone https://github.com/jraw95/RecGen.git
cd RecGen
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[hf]'
python scripts/colab/train_qwen3_colab.py --dry-run-toy --output-dir runs/toy
```

The example builds a tiny random teacher, trains for four steps and writes a config, metrics and BF16 weights to `runs/toy`.

<details>
<summary>Run the CPU suite and explore the architecture locally</summary>

```bash
ROCR_VISIBLE_DEVICES="" HIP_VISIBLE_DEVICES="" CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 \
  PYTHONPATH=src python -m unittest discover -s tests -q
RECGEN_VIZ_HOST=localhost python viz/server.py
```

Open [the visualizer](http://localhost:8775) and select Architecture. The diagram works without training runs.

</details>

<details>
<summary>Train a hybrid model, attach MTP-3 and compare decoding modes</summary>

This GPU example uses the E2 architecture. Supply Qwen3-0.6B access and a tokenized int32 corpus with 2,048 tokens per row. The published E2 run also used a warm start, a specific corpus mix and on-policy training. Weights and data are excluded from this repository.

```bash
python scripts/colab/train_qwen3_colab.py \
  --model-id Qwen/Qwen3-0.6B --local-corpus-file data/train_2048.int32 \
  --num-local-dec-layers 10 --early-token-layers 2 --decoder-overlap-tokens 1 \
  --converter-prefix-len 4 --token-adapter-type swiglu_residual \
  --encoder-tap-layers 8,17 --encoder-sliding-window 32 --encoder-global-layers 8,17 \
  --total-steps 2500 --batch-size 32 --seq-len 512 --stage2-seq-len 2048

python scripts/train_mtp_posthoc.py \
  --base-ckpt runs/colab_qwen3/best_nonembed_bf16.pt \
  --model-dir Qwen/Qwen3-0.6B --corpus-file data/train_2048.int32 \
  --output-dir runs/colab_qwen3/mtp3 --total-steps 1200

for mode in none boundary_mtp3; do
  python scripts/bench_pareto.py --model-dir Qwen/Qwen3-0.6B \
    --ckpt-dir runs/colab_qwen3/mtp3 --pack-projections \
    --mtp-strategy "$mode" --suite all --out-json "runs/pareto_$mode.json"
done
```

</details>

## Architecture

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/recgen-architecture-dark.svg">
  <img src="assets/recgen-architecture-light.svg" width="100%" alt="Grounded L=1. The 18-layer coarse encoder supplies four prefix vectors. Two early layers and a SwiGLU adapter feed eight local layers. Verified tokens return to the chunker.">
</picture>

**Long-range context.** The 18-layer encoder sees one vector per completed block. Sixteen layers attend over 32 blocks each. Global layers 8 and 17 supply the multi-tap converter with context for four prefix vectors.

**Within a block.** Two early layers process the previous block’s last token and the current history. A residual SwiGLU adapter connects them to eight deep layers. The local span resets every block and is bounded by `R + w + C = 4 + 1 + 4 = 9` positions.

**Optional speculation.** A frozen RecGen model verifies three draft positions. Exact rejection sampling preserves its target distribution (theoretical KL = 0.0). The final E2 greedy check recorded zero mismatched tokens across 512 tokens and eight prompts, including three prompts with BF16 ties. This guarantee applies to speculation relative to RecGen. Distillation still changes the teacher distribution.

[Design notes](DESIGN.md) · [Model](src/recgen/model.py) · [Cache](src/recgen/cache.py) · [Tiled distillation loss](src/recgen/tiled_loss.py) · [Post-hoc training](scripts/train_mtp_posthoc.py)

## Quality

![Paired perplexity and WikiText-2 block position scores. The last-to-first ratio falls from 1.45× to 0.99×.](assets/quality_and_offset_progression.png)

| Run | Architecture | Training tokens | WT-2 PPL ↓ | C4 PPL ↓ | WT-2 off3 / off0 |
|---|---|---:|---:|---:|---:|
| Stock | Qwen3-0.6B teacher | — | 25.50 | 33.13 | 0.92× |
| B1 | 20/8, linear, no overlap | 18.95M | 39.40 | 71.45 | 1.45× |
| E1 | 18/(2+8), full attention, multi-tap | 45.06M | 35.13 | 55.64 | 1.15× |
| **E2** | **18/(2+8), hybrid attention** | **90.1M** | **33.30** | **51.78** | **0.99×** |

Each evaluation pairs the student and teacher on 64 held-out windows per dataset. Stock shows the E2 reference. Windows, training budgets and recipes differ across runs, so these results cannot isolate the effect of hybrid attention.

The table follows the campaign’s parallel HierGen evaluation. The raw E2 scores were 33.300898 and 51.784595. The incremental RecGen path scored **33.309 / 51.791**. The separate causal fork check measured a maximum difference of zero. On C4, E2’s final position still had slightly higher perplexity than its first (1.028×).

## Inference

![GPU KV compression grows from 36.5× to 55×. Single-stream MTP-3 gains range from 8.5% to 38.5% across the displayed decode workloads.](assets/pareto_speed_kv_mtp.png)

[Benchmark harness](scripts/bench_pareto.py) · Eager PyTorch BF16 · Packed RecGen projections · No CPU KV offload

**Single stream.** MTP-3 increased decode throughput by **14.2%–38.5%** on the 128 through 32K decode rows below. The gain narrowed to **8.5% at 64K**. At 128 input tokens on A100, speculation improved throughput but time to first token remained above stock (93.5 vs. 44.2 ms).

| GPU / model | Input → output | Stock tok/s | RecGen tok/s | MTP-3 tok/s | MTP gain | MTP vs. stock |
|---|---:|---:|---:|---:|---:|---:|
| A100 / E2 | 128 → 2,048 | 31.7 | 61.6 | 85.3 | +38.5% | 2.69× |
| A100 / E2 | 8K → 256 | 33.0 | 60.9 | 78.3 | +28.5% | 2.37× |
| A100 / E2 | 32K → 128 | 33.1 | 60.8 | 80.3 | +32.0% | 2.43× |
| A100 / E2 | 64K → 128 | 33.0 | 60.2 | 65.3 | +8.5% | 1.98× |
| R9700 / E1 | 128 → 2,048 | 62.7 | 127.2 | 145.2 | +14.2% | 2.32× |
| R9700 / E1 | 8K → 256 | 51.3 | 125.5 | 155.5 | +23.9% | 3.03× |

Stock comes from the matching MTP run. MTP gain compares unrounded rates with and without speculation. The KV panel uses B=1 prompts of 2K, 8K, 32K and 64K, with 128, 256, 128 and 128 generated tokens respectively. At 64K, total peak VRAM fell from **8.72 to 2.88 GiB**.

**Batched serving.** Plain RecGen was faster than MTP-3 on all three workloads below. Each generated 256 tokens per stream. Speedup and peak-memory efficiency use the stock measurement from the plain run.

| GPU / model | Input / batch | Stock tok/s | Plain tok/s | MTP-3 tok/s | Plain speedup | Peak GiB, stock → plain |
|---|---|---:|---:|---:|---:|---:|
| A100 / E2 | 2K / 32 | 966.8 | 1,928.6 | 1,695.7 | 1.99× | 9.13 → 3.53 |
| R9700 / E1 | 2K / 32 | 484.6 | 3,984.5 | 3,095.4 | 8.22× | 9.16 → 3.15 |
| R9700 / E1 | 8K / 8 | 125.0 | 1,014.1 | 905.3 | 8.11× | 8.78 → 3.05 |

At batch 32 on the R9700, throughput per GiB of peak VRAM (kTPM, measured in thousands of tokens/s/GiB) improved **23.9×**. The R9700 used full-attention E1 and the A100 used hybrid E2. These runs do not establish a hardware ranking.

## Limitations

- **Verbatim recall.** E2 recovered 0 of 25 random six-digit passkeys across 2K–32K prompts and five depths. Stock recovered 25 of 25. Cache savings alone say little about retrieval quality.
- **Repetition.** E2 looped on 13 of 30 greedy prompts, down from 23 of 30 for B1. Prose and names remained particularly difficult.
- **Scope.** These measurements cover Qwen3-0.6B and specific workloads. The headline figures combine separate experiments. No single run achieved every maximum.

## Origins and contributions

RecGen is an independent, MIT-licensed PyTorch implementation inspired by [Ichikawa et al.](https://arxiv.org/abs/2512.20687). It has no affiliation with or endorsement from Fujitsu Limited.

Related work merged into [PHOTON Rebuilt](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver) includes [teacher-KL calibration #13](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/13), [generalized PromptRecall #14](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/14) and [lossless in-block verification #15](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver/pull/15).

A big thanks to Neon and Astra6.2.
