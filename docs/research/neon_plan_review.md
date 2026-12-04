# Principal Architecture Review: Racgen Converter Synthesis & Master Plan

**Reviewer:** Principal ML & Systems Architect (Gemini 4 Neon)  
**Date:** 2026-12-04  
**Mode:** 100% CPU-only audit (zero GPU contact; active `runs/qwen3-1.7b-2x2-v2` run undisturbed).

---

## Executive Verdict (1-Page PDF Drop-In Summary)


The `Qwen3-1.7B` `(4,4)` PoC proved that Racgen's systems thesis is real—delivering **493.2 tok/s (`25.9×` decode)** and **`415.2×` KV-normalized throughput** at 32K context on our R9700—but our four-agent technical audit uncovered **three structural blockers** that make immediate cloud scaling to `Qwen4-35B-A3B` a guaranteed waste of money:

1. **The fast generation path is mathematically blind to its own output.** Pure $L=2$ Racgen (`src/racgen/model.py`) computes the next top-level state *before* sampling tokens, so two continuations that diverge completely still share the exact same coarse memory trajectory. Worse, the reported `479.2` PPL (vs. `19.24` stock; `+3.215` nats/tok excess) was measured in teacher-forced *HierGen*, while the `493 tok/s` speed was measured in ungrounded *Racgen*.
2. **The `Qwen4-35B-A3B` cloud blueprint has four fatal architecture and memory errors.** The real Hugging Face checkpoint is **`105.84 GiB`** (not `70 GiB`) due to ~20B n-gram (`ple`) weights and a 2B MTP block. Passing learned chunk vectors without `ple_input_ids` triggers upstream `reverse_embedding()`, which requests **~242.5 GiB of booleans** and OOMs instantly. Additionally, `HFHybridBackboneWrapper` currently installs **zero LoRA adapters**, uses the wrong KV cache API, and untiled `2×4096` FP32 loss buffers consume **`30.3 GiB`** (not `12 GiB`). Finally, wrapping all 10 QSA layers yields **`16×`** KV compression (`1.25 GiB` at 1M), not `20×` (`1.00 GiB`), plus **`60 MiB`** of $B$-invariant FP32 recurrent state.

### Hard Go / No-Go Decision Matrix

| Gate | Requirement to Pass | Current Status | Verdict |
|---|---|---|---|
| **G1. Grounded Racgen Parity** | Fork test passes (realized tokens change next-block logits); paired HierGen **and** forced Racgen evaluated on identical ≥100K-token WikiText-2 + C4 splits. | Pure $L=2$ Racgen is 100% blind to emitted tokens; no post-train Racgen PPL exists. | **NO-GO** |
| **G2. Dense Quality (`Qwen3-1.7B`)** | Upper 95% bootstrap excess NLL `≤ 0.14 nats` (`≤ +15%` PPL, `≤ 22.1`) for $B=4$ *(or `≤ 0.22 nats` / `+25%` ceiling for $B=16$)* on both domains and both modes. | `479.2` HierGen PPL (`+3.215` nats excess) on v1 `(4,4)`; v2 `(2,2)` running (still ungrounded). | **NO-GO** |
| **G3. Local Hybrid Proof (`Qwen3.5-4B`)** | Hybrid wrapper fixed (native cache, real LoRA gradients, frozen-teacher invariance); meets G2 quality AND retains `≥ 2×` Racgen tok/s + `≥ 4×` total state savings at 32K. | Hybrid wrapper has 0 LoRA adapters, wrong cache type, and random locals. | **NO-GO** |
| **G4. CPU `Qwen4-35B-A3B` Contract** | Tiny-config CPU tests pass for causal PLE pooling (no `reverse_embedding`), DeltaNet clock scaling, tiled linear CE/KD, delta-only save/resume, and exact `105.84 GiB` placement manifest. | Unimplemented; current wrapper OOMs on PLE and overflows single-H200 VRAM. | **NO-GO** |

---

## 1. Cross-Report Fact & Conflict Audit

### 1.1 High-Confidence Convergent Findings (Reinforced Across Reports)

| Finding | Confirmed By | Verified Evidence & Impact |
|---|---|---|
| **Pure $L=2$ Racgen trajectory blindness** | Astra 1 (§2), Astra 2 (§1) | In `src/racgen/model.py`, $s' = F(s, C_2(z))$ consumes predicted bottlenecks $z$ computed *before* token sampling. By induction, coarse state $s$ never sees a single realized continuation token. Furthermore, Stage 3 detached rollout builds mixed inputs under `no_grad`, starving any naive feedback projector of gradients unless differentiated through a short unroll. |
| **Apples-to-oranges baseline reporting** | Astra 1 (§1), Astra 3 (§1), Astra 4 (§1) | `summary.json` pairs HierGen PPL (`479.21`) with Racgen speed (`493.22 tok/s` over only 4 aligned meta-blocks / 64 tokens, excluding TTFT and transport). Also, `448.31 MiB` reported 64K Racgen peak KV includes `128 MiB` from the 2-layer $F^{(1)}$ prefill high-water mark (analytical retained Racgen KV is `320.31 MiB`). |
| **Single-level `(4,)` is the cleanest $B=4$ competitor** | Astra 1 (§2–3), Astra 2 (§1C, §3) | At $B=4$, `(4,)` has **identical global KV** to `(2,2)` (`20,480 B/tok` on Qwen3; `0.625 GiB` @ 128K on Qwen4), eliminates **all 4/6 missing within-block causal pairs** (0 hidden siblings), deletes $G^{(2)}$ latent rounds completely, and only trades 2 vs. 4 local token rounds. |
| **Four silent bugs block `HFHybridBackboneWrapper`** | Astra 2 (§2), Astra 4 (§2) | (1) Missing `ple_input_ids` triggers `reverse_embedding()` (`~242.5 GiB` bool broadcast OOM at 512 coarse steps); (2) `StackKVCache` breaks hybrid recurrent/conv/QSA state; (3) `apply_freeze_and_lora` only targets `CausalTransformerStack` → **0 LoRA adapters** installed; (4) Aliasing the teacher's inner module risks freezing adapters or flipping teacher into `.train()` mode. |
| **Blueprint math corrections** | Astra 2 (§3), Astra 4 (§2–3) | Wrapping all 10 QSA layers gives **`16×`** KV reduction at $B=16$ (`1.25 GiB` @ 1M), not `20×` (`1.00 GiB`), plus `60 MiB` $B$-invariant FP32 GDN state + `1.41–1.88 MiB` conv history + `80 MiB/B` (at 128K) QSA index keys. Each $c=4$ linear chunker is `16.78M` params (not `33.6M`). Naive `2×4096` FP32 CE+KL allocates **`30.305 GiB`** (not `12 GiB`). |
| **Silent code bugs hurting R9700 speed & quality today** | Astra 1 (§4), Astra 3 (§2), Astra 4 (§1) | (1) `get_cos_sin` resets cached length to `0` on overflow (>2048 coarse steps = 32K tokens), rebuilding trig tables every block; (2) Hidden KD compares student *pre-final-norm* to HF teacher *post-final-norm*; (3) Stage 3 calls `.item()` inside the block loop (up to 126 syncs/seq at 512, 2048 at 8K) and reads 40 loss scalars per 8-accum step. |

### 1.2 Cross-Report Tensions & Architectural Resolutions

1. **Offline Teacher Caching (Astra 4) vs. Shared-Weight Aliasing & On-Policy Rollouts (Astra 1 & 2):**
   - *Resolution:* **Split strategy by environment.** Use offline top-64 + tail caching **locally on R9700** (where 10+ ablations reuse the same 5M–30M token shard, amortizing one prepass 10× and freeing `3.205 GiB` of separate Qwen3 teacher weights). On **single-pass cloud runs** (or on-policy sampled Racgen rollouts), keep the **shared frozen trunk with adapter toggle + tiled linear CE/KD** instead of paying for a massive static cache.

2. **Serving Optimizations (Astra 3) vs. Unsettled Architecture (Astra 1 & 2):**
   - *Tension:* Astra 3 designs HIP graph capture, quantized heads, continuous batching, and GGML/vLLM ports around the current ungrounded `(4,4)` graph (`6.986 GB/block` weight roofline, `436.6 MB/tok`). If quality forces a switch to grounded `(4,)` or `(2,2)`, $F^{(2)}$ runs 4× more frequently per token, KV is 4× larger, `(4,)` removes $G^{(2)}$ entirely, and grounding inserts a post-sample residual update before $F^{(2)}$.
   - *Resolution:* Ship **only architecture-agnostic systems wins now** (LoRA merge, fixed RoPE prebuild, static KV buffers, tokens-only greedy path). Freeze all graph-capture, head-quantization, and GGML/vLLM work until the quality-winning geometry is locked.

3. **Quality Gate Realism (`≤ 15%` PPL Delta vs. Paper's From-Scratch `(4,4)` Result):**
   - *Resolution:* Keep **`≤ 0.14 nats` (`+15%` PPL)** as the hard gate for **`B=4` (`(4,)` / `(2,2)`)**—our primary quality-first target—and define a separate **`≤ 0.22 nats` (`+25%` PPL)** ceiling for aggressive **`B=16` (`(4,4)`)** *if and only if* long-context retrieval passes. Do not blindly expect `(4,4)` distillation to beat Fujitsu's 134B from-scratch `(4,4)` gap.

4. **Confounded `v2` Run (`runs/qwen3-1.7b-2x2-v2`):**
   - *Fact:* `v2` simultaneously changed geometry (`4×4 → 2×2`), token adapter, terminal decoder norm removal, LoRA rank (`16 → 32`), corpus, and Stage 3 rollout—and **still lacks token-grounded Racgen**. Treat `v2` purely as the **new starting checkpoint/baseline**, never as causal proof for any single component.

5. **RoPE Stride vs. DeltaNet Step Size on `Qwen4-35B-A3B`:**
   - *Synthesis:* Astra 1 (§4) flags that coarse indices `g` compress RoPE phase angles by $B\times$ vs. physical token endpoints `gB+B-1`. Astra 2 (§2) proves that Gated DeltaNet's decay $\log\alpha$ stretches half-life by $B\times$ *and* collapses $B$ distinct rank-1 erase/write updates into one—making $B=16$ especially punishing for DeltaNet write capacity and 4-tap causal conv spacing (`48` tokens wide). Both knobs (`RoPE stride` and `A_log`/`dt_bias` scaling) are independent and must be ablated at **$B=4$ first** before ever attempting $B=16$ on a hybrid SSM backbone.

---

## 2. Master Improvement Backlog — Top 10 Ranked Experiments


| Rank | Experiment & Exact Scope | Expected Impact & Pass Criterion | Effort / GPU Cost |
|---:|---|---|---|
| **1** | **Paired Eval Harness + Racgen Fork Test + 3 Free Bug Fixes.** Score Stock, HierGen, and forced/sampled Racgen on identical document IDs, token positions, and ≥100K tokens across WikiText-2 + C4 validation. Run the Racgen fork test (two differing blocks after identical prefill). Fix: (a) hidden KD pre-norm vs. post-norm mismatch, (b) `get_cos_sin` cache-reset bug past 32K, (c) Stage-3 `.item()` and 40×/step scalar syncs. | Establishes ground-truth Racgen PPL (currently blind), proves $L=2$ trajectory bug on v2, removes free numerical/sync drag. | Low / ~15 min GPU |
| **2** | **Token-Grounded Racgen Transition.** Pool committed chunk token embeddings $u_i = \sum_{j=1}^c w_j E(y_{ij})$ with $w_j = \frac{2j}{c(c+1)}$, add low-rank residual $z'_i = z_i + \gamma U V\,\text{RMSNorm}(u_i)$ (rank 64, 262K params, small nonzero init) before $C_2 \to F^{(2)}$. Train with a 1–2 block differentiable replay (replacing detached-only Stage 3) + detached HierGen bottleneck supervision. | **Mandatory architectural fix.** Fork test must show nonzero next-block logit shift favoring the true branch; eliminates long-horizon Racgen blindness at negligible cost (`1M MACs/block`, same KV). | Medium / ~35–40 min screen (400 steps) |
| **3** | **Causal Layer-21 Boundary Matching + Residual Gain Calibration + T=1 KD Sweep.** First run the 5-min *teacher-injection diagnostic* (inject scaled teacher post-layer-21 state into frozen student local decoder). Then train $F^{(2)}[g]$ (pre-shift) against detached teacher layer-21 residual at $(g+1)B-1$, add learnable scalar/diagonal boundary gains to repair RMSNorm amplitude reset, and compare `CE=1.0 + T=1 forward KL=0.5` vs. current `T=2` recipe. | High likelihood of largest single NLL drop (`≥ 0.1–0.3+ nats` screen threshold) if encoder/bridge interface is the main bottleneck; zero inference overhead (gains fold into linear maps). | Low–Med / ~20–40 min per arm |
| **4** | **Matched $B=4$ Geometry Showdown: Grounded `L=1 (4,)` vs. Grounded `L=2 (2,2)`.** Hold top depth (20 layers), global KV (`20,480 B/tok`), seed, and data constant. For `(4,)`, feed $h_j + \gamma E(y_j)$ into $C_1$ so the terminal emitted token is preserved, and remove $G^{(2)}$ completely. | Decisive architecture fork. `(4,)` restores all 6/6 within-block causal edges and removes $G^{(2)}$ latency, trading 4 vs. 2 local token rounds. Retain `(4,)` if it beats `(2,2)` by `≥ 0.10 nats` at acceptable tok/s. | Medium / ~40 min per arm (400 steps) |


| Rank | Experiment & Exact Scope | Expected Impact & Pass Criterion | Effort / GPU Cost |
|---:|---|---|---|
| **5** | **3–5× Local Training Throughput Stack.** Pre-tokenize deduplicated EOS-packed `int32` memmap shards with persistent resume cursor. Cache top-64 teacher IDs + FP16 log-probs + FP32 tail mass (`388 B/tok`; frees `3.205 GiB` teacher VRAM). Build recomputing tiled linear CE + bucket KD (`tile=32`; cuts FP32 logit array from `296 MiB → 18.5 MiB` locally and `7.58 GiB → 30 MiB` on Qwen4). Raise microbatch (`1×8 → 4×2`) and add per-module LR groups (`3e-4` bridges, `1e-4` LoRA, `3e-5` transplanted locals). | Target **3–5× input tok/s** (`670 → 2,000–3,350 tok/s`) on R9700 with sparse-vs-dense excess NLL `≤ 0.02 nats`. Unlocks multi-10M-token local scaling runs in hours instead of days. | Medium–High / ~2–4 hrs dev + 1 hr verify |
| **6** | **Empirical Scaling Curve (1.6M → 5M → 16M → 33M Tokens) + 512→2K→8K Curriculum.** Run the Tier-1 winner on unique C4/code/chat tokens (`60% @ 512`, `30% @ 2K`, `10% @ 8K`) with fixed schedule in cumulative tokens. Fit $L(N) = L_\infty + a N^{-\beta}$ across ≥4 checkpoints. *Conditional side-ablations only if diagnostics trigger:* physical-stride RoPE (`gB+B-1`), matched 4-layer $G^{(1)}$ `[0,1,26,27]`, or $w=1$ two-wave overlap if testing `(4,4)`. | Answers the core scientific question: does our conversion asymptotically cross **G2 (`≤ 0.14 nats` / `+15%` PPL)** in both HierGen and grounded Racgen? | Low (once #5 lands) / ~3–8 hrs GPU |
| **7** | **Architecture-Agnostic Inference Stack on R9700.** Merge coarse LoRA weights in FP32 offline; preallocate static 5-slot local KV and growable/static top KV buffers (eliminating `1.34 GB/block` `torch.cat` copies at 128K + redundant GQA expansion); ship a tokens-only greedy decode path (no full logits concat, no per-request `empty_cache`, non-blocking SSE lock). | Realizes true single-stream speed/memory envelope up to 128K context (`~1.2–1.5×` over current eager Racgen, `~29–32` theoretical 128K sessions fit on R9700) without locking into premature kernels. | Medium (3–5 days) / ~30 min bench |

### Tier 3: Pre-RunPod Hard Gates & `Qwen4-35B-A3B` Scaling

| Rank | Experiment & Exact Scope | Expected Impact & Pass Criterion | Effort / Cost |
|---:|---|---|---|

---

## 3. What NOT to Waste Time On Right Now

1. **DO NOT provision RunPod (`H200` or `8× H100`) now.** Current code OOMs immediately on `Qwen4` PLE (`242.5 GiB` bool broadcast), overflows H200 VRAM (`105.84 GiB` weights + `30.3 GiB` untiled loss), trains 0 coarse LoRA parameters, and uses an ungrounded Racgen loop.
2. **DO NOT port to `llama.cpp`/GGML or build a custom `vLLM` worker/scheduler (3–8 weeks).** Premature while chunk geometry (`(4,)` vs. `(2,2)` vs. `(4,4)`), grounding residuals, and layer splits are still changing.
3. **DO NOT spend time on HIP graph capture, custom Triton/HIP kernels, or W4/FP8/AWQ head quantization yet.** Wait until the architecture freezes. On Qwen3-1.7B, the BF16 head is only 35.6% of block traffic (`3.89 ms` peak bandwidth vs. `32.44 ms` measured block time), so head-only quantization yields at most `1.22×–1.34×` theoretical roofline while adding calibration risk.
4. **DO NOT unfreeze the 311M tied `embed_tokens`/`lm_head` matrix or Qwen4's 256 MoE experts.** Unfreezing the Qwen3 vocab matrix alone adds `4.64 GiB` of FP32 optimizer state and risks corrupting teacher vocabulary geometry; adapt the residual stream and router first.
5. **DO NOT build speculative decoding (`DFlash2` / `MTP` over Racgen) or periodic bounded refresh (`W=1, K=8`) yet.** Speculative drafting over a high-PPL/ungrounded target just accelerates bad text, and periodic refresh is only a secondary drift-stabilizer *after* continuous token grounding works.
6. **DO NOT chase low-ROI quality gimmicks:** multi-token lookahead heads (`t+1` aux head cannot pass realized sibling tokens), reverse-KL/JSD loss sweeps (weak gradients for separated distributions), Perceiver multi-slot chunkers, or `R₁=8` converters (`+25.18M` params still rank-bounded by $D$).
8. **DO NOT start `Qwen4-35B-A3B` at `(4,4)` ($B=16$).** Validate hybrid DeltaNet/QSA/MoE conversion at **$B=4$** first to avoid catastrophic DeltaNet rank-1 write collapse and 48-token conv tap distortion.
