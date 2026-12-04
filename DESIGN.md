# PHOTON Open Implementation & Transformer-to-PHOTON Converter — Architecture & Design Specification

**Reference paper:** Yuma Ichikawa, Naoya Takagi, Takumi Nakagawa, Yuzi Kanazawa, Akira Sakai (Fujitsu Limited / RIKEN AIP), *"PHOTON: Hierarchical Autoregressive Modeling for Lightspeed and Memory-Efficient Language Generation"*, [arXiv:2512.20687](https://arxiv.org/abs/2512.20687).

---

## 1. Paper Distillation & Exact Mathematical Specification

PHOTON (*Parallel Hierarchical Operation for Top-down Networks*) replaces a flat Transformer's horizontal token-by-token scanning over an ever-growing KV cache with **vertical multi-resolution context scanning** across an $L$-level hierarchy.

### 1.1 Hierarchy & Indexing Notation

- Vocabulary $\mathcal{V}$, token sequence $t_{1:T} \in \mathcal{V}^T$, base encoder token embeddings $X^{(0)} \in \mathbb{R}^{T \times D_0}$.
- Hierarchy depth $L \ge 1$ indexed by $l \in \{1, \dots, L\}$, with per-level chunk lengths $C_l \in \mathbb{N}_{\ge 1}$.
- Sequence lengths per level:
  $$M_0 = T, \qquad M_l = \frac{M_{l-1}}{C_l} = \frac{T}{C_{\le l}}, \qquad C_{\le l} \coloneqq \prod_{k=1}^{l} C_k$$
- **Meta-context (meta-block) size:** $B \coloneqq C_{\le L} = \prod_{k=1}^{L} C_k$.
  - Paper default: $L=2$, $(C_1, C_2) = (4, 4) \implies B = 16$.
  - Paper quality-oriented ablation: $L=2$, $(C_1, C_2) = (2, 2) \implies B = 4$.
- Chunk index partition for $g \in [M_l]$:
  $$I_g^{(l)} \coloneqq \{(g-1)C_l + i \mid i \in [C_l]\} \subseteq [M_{l-1}], \qquad X_{I_g^{(l)}}^{(l-1)} \in \mathbb{R}^{C_l \times D_{l-1}}$$
- Meta-block token index set for $g \in [M_L]$:
  $$J_g \coloneqq \{(g-1)B + 1, \dots, gB\} \subseteq [T]$$

### 1.2 Bottom-Up Hierarchical Encoder

For each level $l = 1, \dots, L$:
$$X^{(l)} = \mathcal{E}_\theta^{(l)}(X^{(l-1)}) \coloneqq \mathcal{F}_\theta^{(l)} \circ \mathcal{C}_\theta^{(l)}(X^{(l-1)})$$

1. **Context Chunker $\mathcal{C}_\theta^{(l)}$:** compresses each contiguous group of $C_l$ vectors $X_{I_g^{(l)}}^{(l-1)} \in \mathbb{R}^{C_l \times D_{l-1}}$ into a single vector $A_g^{(l)} \in \mathbb{R}^{D_l}$:
   - **`concat` mode** (paper $l=1$ when $D_0 = D_1 / C_1$, 0 params): reshape `(B_batch, M_l, C_l, D_{l-1}) -> (B_batch, M_l, C_l * D_{l-1})`.
   - **`linear` mode** (paper $l \ge 2$, and our converter default when $D_0 = D_1 = \dots = D_L = D$):
     $$\mathcal{C}_\theta^{(l)}(Z) = \mathrm{RMSNorm}_{D_l}\!\left(W_C^{(l)}\, \mathrm{RMSNorm}_{C_l D_{l-1}}(\mathrm{concat}(Z))\right)$$
     Exact parameter verification against Paper Tables 9–11 (`pp600M`, `pp900M`, `pp1.2B`):
     - 600M ($D=1664, C_2=4$): $4\cdot 1664^2 + 4\cdot 1664 + 1664 = 11{,}083{,}904$ (matches Table 9 verbatim).
     - 900M ($D=1792, C_2=4$): $4\cdot 1792^2 + 4\cdot 1792 + 1792 = 12{,}854{,}016$ (matches Table 10 verbatim).
     - 1.2B ($D=1920, C_2=4$): $4\cdot 1920^2 + 4\cdot 1920 + 1920 = 14{,}755{,}200$ (matches Table 11 verbatim).
2. **Causal Context Encoder $\mathcal{F}_\theta^{(l)}$:** standard causal LLaMA/Qwen-style Transformer stack (Pre-RMSNorm, RoPE, GQA/MHA, SwiGLU, final RMSNorm) applied to $A^{(l)} \in \mathbb{R}^{M_l \times D_l}$, yielding $X^{(l)} \in \mathbb{R}^{M_l \times D_l}$.
   - **Causality:** $X_g^{(l)}$ depends exclusively on $A_{1:g}^{(l)}$, i.e., tokens $t_{1 : g C_{\le l}}$.

### 1.3 Top-Down Hierarchical Decoder

Starting from the coarsest encoder stream $\widehat{X}^{(L)} \coloneqq X^{(L)}$, for $l = L, L-1, \dots, 1$:
$$\widehat{X}^{(l-1)} = \mathcal{D}_\theta^{(l)}(\widehat{X}^{(l)}) \coloneqq \mathcal{G}_\theta^{(l)} \circ \mathcal{U}_\theta^{(l)}(\widehat{X}^{(l)})$$

1. **Causal Right-Shift at the Top-Level Interface:**
   To prevent future token leakage across meta-block boundaries, meta-block $g \in \{1, \dots, M_L\}$ (spanning tokens $(g-1)B+1 \dots gB$) is conditioned strictly on the **previous** top-level state $X_{g-1}^{(L)}$, where $X_0^{(L)} \in \mathbb{R}^{D_L}$ is a learned start latent!
   - Thus for all $g \in [M_L]$, the conditioning vector $X_{g-1}^{(L)}$ depends **exclusively** on tokens $t_{1 : (g-1)B}$.
   - At lower decoder levels ($l < L$), each latent $\widehat{X}_q^{(l)}$ produced inside meta-block $g$ by $\mathcal{D}^{(l+1)}$ already depends exclusively on $X_{g-1}^{(L)}$ (tokens $\le (g-1)B$), so it directly conditions sub-chunk $q$ of level $(l-1)$ **in parallel across all $C_{l+1}$ sub-chunks** (matching Figure 2 / `fig/recursive_generation.pdf` and Algorithms 1–2 in the paper).

2. **Context Converter $\mathcal{U}_\theta^{(l)}$:**
   Expands each conditioning vector $z \in \mathbb{R}^{D_l}$ into $R_l$ prefix conditioning vectors $U^{(l)} \in \mathbb{R}^{R_l \times D_{l-1}}$ via a 1D projection (`Linear(D_l, R_l * D_{l-1}, bias=True)`, equivalent to `Conv1d` with `kernel_size=1`).
   - Exact parameter verification against Paper Tables 9–11:
     - 600M: $2 \cdot 1664^2 + 2 \cdot 1664 = 5{,}541{,}120 \implies R_l = 2$ (matches verbatim).
     - 900M: $2 \cdot 1792^2 + 2 \cdot 1792 = 6{,}426{,}112 \implies R_l = 2$ (matches verbatim).
     - 1.2B: $2 \cdot 1920^2 + 2 \cdot 1920 = 7{,}376{,}640 \implies R_l = 2$ (matches verbatim).

3. **Bounded Local Autoregressive Context Decoder $\mathcal{G}_\theta^{(l)}$:**
   Causal Transformer operating **independently and in parallel across chunks** with strictly bounded local attention span $W_l \le R_l + C_l - 1$:
   - **Latent levels ($l > 1$):** implements Paper Eq. (6) directly:
     $$\widehat{X}_{I_g^{(l)}, j}^{(l-1)} = \mathcal{G}_\theta^{(l)}\!\left(U_{g-1}^{(l)},\; \widehat{X}_{I_g^{(l)}, <j}^{(l-1)};\; \mathcal{M}_{R_l, j}^{(l-1)}\right), \quad j = 1, \dots, C_l$$
     - Step $j=1$: run $\mathcal{G}^{(l)}$ on prefix $U_{g-1}^{(l)} \in \mathbb{R}^{R_l \times D_{l-1}}$, cache local KV, take output at index $R_l - 1$ as $\widehat{X}_{I_g^{(l)}, 1}^{(l-1)}$.
     - Steps $j=2 \dots C_l$: single-step causal update feeding $\widehat{X}_{I_g^{(l)}, j-1}^{(l-1)}$ into the local KV cache, yielding $\widehat{X}_{I_g^{(l)}, j}^{(l-1)}$.
     - Because all $M_l$ chunks execute in parallel in batch dimension `(batch * M_l, ...)` and $C_l \in \{2, 4\}$ is tiny, this matches Eq. (6) **exactly** in both training and inference with **zero exposure bias** and **zero future leakage**.
   - **Token level ($l = 1$):** uses decoder token embedder $E_{\text{dec}} \in \mathbb{R}^{V \times D_0}$ (which inherits the pretrained LLM's `embed_tokens` in our converter!). For each chunk $q \in [M_1]$ covering tokens $t_{I_q^{(1)}} = (t_{(q-1)C_1+1}, \dots, t_{q C_1})$:
     - **Training / parallel scoring:** concatenate $\big[U_q^{(1)};\, E_{\text{dec}}(t_{(q-1)C_1+1}), \dots, E_{\text{dec}}(t_{q C_1 - 1})\big]$ of length $R_1 + C_1 - 1$, run $\mathcal{G}_\theta^{(1)}$ with a standard causal mask, and read positions $R_1 - 1, \dots, R_1 + C_1 - 2$ as $\widehat{X}_{I_q^{(1)}}^{(0)} \in \mathbb{R}^{C_1 \times D_0}$. Project via final RMSNorm + `lm_head` to logits predicting $t_{(q-1)C_1+1}, \dots, t_{q C_1}$.
     - **Inference (chunk-parallel):** given the $C_2$ level-1 latents $\widehat{X}_{I_g^{(2)}}^{(1)}$ for meta-block $g$, all $C_2$ chunks decode their $C_1$ tokens **in parallel** (`batch * C_2` streams) in just $C_1$ autoregressive local steps! Local KV caches are bounded to length $R_1 + C_1 - 1$ and **discarded immediately** at the end of the chunk.

### 1.4 Causality & Zero-Future-Leakage Invariant

Using 0-based token indexing $t_0, t_1, \dots, t_{T-1}$, our implementation aligns `logits[:, k]` to predict `input_ids[:, k]` given strictly `input_ids[:, :k]`:
- For token $k$ in meta-block $g = \lfloor k / B \rfloor$, sub-chunk $c = \lfloor (k \bmod B) / C_1 \rfloor$, local offset $j = k \bmod C_1$:
  - Its top-down prefix $U^{(1)}$ comes from $X_{g-1}^{(L)}$, which depends **only** on tokens $0 \dots gB - 1$ (strictly $< k$).
  - Its local decoder context contains only tokens $gB + c C_1 \dots gB + c C_1 + j - 1$ (strictly $< k$).
  - Therefore $\frac{\partial\,\mathrm{logits}[k]}{\partial\, X^{(0)}[s]} = 0$ for **all** $s \ge k$.
- Alignment with Hugging Face CausalLM teachers during distillation:
  - HF teacher `teacher_logits[:, k-1]` predicts `input_ids[:, k]` from `input_ids[:, :k]`.
  - PHOTON `photon_logits[:, k]` predicts `input_ids[:, k]` from `input_ids[:, :k]`.
  - Thus `photon_logits[:, 1:]` aligns **1:1** with `teacher_logits[:, :-1]` and `labels = input_ids[:, 1:]`!

### 1.5 Learning Objective & Recursive Generation (RecGen)

From Paper Eq. (8)–(9):
$$\mathcal{L}_{\text{PHOTON}} = \mathcal{L}_{\text{token}} + \alpha \mathcal{L}_{\text{rec}}, \qquad \mathcal{L}_{\text{rec}} = \sum_{l=1}^{L} \frac{1}{M_{l-1}} \sum_{i=1}^{M_{l-1}} \left(1 - \cos\!\left(\widehat{X}_i^{(l-1)},\, X_i^{(l-1)}\right)\right)$$
Paper ablation (Appendix B.1) shows $\alpha \approx 0.3$ maximizes downstream zero-shot accuracy while driving bottleneck mismatch $\|\widehat{X}^{(L-1)} - X^{(L-1)}\| \to 0$.

**Two Decoding Schedules (Paper Appendix A, Definitions 1–2 & Theorem 1):**

| Schedule | Retained Global KV after Prefill | Bottom-Up Re-Encoding? | Top-Level Update at Meta-Block $g+1$ | Global KV Size | Global KV Read Traffic |
|---|---|---|---|---|---|
| **HierGen** | $\mathrm{KV}^{(1)}, \dots, \mathrm{KV}^{(L)}$ | Yes (levels $1 \dots L-1$) | $A_{g+1}^{(L)} = \mathcal{C}^{(L)}(X_{I_{g+1}^{(L)}}^{(L-1)})$ | $\sum_{l=1}^{L} \mathcal{O}(T / C_{\le l})$ | $\sum_{l=1}^{L} \mathcal{O}((T / C_{\le l})^2)$ |
| **RecGen** | **$\mathrm{KV}^{(L)}$ ONLY** | **None (0 lower-encoder calls!)** | $\widehat{A}_{g+1}^{(L)} = \mathcal{C}^{(L)}(\widehat{X}_{I_{g+1}^{(L)}}^{(L-1)})$ | $\mathcal{O}(T / C_{\le L})$ | $\mathcal{O}((T / C_{\le L})^2)$ |

**Theorem 1 (Exactness):** Under deterministic streaming $\mathsf{STEP}_{\mathcal{F}^{(L)}}$ and bottleneck recursive consistency $\widehat{X}_{I_g^{(L)}}^{(L-1)} = X_{I_g^{(L)}}^{(L-1)}$, RecGen and HierGen produce identical top-level inputs $\widehat{A}_g^{(L)} = A_g^{(L)}$, identical caches $\mathrm{KV}_{\le g}^{(L)}$, and identical output distributions $p_\theta^{\text{Rec}} = p_\theta^{\text{Hier}}$.

### 1.6 Arbitrary Prompt-Length Handling ($P = G B + r$)

For real-world prompts whose length $P$ is not divisible by $B$:
1. Prefill the $G = \lfloor P / B \rfloor$ complete meta-blocks ($P_{\text{full}} = G B$ tokens) through $\mathcal{E}^{(1)} \dots \mathcal{E}^{(L)}$ to obtain $X_G^{(L)}$ and $\mathrm{KV}_{\le G}^{(L)}$ (if $G = 0$, $X_0^{(L)}$ is the learned start latent and $\mathrm{KV}^{(L)}$ is empty). In RecGen mode, immediately discard $\mathrm{KV}^{(1)} \dots \mathrm{KV}^{(L-1)}$.
2. For the $r = P \bmod B$ trailing prompt tokens:
   - Run top-down latent decoders $\mathcal{D}^{(L)} \dots \mathcal{D}^{(2)}$ on $X_G^{(L)}$ once to get the $C_2$ level-1 latents for meta-block $G+1$.
   - The first $\lfloor r / C_1 \rfloor$ sub-chunks are already fixed by the prompt.
   - In the active sub-chunk $c_{\text{cur}} = \lfloor r / C_1 \rfloor$, prefill $\mathcal{G}^{(1)}$ with its $r \bmod C_1$ known tokens, sample the remaining $C_1 - (r \bmod C_1)$ tokens, and decode remaining sub-chunks $c > c_{\text{cur}}$ in parallel.
   - Once all $B$ tokens of meta-block $G+1$ are complete, perform the RecGen (or HierGen) top-level update and continue generating full meta-blocks!

---

## 2. Exact Tensor Dimensions & KV-Cache Memory Math

For a causal Transformer layer with $H_{\text{kv}}$ KV heads, head dimension $d_h$, and BF16/FP16 precision ($2$ bytes/element), one cached token costs $2 \cdot H_{\text{kv}} \cdot d_h \cdot 2 = 4 H_{\text{kv}} d_h$ bytes per layer.

- **Stock Transformer global KV:** $4 \cdot N_{\text{attn}} \cdot H_{\text{kv}} \cdot d_h \cdot T$ bytes.
- **PHOTON RecGen global KV:** $4 \cdot N_{\text{enc},L}^{\text{attn}} \cdot H_{\text{kv}} \cdot d_h \cdot \lceil T / B \rceil$ bytes.
- **PHOTON RecGen local decoder KV (constant $O(1)$!):**
  $$\mathrm{KV}_{\text{local}} = \max_{l} \left[ 4 \cdot N_{\text{dec},l} \cdot H_{\text{kv}} \cdot d_h \cdot (R_l + C_l - 1) \cdot \text{parallel\_chunks}_l \right]$$
  For `Qwen3-1.7B` ($N_{\text{dec},1}=4, H_{\text{kv}}=8, d_h=128, R_1=2, C_1=4, C_2=4$): only **320 KiB** ($0.0003$ GiB), completely independent of $T$.

### Exact Global KV-Cache Comparison (BF16, batch size = 1)

| Model Configuration | Global KV (B/tok) | KV Reduction | 8K Context | 32K Context | 128K Context | 1M Context |
|---|---:|---:|---:|---:|---:|---:|
| Paper 1.2B Vanilla (`24L, 32 KVh, d=60`) | 184,320.0 | 1.0x | 1,440.00 MiB | 5,760.00 MiB | 22.500 GiB | 180.000 GiB |
| Paper 1.2B PHOTON `(2,2)` RecGen (`6L top, B=4`) | 11,520.0 | **16.0x** | 90.00 MiB | 360.00 MiB | 1.406 GiB | 11.250 GiB |
| Paper 1.2B PHOTON `(4,4)` RecGen (`6L top, B=16`) | 2,880.0 | **64.0x** | 22.50 MiB | 90.00 MiB | 0.352 GiB | 2.812 GiB |
| **Qwen3-1.7B Stock** (`28L, 8 KVh, d=128`) | 114,688.0 | 1.0x | 896.00 MiB | 3,584.00 MiB | 14.000 GiB | 112.000 GiB |
| **Qwen3-1.7B PHOTON `(2,2)` RecGen** (`20L top, B=4`) | 20,480.0 | **5.6x** | 160.00 MiB | 640.00 MiB | 2.500 GiB | 20.000 GiB |
| **Qwen3-1.7B PHOTON `(4,4)` RecGen** (`20L top, B=16`) | 5,120.0 | **22.4x** | 40.00 MiB | 160.00 MiB | 0.625 GiB | 5.000 GiB |
| **Qwen3.5-2B Stock** (`6 full-attn L, 2 KVh, d=256`)* | 12,288.0 | 1.0x | 96.00 MiB | 384.00 MiB | 1.500 GiB | 12.000 GiB |
| **Qwen3.5-2B PHOTON `(4,4)` RecGen** (`5 full-attn top, B=16`)* | 640.0 | **19.2x** | 5.00 MiB | 20.00 MiB | 0.078 GiB | 0.625 GiB |
| **Qwen4-35B-A3B Stock** (`10 full-attn L, 2 KVh, d=256`)* | 20,480.0 | 1.0x | 160.00 MiB | 640.00 MiB | 2.500 GiB | 20.000 GiB |
| **Qwen4-35B-A3B PHOTON `(4,4)` RecGen** (`8 full-attn top, B=16`)* | 1,024.0 | **20.0x** | 8.00 MiB | 32.00 MiB | 0.125 GiB | 1.000 GiB |

*\*Hybrid DeltaNet/recurrent models (`Qwen3.5`, `Qwen4-35B-A3B`) additionally hold a small constant $O(1)$ recurrent SSM state per linear-attention layer (~6–12 MiB total). Beyond the 19–20x full-attention KV reduction, PHOTON RecGen executes the heavy backbone (including all 3B active MoE experts in `Qwen4-35B-A3B`) **only once per $B$ tokens**, cutting decode weight-bandwidth reads per token by up to $B\times$ (4x–16x).*

### Key Architectural Trade-Off Discovered During Model Audit

Inspecting the actual HF configs on `the local workstation` and Hugging Face revealed two distinct Qwen families:
1. **Pure Full-Attention Dense Transformers** (`Qwen3-0.6B`, `Qwen3-1.7B`, `Qwen2.5-1.5B`): every layer is standard RoPE GQA + SwiGLU (+ QK-Norm in Qwen3). These map **1:1 natively** into pure-PyTorch `PhotonModel` with zero architectural compromises and yield the largest absolute KV-memory drop (14.0 GiB $\to$ 0.625 GiB at 128K for `Qwen3-1.7B`).
2. **Hybrid Gated-DeltaNet + Full-Attention Models** (`Qwen3.5-0.8B/2B/4B`, `Qwen4-35B-A3B`): 3 out of 4 layers are recurrent linear-attention (`linear_attention`), and 1 out of 4 is full attention (`full_attention_interval = 4`). Our converter supports these via `HFHybridBackboneWrapper` (keeping the pretrained DeltaNet + MoE layers intact inside the coarsest stream $\mathcal{F}^{(L)}$ while transplanting the full-attention layers into the lightweight local decoders $\mathcal{G}^{(l)}$).

---

## 3. Transformer $\to$ PHOTON Weight Transplant & Adapter Strategy

Unlike Fujitsu's from-scratch 134B-token pretraining, our converter preserves pretrained knowledge via a **Backbone-Dominant Split + Manifold-Preserving Bridge Init**:

### 3.1 Layer Partition (Example: 28-Layer `Qwen3-1.7B`, $L=2$)

Given $N$ pretrained Transformer layers $[0, \dots, N-1]$:
- **Level-1 Bottom-Up Encoder $\mathcal{F}^{(1)}$** ($N_{\text{enc},1} = 2$ layers): initialized from layers `[0, 1]`. (Runs only once during prefill; unloaded/idle during RecGen decode.)
- **Coarsest Backbone $\mathcal{F}^{(2)}$** ($N_{\text{enc},2} = 20$ layers): initialized from middle/core layers `[2 .. 21]`. Holds the bulk of world knowledge and long-range reasoning.
- **Level-2 Latent Decoder $\mathcal{G}^{(2)}$** ($N_{\text{dec},2} = 2$ layers): initialized from transition layers `[22, 23]`.
- **Level-1 Token Decoder $\mathcal{G}^{(1)}$** ($N_{\text{dec},1} = 4$ layers): initialized from top layers `[24, 25, 26, 27]`, paired directly with the pretrained `embed_tokens` ($E_{\text{dec}}$), final `RMSNorm`, and `lm_head`!
  - Because $\mathcal{G}^{(1)}$ directly inherits the top layers + token embeddings + LM head, step-0 token predictions already lie in the teacher's logit manifold.

*(The split tuple `(n_enc_1, ..., n_enc_L, n_dec_L, ..., n_dec_1)` is fully configurable via `ConversionSpec`, and supports any $N$ including 41-layer `Qwen4-35B-A3B`.)*

### 3.2 Manifold-Preserving Bridge Initialization

Random initialization of chunkers and converters destroys pretrained hidden-state geometry at step 0. Instead:
- **Context Chunker $\mathcal{C}^{(l)}$ (`linear`, $D_l = D_{l-1} = D$):** initialize weight matrix $W_C \in \mathbb{R}^{D \times (C_l D)}$ as block-mean pooling:
  $$W_C = \frac{1}{C_l}\big[\, I_D \;\big|\; I_D \;\big|\; \cdots \;\big|\; I_D \,\big] + \mathcal{N}(0, 10^{-3})$$
  At step 0, each chunk maps to the exact centroid of its constituent embeddings in the pretrained hidden space.
- **Context Converter $\mathcal{U}^{(l)}$ ($D_l = D_{l-1} = D$):** initialize weight $W_U \in \mathbb{R}^{(R_l D) \times D}$ as identity replication across the $R_l$ prefix slots, with small learned per-slot bias $b_U \sim \mathcal{N}(0, 0.02)$ to break symmetry between prefix positions $1 \dots R_l$.
- **Start Latent $\widehat{X}_0^{(L)}$:** initialized to the mean token embedding $\frac{1}{|\mathcal{V}|}\sum_v E_{\text{src}}[v]$ (or BOS embedding when available).

### 3.3 Parameter Freezing, LoRA, & MoE Expert Hooks

- **Dense Models (`Qwen3-1.7B`, `Qwen3.5-2B`):**
  - Base weights of $\mathcal{F}^{(L)}$ are frozen (BF16); trainable **LoRA adapters** ($r=16, \alpha_{\text{lora}}=32$) are attached to `q_proj, k_proj, v_proj, o_proj` (and optionally `gate_proj, up_proj, down_proj`).
  - Lightweight bridges ($\mathcal{C}^{(l)}, \mathcal{U}^{(l)}, \widehat{X}_0^{(l)}$) and local decoders ($\mathcal{G}^{(l)}$) are trained in full (or LoRA for larger models).
- **MoE Models (`Qwen4-35B-A3B`):**
  - `MoEFreezePolicy` freezes **100% of routed and shared expert MLP weights** (`*.mlp.experts.*`, `*.mlp.shared_expert.*`, `*.block_sparse_moe.*`) — freezing $>93\%$ of the 35B parameters.
  - Only coarse attention LoRA adapters + optional router gates + PHOTON bridges ($\mathcal{C}^{(l)}, \mathcal{U}^{(l)}$) + dense local decoders ($\mathcal{G}^{(l)}$) are trained.

---

## 4. Multi-Stage Distillation Objective

Let $z_S = \text{PHOTON}(t_{1:T})[:, 1:]$ be student logits and $z_T = \text{Teacher}(t_{1:T})[:, :-1]$ be frozen teacher logits (aligned 1:1 on targets $t_{2:T}$).

$$\mathcal{L}_{\text{total}} = \lambda_{\text{ce}}\,\mathcal{L}_{\text{CE}}(z_S, t_{2:T}) + \lambda_{\text{kl}}\,\tau^2\,\mathrm{KL}\!\left(\mathrm{softmax}(z_T / \tau)\,\|\,\mathrm{softmax}(z_S / \tau)\right) + \lambda_{\text{hid}}\,\mathcal{L}_{\text{hid}}(\widehat{X}^{(0)}, H_T) + \alpha\,\mathcal{L}_{\text{rec}}$$

where:
- $\mathcal{L}_{\text{CE}}$: standard cross-entropy next-token loss.
- $\mathcal{L}_{\text{KL}}$: temperature-scaled KL divergence ($\tau = 2.0$) against the frozen teacher's distribution.
- $\mathcal{L}_{\text{hid}}$: cosine-distance hidden-state alignment between PHOTON's final pre-LM-head representation $\widehat{X}^{(0)}[:, 1:]$ and the teacher's final hidden state $H_T[:, :-1]$ (projected if dims differ).
- $\mathcal{L}_{\text{rec}}$: Paper Eq. (9) cosine-distance recursive consistency loss between $\widehat{X}^{(l-1)}$ and $X^{(l-1)}$ across all levels $l = 1 \dots L$ ($\alpha = 0.3$).

### Three-Stage Curriculum

1. **Stage 1 — Bridge & Decoder Warmup (20% of steps):**
   Freeze $\mathcal{F}^{(L)}$ (including LoRA) and embeddings/LM head. Train only $\mathcal{C}^{(l)}, \mathcal{U}^{(l)}, \widehat{X}_0^{(l)}, \mathcal{F}^{(<L)}, \mathcal{G}^{(l)}$ with higher LR ($3\times 10^{-4}$), $\lambda_{\text{kl}} = 1.0, \lambda_{\text{ce}} = 0.5, \lambda_{\text{hid}} = 0.5, \alpha = 0.3$. Rapidly aligns the hierarchical bottlenecks to the frozen backbone without perturbing pretrained weights.
2. **Stage 2 — Joint LoRA + Hierarchy Adaptation (60% of steps):**
   Unfreeze LoRA adapters on $\mathcal{F}^{(L)}$ (LR $1\times 10^{-4}$, cosine decay). Backbone learns to attend across compressed chunk-level representations $A^{(L)}$.
3. **Stage 3 — Recursive Rollout Consistency (20% of steps):**
   Linearly anneal `recgen_prob` from $0.0 \to 1.0$: with probability `recgen_prob`, meta-block $g > 1$ feeds $\widehat{A}_g^{(L)} = \mathcal{C}^{(L)}(\widehat{X}_{I_g^{(L)}}^{(L-1)})$ instead of $A_g^{(L)}$ into $\mathcal{F}^{(L)}$ (detached or truncated-BPTT across chunks). Directly closes any residual train-test RecGen gap over long horizons.

---

## 5. Module Layout (`src/photon/`)

| File | Responsibility |
|---|---|
| `src/photon/config.py` | `TransformerBlockConfig`, `LoRAConfig`, `PhotonConfig` (arbitrary $L$, presets, JSON I/O, exact KV math helpers) |
| `src/photon/cache.py` | `LayerKVCache`, `StackKVCache`, `PhotonKVCache` with exact byte accounting & RecGen lower-level discard enforcement |
| `src/photon/layers.py` | `RMSNorm`, `RotaryEmbedding`, `LoRALinear`, `CausalSelfAttention` (GQA + QK-Norm + SDPA), `SwiGLUMLP`, `TransformerBlock`, `CausalTransformerStack`, `ContextChunker`, `ContextConverter` |
| `src/photon/model.py` | `PhotonModel`, `VanillaCausalLM` (baseline), `PhotonOutput`, `PhotonGenerationState`, exact `prefill`, `decode_meta_block_recgen`, `decode_meta_block_hiergen`, `generate` |
| `src/photon/convert.py` | `ConversionSpec`, `inspect_hf_model`, `convert_from_hf_causal_lm`, `convert_from_toy_transformer`, `MoEFreezePolicy`, `HFHybridBackboneWrapper` |
| `src/photon/distill.py` | `MemoryWatchdog` (RAM/VRAM guardrails), `DistillConfig`, `PhotonDistillationTrainer` (3-stage loss, BF16, grad checkpointing, micro-batching, resumable checkpoints) |
| `src/photon/bench.py` | Stock vs PHOTON HierGen vs PHOTON RecGen benchmark (TTFT, decode tok/s, peak KV bytes, TPM, WikiText-2 PPL, analytical 2K–1M scaling) |
