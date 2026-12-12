"""RecGen hierarchical autoregressive model, HierGen/RecGen runtime, and Vanilla baseline."""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from recgen.cache import RecGenKVCache, StackKVCache, StaticRecGenKVCache
from recgen.config import RecGenConfig, TransformerBlockConfig
from recgen.recall import ExactMemoryStore
from recgen.sparse_attn import QuantizedSparseLayerKVCache
from recgen.layers import (
    CausalSelfAttention,
    SwiGLUMLP,
    set_fused_kernels,
    CausalTransformerStack,
    ContextChunker,
    ContextConverter,
    MultiTapContextConverter,
    RecGenMTPDrafter,
    RMSNorm,
    TokenEmbeddingAdapter,
)


def cosine_distance_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Mean position-wise cosine distance: mean(1 - cos(pred, target)) (Paper Eq. 9)."""
    pred_f = F.normalize(pred.float(), dim=-1, eps=1e-6)
    target_f = F.normalize(target.float(), dim=-1, eps=1e-6)
    return (1.0 - (pred_f * target_f).sum(dim=-1)).mean()


class VanillaCausalLM(nn.Module):
    """Standard flat causal Transformer LM for apples-to-apples baseline & toy conversion."""

    def __init__(
        self,
        vocab_size: int,
        block_cfg: TransformerBlockConfig,
        tie_word_embeddings: bool = False,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.block_cfg = block_cfg
        self.tie_word_embeddings = tie_word_embeddings

        self.embed_tokens = nn.Embedding(vocab_size, block_cfg.hidden_size)
        self.model = CausalTransformerStack(block_cfg, with_final_norm=True)
        self.lm_head = nn.Linear(block_cfg.hidden_size, vocab_size, bias=False)
        if tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

    def forward(
        self,
        input_ids: torch.Tensor,
        past_kv: StackKVCache | None = None,
        use_cache: bool = False,
        return_hidden_states: bool = False,
        return_logits: bool = True,
    ) -> dict[str, torch.Tensor | StackKVCache | None]:
        h = self.embed_tokens(input_ids)
        hidden, cache = self.model(h, past_kv=past_kv, use_cache=use_cache)
        logits = self.lm_head(hidden) if return_logits else None
        return {
            "logits": logits,
            "hidden_states": hidden if return_hidden_states else None,
            "past_kv": cache,
        }

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 0.0,
        top_k: int | None = None,
        eos_token_id: int | None = None,
    ) -> tuple[torch.Tensor, StackKVCache]:
        out = self.forward(input_ids, use_cache=True)
        cache: StackKVCache = out["past_kv"]  # type: ignore[assignment]
        if max_new_tokens <= 0:
            return input_ids.clone(), cache
        logits = out["logits"][:, -1, :]  # type: ignore[index]
        bsz = input_ids.shape[0]
        finished = torch.zeros(bsz, dtype=torch.bool, device=input_ids.device)
        generated = [input_ids]

        for step_idx in range(max_new_tokens):
            next_tok = _sample_from_logits(logits, temperature=temperature, top_k=top_k)
            if eos_token_id is not None:
                next_tok = torch.where(
                    finished.unsqueeze(1),
                    torch.full_like(next_tok, eos_token_id),
                    next_tok,
                )
                finished = finished | (next_tok.squeeze(1) == eos_token_id)
            generated.append(next_tok)
            step_out = self.forward(next_tok, past_kv=cache, use_cache=True)
            cache = step_out["past_kv"]  # type: ignore[assignment]
            logits = step_out["logits"][:, -1, :]  # type: ignore[index]
            if eos_token_id is not None and finished.all():
                break

        return torch.cat(generated, dim=1), cache


def _logits_to_probs(
    logits: torch.Tensor,
    temperature: float,
    top_k: int | None = None,
    top_p: float | None = None,
) -> torch.Tensor:
    """Convert raw logits (..., V) into exact FP32 sampling probabilities after temp/top_k/top_p."""
    logits_f32 = logits.float()
    logits_f32 = logits_f32 - logits_f32.max(dim=-1, keepdim=True).values
    scaled = logits_f32 / float(temperature)
    if top_k is not None and 0 < top_k < scaled.shape[-1]:
        vals, _ = torch.topk(scaled, top_k, dim=-1)
        cutoff = vals[..., -1:].expand_as(scaled)
        scaled = scaled.masked_fill(scaled < cutoff, float("-inf"))
    if top_p is not None and 0.0 < top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(scaled, descending=True, dim=-1)
        sorted_probs = F.softmax(sorted_logits, dim=-1)
        cum_probs = torch.cumsum(sorted_probs, dim=-1)
        remove_mask = (cum_probs - sorted_probs) > float(top_p)
        remove_mask[..., 0] = False
        sorted_logits = sorted_logits.masked_fill(remove_mask, float("-inf"))
        scaled = torch.full_like(scaled, float("-inf"))
        scaled.scatter_(-1, sorted_indices, sorted_logits)
    return F.softmax(scaled, dim=-1)


def _sample_from_logits(
    logits: torch.Tensor,
    temperature: float = 0.0,
    top_k: int | None = None,
    top_p: float | None = None,
    repetition_penalty: float = 1.0,
    penalty_token_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    logits_f32 = logits.float()
    if repetition_penalty is not None and repetition_penalty != 1.0 and penalty_token_ids is not None and penalty_token_ids.numel() > 0:
        logits_f32 = logits_f32.clone()
        pen = float(repetition_penalty)
        if penalty_token_ids.ndim == 1:
            ids = penalty_token_ids.unsqueeze(0).expand(logits_f32.shape[0], -1)
        else:
            ids = penalty_token_ids
        # Gather -> transform -> scatter_ avoids GPU-CPU sync (torch.unique) and applies penalty once per unique token.
        scores = torch.gather(logits_f32, 1, ids)
        scores = torch.where(scores > 0, scores / pen, scores * pen)
        logits_f32.scatter_(1, ids, scores)

    if temperature <= 0.0:
        return logits_f32.argmax(dim=-1, keepdim=True)
    probs = _logits_to_probs(logits_f32, temperature=temperature, top_k=top_k, top_p=top_p)
    return torch.multinomial(probs, num_samples=1)


def _verify_speculative_drafts(
    draft_tokens: torch.Tensor,
    target_logits: torch.Tensor,
    draft_probs: torch.Tensor | None,
    temperature: float,
    top_k: int | None,
    top_p: float | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact Leviathan et al. (2023) speculative rejection sampling (KL = 0.0).

    Args:
        draft_tokens: (bsz, K) drafted token IDs.
        target_logits: (bsz, K + 1, V) exact target verifier logits for positions 0..K.
        draft_probs: (bsz, K, V) FP32 draft probabilities when temperature > 0.0, else None.
    Returns:
        verified_tokens: (bsz, K + 1) long tensor with valid entries at 0..accepted_counts[b].
        accepted_counts: device tensor of length bsz with values in [0, K].
    """
    bsz, k_steps = draft_tokens.shape
    columns = torch.arange(k_steps + 1, device=draft_tokens.device)
    if temperature <= 0.0:
        targets = target_logits.argmax(dim=-1)
        accepted = (draft_tokens == targets[:, :-1]).cumprod(dim=1).sum(dim=1)
        return targets.masked_fill(columns > accepted[:, None], -1), accepted

    assert draft_probs is not None
    p = _logits_to_probs(target_logits, temperature, top_k, top_p)
    p_tok = p[:, :-1].gather(2, draft_tokens.unsqueeze(-1)).squeeze(-1)
    q_tok = draft_probs.gather(2, draft_tokens.unsqueeze(-1)).squeeze(-1)
    accept = (p_tok >= q_tok) | (torch.rand_like(p_tok) * q_tok < p_tok)
    counts = accept.cumprod(dim=1).sum(dim=1)
    rows = torch.arange(bsz, device=draft_tokens.device)
    # Only the first rejection needs a residual draw. For all-accepted
    # rows draw the bonus token directly from the target.
    weights = p[rows, counts]
    if k_steps:
        residual = (weights - draft_probs[rows, counts.clamp_max(k_steps - 1)]).clamp_min_(0)
        weights = torch.where((counts < k_steps)[:, None], residual, weights)
    bonus = torch.multinomial(weights, 1)
    out = torch.cat((draft_tokens, bonus), dim=1).scatter_(1, counts[:, None], bonus)
    return out.masked_fill_(columns > counts[:, None], -1), counts


@dataclass
class RecGenOutput:
    """Outputs of a RecGen forward pass."""

    logits: torch.Tensor | None
    token_hiddens: torch.Tensor
    encoder_states: list[torch.Tensor] | None = None
    decoder_reconstructions: list[torch.Tensor] | None = None
    encoder_top_state: torch.Tensor | None = None
    ce_loss: torch.Tensor | None = None
    recursive_loss: torch.Tensor | None = None
    total_loss: torch.Tensor | None = None
    top_cond: torch.Tensor | None = None


@dataclass
class RecGenGenerationState:
    """Persistent incremental state between meta-block decode steps."""

    mode: Literal["recgen", "hiergen"]
    kv_cache: RecGenKVCache
    current_top_state: torch.Tensor  # (batch, D_L) — X_g^(L) conditioning meta-block g+1
    total_tokens_seen: int
    trailing_tokens: torch.Tensor  # (batch, r) with 0 <= r < B for non-divisible prompts
    meta_blocks_decoded: int = 0
    lower_encoder_calls: int = 0
    top_encoder_calls: int = 0
    recgen_updates: int = 0
    hiergen_updates: int = 0
    finished_mask: torch.Tensor | None = None
    eos_token_id: int | None = None
    last_committed_tokens: torch.Tensor | None = None  # (batch, w) when decoder_overlap_tokens > 0
    last_top_taps: list[torch.Tensor] | None = None  # list of K tensors (batch, D_L) when encoder_tap_layers set
    last_boundary_token: torch.Tensor | None = None  # (batch,) last committed token for boundary MTP drafting
    mtp_drafted_tokens: int = 0
    mtp_accepted_tokens: int = 0
    mtp_verify_passes: int = 0
    extra: dict[str, object] = field(default_factory=dict)

    local_kv: StackKVCache | None = None
    early_kv: StackKVCache | None = None
    latent_kv: dict[int, StackKVCache] = field(default_factory=dict)

    memory_stores: list[ExactMemoryStore] | None = None
    recall_tokens: torch.Tensor | None = None

    def archive_block(self, tokens: torch.Tensor) -> None:
        if self.memory_stores is not None:
            for store, row in zip(self.memory_stores, tokens.tolist()):
                store.append(row)
        self.recall_tokens = None

    def inject_recall(self, query, top_k: int = 4, span_size: int = 16) -> bool:
        """Queue matching spans for one local block. Never pad with invented IDs."""
        if self.memory_stores is None:
            raise ValueError("prefill with archive=True to enable retrieval")
        hits = [store.retrieve(query, top_k, span_size) for store in self.memory_stores]
        self.recall_tokens = None
        if not all(hits):
            return False
        rows = [torch.cat(parts) for parts in hits]
        width = min(row.numel() for row in rows)
        self.recall_tokens = torch.stack([row[:width] for row in rows]).to(
            device=self.current_top_state.device, dtype=torch.long
        )
        return True

    def reset_eos_state(self) -> None:
        """Explicitly clear per-row EOS completion state (e.g. for a fresh multi-turn continuation)."""
        self.finished_mask = None
        self.eos_token_id = None


class RecGenModel(nn.Module):
    """RecGen hierarchical generation (arXiv:2512.20687).

    Indexing & causality contract (0-based):
      - `logits[:, k]` predicts `input_ids[:, k]` using strictly `input_ids[:, :k]` (zero future
        leakage).
      - Consequently `logits[:, 1:]` aligns 1:1 with standard HF CausalLM `teacher_logits[:, :-1]`
        and next-token targets `input_ids[:, 1:]`.
    """

    def __init__(
        self,
        config: RecGenConfig,
        top_encoder_override: nn.Module | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        L = config.num_levels

        # Embeddings
        self.dec_embed = nn.Embedding(config.vocab_size, config.decoder_embed_dim)
        if config.tie_encoder_decoder_embeddings:
            self.enc_embed = self.dec_embed
        else:
            self.enc_embed = nn.Embedding(config.vocab_size, config.encoder_embed_dim)

        # Optional projection when encoder_embed_dim != decoder_embed_dim (needed for L=1 RecGen
        # and level-0 recursive cosine loss).
        if config.encoder_embed_dim != config.decoder_embed_dim:
            self.dec_to_enc_proj: nn.Module = nn.Linear(
                config.decoder_embed_dim, config.encoder_embed_dim, bias=False
            )
        else:
            self.dec_to_enc_proj = nn.Identity()

        # Bottom-up hierarchical encoder: chunkers C^(l) and causal encoders F^(l), l = 1..L
        chunkers = []
        encoders = []
        prev_dim = config.encoder_embed_dim
        for lvl_idx in range(L):
            enc_cfg = config.encoders[lvl_idx]
            chunkers.append(
                ContextChunker(
                    chunk_size=config.chunk_sizes[lvl_idx],
                    in_dim=prev_dim,
                    out_dim=enc_cfg.hidden_size,
                    mode=config.chunker_types[lvl_idx],
                    eps=config.rms_norm_eps,
                )
            )
            if lvl_idx == L - 1 and top_encoder_override is not None:
                encoders.append(top_encoder_override)
            else:
                encoders.append(CausalTransformerStack(enc_cfg, with_final_norm=True))
            prev_dim = enc_cfg.hidden_size

        self.chunkers = nn.ModuleList(chunkers)
        self.encoders = nn.ModuleList(encoders)

        # Learned starting top-level latent X_0^(L) conditioning the first meta-block (g=1).
        top_dim = config.encoders[-1].hidden_size
        self.start_latent = nn.Parameter(torch.zeros(top_dim))
        nn.init.normal_(self.start_latent, mean=0.0, std=0.02)

        # Optional Token-Grounded RecGen feedback: pools realized token embeddings from completed
        # meta-block g into A_hat^(L)_{g+1} with zero lower-encoder KV overhead.
        if config.use_token_feedback:
            self.token_feedback_proj: nn.Module | None = nn.Linear(
                config.encoder_embed_dim, top_dim, bias=False
            )
            nn.init.zeros_(self.token_feedback_proj.weight)
        else:
            self.token_feedback_proj = None

        # Optional 1..w token overlap bypass from previous committed block into G^(1) (Astra-6 Exp #3).
        if config.decoder_overlap_tokens > 0:
            self.start_overlap_embed: nn.Parameter | None = nn.Parameter(
                torch.zeros(config.decoder_overlap_tokens, config.decoder_embed_dim)
            )
        else:
            self.start_overlap_embed = None

        # Optional token-only early contextualization stack operating on raw embeddings [overlap, Y_<j]
        # BEFORE dec_token_adapter (Astra-6 Exp #2).
        if config.early_token_layers > 0:
            early_cfg = replace(
                config.decoders[0],
                num_layers=config.early_token_layers,
                max_position_embeddings=max(64, config.decoder_overlap_tokens + config.chunk_sizes[0] + 16),
            )
            self.early_token_decoder: CausalTransformerStack | None = CausalTransformerStack(
                early_cfg, with_final_norm=False
            )
        else:
            self.early_token_decoder = None

        # Optional token-embedding adapter bridging raw token embeddings into deep transplanted layers.
        if config.use_token_adapter:
            self.dec_token_adapter: nn.Module = TokenEmbeddingAdapter(
                config.decoder_embed_dim,
                eps=config.rms_norm_eps,
                adapter_type=config.token_adapter_type,
                hidden_dim=config.token_adapter_hidden_dim,
            )
        else:
            self.dec_token_adapter = nn.Identity()

        # Top-down hierarchical decoder: converters U^(l) and local causal decoders G^(l), l = 1..L
        converters = []
        decoders = []
        for lvl_idx in range(L):
            dec_cfg = config.decoders[lvl_idx]
            in_dim = (
                config.encoders[-1].hidden_size
                if lvl_idx == L - 1
                else config.decoders[lvl_idx + 1].hidden_size
            )
            if lvl_idx == 0 and L == 1 and len(config.encoder_tap_layers) > 0:
                converters.append(
                    MultiTapContextConverter(
                        in_dim=in_dim,
                        out_dim=dec_cfg.hidden_size,
                        prefix_len=config.converter_prefix_lengths[lvl_idx],
                        num_taps=len(config.encoder_tap_layers),
                        eps=config.rms_norm_eps,
                    )
                )
            else:
                converters.append(
                    ContextConverter(
                        in_dim=in_dim,
                        out_dim=dec_cfg.hidden_size,
                        prefix_len=config.converter_prefix_lengths[lvl_idx],
                    )
                )
            # Level-0 decoder feeds directly into `self.final_norm` + `self.lm_head`; avoid double RMSNorm.
            decoders.append(
                CausalTransformerStack(dec_cfg, with_final_norm=(lvl_idx > 0))
            )

        self.converters = nn.ModuleList(converters)
        self.decoders = nn.ModuleList(decoders)

        # Optional lightweight parallel MTP drafter for lossless in-block speculative decoding (L=1).
        if config.mtp_draft_steps > 0 and L == 1:
            self.mtp_drafter: RecGenMTPDrafter | None = RecGenMTPDrafter(
                dec_dim=config.decoder_embed_dim,
                top_dim=config.encoders[-1].hidden_size,
                chunk_size=config.chunk_sizes[0],
                draft_steps=config.mtp_draft_steps,
                hidden_dim=config.mtp_hidden_dim,
                eps=config.rms_norm_eps,
            )
        else:
            self.mtp_drafter = None

        # Output head
        self.final_norm = RMSNorm(config.decoder_embed_dim, eps=config.rms_norm_eps)
        self.lm_head = nn.Linear(config.decoder_embed_dim, config.vocab_size, bias=False)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.dec_embed.weight

    @property
    def num_levels(self) -> int:
        return self.config.num_levels

    @property
    def meta_block_size(self) -> int:
        return self.config.meta_block_size

    set_fused_kernels = staticmethod(set_fused_kernels)

    def enable_packed_projections(self, enabled: bool = True) -> None:
        from recgen.layers import pack_projections

        if enabled:
            for module in list(self.modules()):
                if isinstance(module, (CausalSelfAttention, SwiGLUMLP)):
                    pack_projections(module)

    def set_gradient_checkpointing(
        self,
        enabled: bool = True,
        *,
        mode: Literal["off", "full", "encoder_only"] | None = None,
    ) -> None:
        if mode is None:
            enc_on = bool(enabled)
            dec_on = bool(enabled)
        elif mode == "off":
            enc_on = False
            dec_on = False
        elif mode == "encoder_only":
            enc_on = True
            dec_on = False
        elif mode == "full":
            enc_on = True
            dec_on = True
        else:
            raise ValueError(f"Unsupported gradient checkpointing mode: {mode!r}")
        for stack in self.encoders:
            if hasattr(stack, "gradient_checkpointing"):
                stack.gradient_checkpointing = enc_on
        dec_stacks: list[nn.Module] = list(self.decoders)
        if self.early_token_decoder is not None:
            dec_stacks.append(self.early_token_decoder)
        for stack in dec_stacks:
            if hasattr(stack, "gradient_checkpointing"):
                stack.gradient_checkpointing = dec_on

    def merge_lora(self) -> int:
        """Merge all LoRA adapters into base linear weights for zero-overhead inference."""
        total = 0
        stacks = list(self.encoders) + list(self.decoders)
        if self.early_token_decoder is not None:
            stacks.append(self.early_token_decoder)
        for stack in stacks:
            if hasattr(stack, "merge_lora"):
                total += stack.merge_lora()
        return total

    def pack_inference_projections(self) -> int:
        """Fuse Q/K/V and gate/up projections across all native stacks for faster inference."""
        total = 0
        stacks = list(self.encoders) + list(self.decoders)
        if self.early_token_decoder is not None:
            stacks.append(self.early_token_decoder)
        for stack in stacks:
            if hasattr(stack, "pack_inference_projections"):
                total += stack.pack_inference_projections()
        return total

    def init_bridges_manifold_preserving(self, boundary_biased: bool = False) -> None:
        """Apply manifold-preserving initialization to all chunkers, converters, and start_latent."""
        for chunker in self.chunkers:
            if isinstance(chunker, ContextChunker):
                chunker.init_manifold_preserving(boundary_biased=boundary_biased)
        for converter in self.converters:
            if isinstance(converter, (ContextConverter, MultiTapContextConverter)):
                converter.init_manifold_preserving()
        with torch.no_grad():
            if self.enc_embed.weight.shape[1] == self.start_latent.shape[0]:
                self.start_latent.copy_(self.enc_embed.weight.mean(dim=0))
            if self.start_overlap_embed is not None:
                mean_emb = self.dec_embed.weight.mean(dim=0)
                self.start_overlap_embed.copy_(mean_emb.unsqueeze(0).expand_as(self.start_overlap_embed))

    @torch.no_grad()
    def calibrate_boundary_gains(
        self,
        embed_rms: float,
        boundary_rms: float,
        unfreeze_top_norm: bool = True,
    ) -> dict[str, float]:
        """Calibrate internal RMSNorm boundary gains to match teacher residual stream magnitudes.

        Repairs the RMS=1 amplitude reset at:
          1. `chunkers[0].out_norm` (matches teacher `embed_tokens` RMS entering encoder layer 0).
          2. `encoders[-1].norm` (matches teacher causal boundary residual RMS entering decoder).
          3. `dec_token_adapter.norm` (matches teacher causal boundary residual RMS for token stream).
        All calibrated gains live inside existing RMSNorm weights -> zero inference overhead.
        """
        eps = 1e-4
        safe_embed_rms = max(float(embed_rms), eps)
        safe_boundary_rms = max(float(boundary_rms), eps)
        calibrated: dict[str, float] = {
            "embed_rms": safe_embed_rms,
            "boundary_rms": safe_boundary_rms,
        }
        c0 = self.chunkers[0]
        if isinstance(c0, ContextChunker) and c0.out_norm is not None and hasattr(c0.out_norm, "weight"):
            c0.out_norm.weight.fill_(safe_embed_rms)
            calibrated["chunker0_out_norm_gain"] = safe_embed_rms
        top_enc = self.encoders[-1]
        top_norm = getattr(top_enc, "norm", None)
        if isinstance(top_norm, RMSNorm):
            top_norm.weight.fill_(safe_boundary_rms)
            if unfreeze_top_norm:
                top_norm.weight.requires_grad_(True)
            calibrated["top_enc_norm_gain"] = safe_boundary_rms
        if isinstance(self.converters[0], MultiTapContextConverter):
            for tap_norm in self.converters[0].tap_norms:
                tap_norm.weight.fill_(safe_boundary_rms)
            calibrated["multitap_converter_norm_gain"] = safe_boundary_rms
        if isinstance(self.dec_token_adapter, TokenEmbeddingAdapter):
            self.dec_token_adapter.norm.weight.fill_(safe_boundary_rms)
            calibrated["dec_token_adapter_norm_gain"] = safe_boundary_rms
        return calibrated

    def _create_kv_cache(self, mode: Literal["recgen", "hiergen"] = "recgen", *, speculative: bool = False) -> RecGenKVCache:
        """Create per-encoder caches via each encoder's `create_cache()` (supports hybrid adapters)."""
        enc_caches = []
        for idx, enc in enumerate(self.encoders):
            if hasattr(enc, "create_cache"):
                enc_caches.append(enc.create_cache())
            else:
                enc_caches.append(StackKVCache.empty_from_config(self.config.encoders[idx]))
        cls = StaticRecGenKVCache if speculative else RecGenKVCache
        return cls.create(
            tuple(e.num_layers for e in self.config.encoders),
            mode=mode,
            encoder_caches=enc_caches,
        )

    def _apply_token_feedback(self, next_a: torch.Tensor, blk_ids: torch.Tensor) -> torch.Tensor:
        """Pool realized token embeddings with recency weights and add projected feedback safely."""
        if self.token_feedback_proj is None:
            return next_a
        emb = self.enc_embed(blk_ids)  # (bsz, B, D_enc)
        B = emb.shape[1]
        if B > 1:
            w = torch.arange(1, B + 1, device=emb.device, dtype=torch.float32)
            w = (w / w.sum()).view(1, B, 1)
            tok_pool = (emb.float() * w).sum(dim=1, keepdim=True)
        else:
            tok_pool = emb.float()
        if not self.enc_embed.weight.requires_grad:
            tok_pool = tok_pool.detach()
        proj_w = getattr(self.token_feedback_proj, "weight", None)
        if proj_w is not None:
            tok_pool = tok_pool.to(dtype=proj_w.dtype)
        fb = self.token_feedback_proj(tok_pool)
        if fb.dtype != next_a.dtype:
            fb = fb.to(dtype=next_a.dtype)
        return next_a + fb

    # ------------------------------------------------------------------
    # Bottom-Up Encoding Primitives
    # ------------------------------------------------------------------

    def _encode_blocks(
        self,
        input_ids: torch.Tensor,
        kv_cache: RecGenKVCache | None = None,
        use_cache: bool = False,
        cache_top_only: bool = False,
        state_counter: RecGenGenerationState | None = None,
        return_top_taps: bool = False,
    ) -> list[torch.Tensor] | tuple[list[torch.Tensor], list[torch.Tensor] | None]:
        """Run bottom-up hierarchical encoder on `input_ids` (length divisible by B).

        Returns `encoder_states` of length L+1: [X^(0), X^(1), ..., X^(L)] (or
        `(encoder_states, top_taps)` when `return_top_taps=True`).
        When `cache_top_only=True` (RecGen prefill), lower encoders skip KV allocation entirely.
        """
        bsz, seq_len = input_ids.shape
        B = self.meta_block_size
        if seq_len % B != 0:
            raise ValueError(f"Encoded sequence length ({seq_len}) must be divisible by B={B}")

        x = self.enc_embed(input_ids)
        states: list[torch.Tensor] = [x]
        L = self.num_levels
        top_taps: list[torch.Tensor] | None = None
        tap_layers = self.config.encoder_tap_layers

        for lvl_idx in range(L):
            a_l = self.chunkers[lvl_idx](x)
            lvl_use_cache = use_cache and (not cache_top_only or lvl_idx == L - 1)
            level_kv = (
                kv_cache.encoder_caches[lvl_idx] if (lvl_use_cache and kv_cache is not None) else None
            )
            if return_top_taps and lvl_idx == L - 1 and tap_layers:
                x, updated_kv, top_taps = self.encoders[lvl_idx](
                    a_l,
                    past_kv=level_kv,
                    use_cache=lvl_use_cache,
                    tap_layers=tap_layers,
                    return_taps=True,
                )
            else:
                x, updated_kv = self.encoders[lvl_idx](a_l, past_kv=level_kv, use_cache=lvl_use_cache)
            if lvl_use_cache and kv_cache is not None:
                kv_cache.encoder_caches[lvl_idx] = updated_kv
            if state_counter is not None:
                if lvl_idx < L - 1:
                    state_counter.lower_encoder_calls += 1
                else:
                    state_counter.top_encoder_calls += 1
            states.append(x)

        if use_cache and kv_cache is not None:
            kv_cache.update_peaks()
        if return_top_taps:
            return states, top_taps
        return states

    def _step_top_encoder(
        self,
        top_input_a: torch.Tensor,
        kv_cache: RecGenKVCache | None = None,
        use_cache: bool = True,
        state_counter: RecGenGenerationState | None = None,
        return_taps: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor] | None]:
        """Advance ONLY the coarsest context encoder F^(L) by one or more meta-block steps."""
        L = self.num_levels
        top_kv = kv_cache.encoder_caches[L - 1] if (use_cache and kv_cache is not None) else None
        tap_layers = self.config.encoder_tap_layers
        top_taps: list[torch.Tensor] | None = None
        if return_taps and tap_layers:
            x_top, updated_kv, top_taps = self.encoders[L - 1](
                top_input_a,
                past_kv=top_kv,
                use_cache=use_cache,
                tap_layers=tap_layers,
                return_taps=True,
            )
        else:
            x_top, updated_kv = self.encoders[L - 1](top_input_a, past_kv=top_kv, use_cache=use_cache)
        if use_cache and kv_cache is not None:
            kv_cache.encoder_caches[L - 1] = updated_kv
            kv_cache.update_peaks()
        if state_counter is not None:
            state_counter.top_encoder_calls += 1
        if return_taps:
            return x_top, top_taps
        return x_top

    # ------------------------------------------------------------------
    # Top-Down Decoding Primitives (Exact Paper Eq. 6 + Chunk-Parallel)
    # ------------------------------------------------------------------

    def _decode_latent_level(
        self,
        lvl_idx: int,
        cond_latents: torch.Tensor,
        kv_cache: RecGenKVCache | None = None,
        state: RecGenGenerationState | None = None,
    ) -> torch.Tensor:
        """Run latent decoder D^(l) (l = lvl_idx + 1 >= 2) using exact autoregressive Eq. (6).

        Args:
            lvl_idx: 0-based level index (>= 1).
            cond_latents: (batch, num_chunks, D_l) conditioning vectors.
        Returns:
            Reconstructed lower-level latents: (batch, num_chunks * C_l, D_{l-1}).
        """
        bsz, num_chunks, d_in = cond_latents.shape
        c_l = self.config.chunk_sizes[lvl_idx]
        flat_cond = cond_latents.reshape(bsz * num_chunks, d_in)
        prefix = self.converters[lvl_idx](flat_cond)  # (bsz * num_chunks, R_l, D_{l-1})

        decoder: CausalTransformerStack = self.decoders[lvl_idx]  # type: ignore[assignment]
        # Exact Eq. (6): autoregressive local rollout for C_l steps.
        # During training with autograd we avoid in-place cache mutation overhead when not needed,
        # OR use local functional KV cache (which is fully differentiable in PyTorch!).
        local_kv = state.latent_kv.get(lvl_idx) if state is not None else None
        if local_kv is None:
            local_kv = decoder.create_cache()
            if state is not None:
                state.latent_kv[lvl_idx] = local_kv
        elif local_kv.seq_len:
            local_kv.rewind()
        out, local_kv = decoder(prefix, past_kv=local_kv, use_cache=True)
        assert local_kv is not None
        if kv_cache is not None:
            kv_cache.record_local_bytes(local_kv.nbytes())

        step_vec = out[:, -1:, :]  # (bsz * num_chunks, 1, D_{l-1})
        outputs = [step_vec]

        for _ in range(1, c_l):
            out, local_kv = decoder(step_vec, past_kv=local_kv, use_cache=True)
            assert local_kv is not None
            if kv_cache is not None:
                kv_cache.record_local_bytes(local_kv.nbytes())
            step_vec = out[:, -1:, :]
            outputs.append(step_vec)

        local_kv.rewind()
        if kv_cache is not None:
            kv_cache.clear_local_bytes()

        reconstructed = torch.cat(outputs, dim=1)  # (bsz * num_chunks, C_l, D_{l-1})
        return reconstructed.reshape(bsz, num_chunks * c_l, -1)

    def _decode_token_level_teacher_forced(
        self,
        cond_latents: torch.Tensor,
        target_input_ids: torch.Tensor,
        kv_cache: RecGenKVCache | None = None,
        initial_overlap_tokens: torch.Tensor | None = None,
        cond_taps: list[torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Run token-level decoder D^(1) in parallel across all chunks with causal local attention.

        Args:
            cond_latents: (batch, M_1, D_1)
            target_input_ids: (batch, M_1 * C_1)
            initial_overlap_tokens: optional (batch, w) committed tokens preceding chunk 0.
            cond_taps: optional list of K tensors each (batch, M_1, D_1) when multi-tap is active.
        Returns:
            token_hiddens: (batch, M_1 * C_1, D_dec_0) where position k predicts target_input_ids[k].
        """
        bsz, num_chunks, d_in = cond_latents.shape
        c_1 = self.config.chunk_sizes[0]
        r_1 = self.config.converter_prefix_lengths[0]
        w = self.config.decoder_overlap_tokens
        if cond_taps is not None:
            flat_taps = [t.reshape(bsz * num_chunks, d_in) for t in cond_taps]
            prefix = self.converters[0](flat_taps)  # (bsz * num_chunks, R_1, D_dec_0)
        else:
            flat_cond = cond_latents.reshape(bsz * num_chunks, d_in)
            prefix = self.converters[0](flat_cond)  # (bsz * num_chunks, R_1, D_dec_0)

        tok_chunks = target_input_ids.reshape(bsz, num_chunks, c_1)
        tok_parts: list[torch.Tensor] = []
        if w > 0:
            if initial_overlap_tokens is not None:
                first_ov = self.dec_embed(initial_overlap_tokens).unsqueeze(1)  # (bsz, 1, w, D)
            else:
                assert self.start_overlap_embed is not None
                first_ov = self.start_overlap_embed.to(prefix.dtype).view(1, 1, w, -1).expand(bsz, 1, w, -1)
            if num_chunks > 1:
                prev_ov = self.dec_embed(tok_chunks[:, :-1, -w:])  # (bsz, M_1 - 1, w, D)
                ov_emb = torch.cat([first_ov, prev_ov], dim=1)
            else:
                ov_emb = first_ov
            tok_parts.append(ov_emb.reshape(bsz * num_chunks, w, -1))

        if c_1 > 1:
            tok_parts.append(self.dec_embed(tok_chunks[:, :, :-1].reshape(bsz * num_chunks, c_1 - 1)))

        if tok_parts:
            raw_tok_seq = torch.cat(tok_parts, dim=1)  # (bsz * num_chunks, w + C_1 - 1, D)
            if self.early_token_decoder is not None:
                raw_tok_seq, _ = self.early_token_decoder(raw_tok_seq, use_cache=False)
            lifted_tok = self.dec_token_adapter(raw_tok_seq)
            dec_in = torch.cat([prefix, lifted_tok], dim=1)  # (bsz * num_chunks, R_1 + w + C_1 - 1, D_dec_0)
        else:
            dec_in = prefix

        decoder: CausalTransformerStack = self.decoders[0]  # type: ignore[assignment]
        # With no overlap the last prefix row predicts y_0 and must survive.
        start_pos = r_1 + w - 1
        # CPU GEMMs may change accumulation order when the row count
        # shrinks. Consecutive RMSNorm derivatives at a zero-initialized
        # overlap can amplify even one ULP. Preserve the original geometry
        # at this singular boundary until the overlap is initialized.
        preserve_shape = (
            w and initial_overlap_tokens is None and torch.is_grad_enabled()
            and dec_in.device.type == "cpu" and self.early_token_decoder is not None
            and not self.start_overlap_embed.detach().count_nonzero()
        )
        trim = slice(start_pos, None)
        if preserve_shape:
            full, _ = decoder(dec_in, use_cache=False)
            token_hiddens = full[:, trim]
        else:
            token_hiddens, _ = decoder(dec_in, use_cache=False, query_slice=trim)
        return token_hiddens.reshape(bsz, num_chunks * c_1, -1)

    def _decode_top_down_all_levels(
        self,
        top_cond: torch.Tensor,
        target_input_ids: torch.Tensor,
        kv_cache: RecGenKVCache | None = None,
        top_cond_taps: list[torch.Tensor] | None = None,
        initial_overlap_tokens: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Run full top-down decoder stack D^(L) -> ... -> D^(1) for teacher-forced scoring.

        Returns:
            token_hiddens: (batch, T, D_dec_0)
            reconstructions: list of length L: [X_hat^(0), X_hat^(1), ..., X_hat^(L-1)]
        """
        L = self.num_levels
        reconstructions: list[torch.Tensor | None] = [None] * L
        cur = top_cond
        for lvl_idx in range(L - 1, 0, -1):
            cur = self._decode_latent_level(lvl_idx, cur, kv_cache=kv_cache)
            reconstructions[lvl_idx] = cur
        token_hiddens = self._decode_token_level_teacher_forced(
            cur,
            target_input_ids,
            kv_cache=kv_cache,
            initial_overlap_tokens=initial_overlap_tokens,
            cond_taps=(top_cond_taps if L == 1 else None),
        )
        reconstructions[0] = token_hiddens
        return token_hiddens, [r for r in reconstructions if r is not None]

    def _compute_recursive_loss(
        self,
        encoder_states: list[torch.Tensor],
        decoder_reconstructions: list[torch.Tensor],
    ) -> torch.Tensor:
        """Compute Paper Eq. (9): sum_{l=1..L} mean(1 - cos(X_hat^(l-1), X^(l-1)))."""
        total = torch.zeros((), device=decoder_reconstructions[0].device, dtype=torch.float32)
        for lvl_0based in range(self.num_levels):
            enc_s = encoder_states[lvl_0based]
            dec_s = decoder_reconstructions[lvl_0based]
            if lvl_0based == 0 and dec_s.shape[-1] != enc_s.shape[-1]:
                dec_s = self.dec_to_enc_proj(dec_s)
            total = total + cosine_distance_loss(dec_s, enc_s.detach())
        return total

    # ------------------------------------------------------------------
    # Full Forward Pass (Training + Optional Stage-3 RecGen Rollout)
    # ------------------------------------------------------------------

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor | None = None,
        return_states: bool = True,
        return_logits: bool = True,
        return_boundary_state: bool = False,
        use_recgen_rollout: bool = False,
        recgen_prob: float = 0.0,
        recgen_prefix_blocks: int = 1,
        detach_recgen_state: bool = False,
    ) -> RecGenOutput:
        """Run full causal RecGen forward pass.

        Supports arbitrary sequence lengths T >= 1 by right-padding internally to a multiple of B
        for meta-block alignment, then slicing outputs back to T. Because RecGen is strictly
        causal, right-padding tokens NEVER leak into any valid position < T.
        """
        bsz, orig_len = input_ids.shape
        if orig_len <= 0:
            raise ValueError(f"input_ids must have non-zero sequence length, got shape {tuple(input_ids.shape)}")
        B = self.meta_block_size
        pad_len = (B - (orig_len % B)) % B
        if pad_len > 0:
            pad_tokens = torch.zeros((bsz, pad_len), dtype=input_ids.dtype, device=input_ids.device)
            padded_ids = torch.cat([input_ids, pad_tokens], dim=1)
        else:
            padded_ids = input_ids

        num_blocks = padded_ids.shape[1] // B
        L = self.num_levels
        use_taps = len(self.config.encoder_tap_layers) > 0

        # Compute encoder states for recursive loss supervision, boundary matching, and HierGen path.
        encoder_states, top_taps = self._encode_blocks(
            padded_ids, kv_cache=None, use_cache=False, return_top_taps=True
        )

        start = self.start_latent.to(encoder_states[L].dtype).view(1, 1, -1).expand(bsz, 1, -1)
        top_state_out: torch.Tensor = encoder_states[L]
        top_cond_out: torch.Tensor | None = None

        if not use_recgen_rollout and recgen_prob <= 0.0:
            # Standard parallel teacher-forced forward pass:
            # meta-block g (0-indexed) is conditioned on X_{g-1}^(L), with X_{-1}^(L) := start_latent.
            if num_blocks > 1:
                top_cond = torch.cat([start, encoder_states[L][:, :-1, :]], dim=1)
                top_cond_taps = (
                    [torch.cat([start, t[:, :-1, :]], dim=1) for t in top_taps]
                    if (use_taps and top_taps is not None)
                    else None
                )
            else:
                top_cond = start
                top_cond_taps = (
                    [start for _ in top_taps] if (use_taps and top_taps is not None) else None
                )
            top_cond_out = top_cond
            token_hiddens, decoder_reconstructions = self._decode_top_down_all_levels(
                top_cond, padded_ids, top_cond_taps=top_cond_taps
            )
        elif detach_recgen_state:
            # Fast 2-pass DAgger / scheduled-sampling RecGen training:
            # Pass 1 (no_grad): simulate RecGen rollout and retain detached bottlenecks + CPU decisions.
            # Pass 2 (differentiable, 100% parallel): rebuild live teacher/chunker/feedback inputs
            # so chunkers[-1], token_feedback_proj, and teacher-forced lower encoders ALL receive gradients!
            prefix_blocks = max(0, min(recgen_prefix_blocks, max(0, num_blocks - 1)))
            enc_top_inputs = self.chunkers[L - 1](encoder_states[L - 1])  # (bsz, num_blocks, D_L)
            # Pre-draw branching decisions on CPU to avoid per-block GPU-CPU .item() syncs.
            use_rec_flags = [
                bool(use_recgen_rollout or (torch.rand(()).item() < recgen_prob))
                for _ in range(prefix_blocks, max(prefix_blocks, num_blocks - 1))
            ]
            detached_bottlenecks: list[torch.Tensor | None] = []

            if num_blocks > 1:
                with torch.no_grad():
                    kv = self._create_kv_cache(mode="recgen")
                    if prefix_blocks > 0:
                        prefix_a = enc_top_inputs[:, :prefix_blocks, :].detach()
                        x_pre, pre_taps = self._step_top_encoder(
                            prefix_a, kv_cache=kv, use_cache=True, return_taps=True
                        )
                        cur_top = x_pre[:, -1:, :]
                        cur_taps = (
                            [t[:, -1:, :] for t in pre_taps]
                            if (use_taps and pre_taps is not None)
                            else None
                        )
                    else:
                        cur_top = start.detach()
                        cur_taps = (
                            [start.detach() for _ in self.config.encoder_tap_layers]
                            if use_taps
                            else None
                        )

                    for idx_g, g in enumerate(range(prefix_blocks, num_blocks - 1)):
                        if use_rec_flags[idx_g]:
                            if L == 1 and self.config.grounded_l1_recgen:
                                detached_bottlenecks.append(None)
                                next_a = enc_top_inputs[:, g : g + 1, :].detach()
                            else:
                                if L > 1:
                                    bottleneck_rec = self._decode_latent_level(L - 1, cur_top)
                                else:
                                    blk_ids = padded_ids[:, g * B : (g + 1) * B]
                                    w = self.config.decoder_overlap_tokens
                                    prev_ov = padded_ids[:, g * B - w : g * B] if (w > 0 and g > 0) else None
                                    bottleneck_rec = self._decode_token_level_teacher_forced(
                                        cur_top,
                                        blk_ids,
                                        initial_overlap_tokens=prev_ov,
                                        cond_taps=cur_taps,
                                    )
                                    if bottleneck_rec.shape[-1] != self.config.encoder_embed_dim:
                                        bottleneck_rec = self.dec_to_enc_proj(bottleneck_rec)
                                detached_bottlenecks.append(bottleneck_rec.detach())
                                next_a = self.chunkers[L - 1](bottleneck_rec)
                                if self.token_feedback_proj is not None:
                                    blk_ids_g = padded_ids[:, g * B : (g + 1) * B]
                                    next_a = self._apply_token_feedback(next_a, blk_ids_g)
                        else:
                            detached_bottlenecks.append(None)
                            next_a = enc_top_inputs[:, g : g + 1, :].detach()
                        cur_top, cur_taps = self._step_top_encoder(
                            next_a, kv_cache=kv, use_cache=True, return_taps=True
                        )

                # Pass 2 under autograd: live chunkers[-1], live token_feedback_proj, live prefix slots!
                live_a_slots: list[torch.Tensor] = []
                if prefix_blocks > 0:
                    live_a_slots.append(enc_top_inputs[:, :prefix_blocks, :])
                for idx_g, g in enumerate(range(prefix_blocks, num_blocks - 1)):
                    det_b = detached_bottlenecks[idx_g]
                    if use_rec_flags[idx_g] and det_b is not None:
                        next_a_live = self.chunkers[L - 1](det_b)
                        if self.token_feedback_proj is not None:
                            blk_ids_g = padded_ids[:, g * B : (g + 1) * B]
                            next_a_live = self._apply_token_feedback(next_a_live, blk_ids_g)
                        live_a_slots.append(next_a_live)
                    else:
                        live_a_slots.append(enc_top_inputs[:, g : g + 1, :])

                a_seq = torch.cat(live_a_slots, dim=1)
                assert a_seq.shape[1] == num_blocks - 1, (
                    f"Detached rollout produced {a_seq.shape[1]} inputs, expected {num_blocks - 1}"
                )
                if use_taps:
                    x_top_rollout, _, rollout_taps = self.encoders[L - 1](
                        a_seq,
                        past_kv=None,
                        use_cache=False,
                        tap_layers=self.config.encoder_tap_layers,
                        return_taps=True,
                    )
                    top_cond_taps = [torch.cat([start, t], dim=1) for t in rollout_taps]
                else:
                    x_top_rollout, _ = self.encoders[L - 1](a_seq, past_kv=None, use_cache=False)
                    top_cond_taps = None
                top_cond = torch.cat([start, x_top_rollout], dim=1)
            else:
                top_cond = start
                top_cond_taps = (
                    [start for _ in self.config.encoder_tap_layers] if use_taps else None
                )
            top_cond_out = top_cond
            token_hiddens, decoder_reconstructions = self._decode_top_down_all_levels(
                top_cond, padded_ids, top_cond_taps=top_cond_taps
            )
        else:
            # Exact sequential RecGen rollout (full BPTT / exact numerical reference for inference equivalence).
            prefix_blocks = max(0, min(recgen_prefix_blocks, num_blocks))
            kv = self._create_kv_cache(mode="recgen")

            # Prepare encoder top-level inputs A^(L) for optional scheduled mixing.
            enc_top_inputs = self.chunkers[L - 1](encoder_states[L - 1])  # (bsz, num_blocks, D_L)
            use_rec_flags = [
                bool(use_recgen_rollout or (torch.rand(()).item() < recgen_prob))
                for _ in range(prefix_blocks, max(prefix_blocks, num_blocks - 1))
            ]

            top_cond_parts: list[torch.Tensor] = []
            if prefix_blocks > 0:
                x_top_prefix, pre_taps = self._step_top_encoder(
                    enc_top_inputs[:, :prefix_blocks, :],
                    kv_cache=kv,
                    use_cache=True,
                    return_taps=True,
                )
                if prefix_blocks > 1:
                    prefix_cond = torch.cat([start, x_top_prefix[:, :-1, :]], dim=1)
                    prefix_cond_taps = (
                        [torch.cat([start, t[:, :-1, :]], dim=1) for t in pre_taps]
                        if (use_taps and pre_taps is not None)
                        else None
                    )
                else:
                    prefix_cond = start
                    prefix_cond_taps = (
                        [start for _ in pre_taps] if (use_taps and pre_taps is not None) else None
                    )
                top_cond_parts.append(prefix_cond)
                cur_top = x_top_prefix[:, -1:, :]
                cur_taps = (
                    [t[:, -1:, :] for t in pre_taps]
                    if (use_taps and pre_taps is not None)
                    else None
                )
                tok_h_prefix, recons_prefix = self._decode_top_down_all_levels(
                    prefix_cond,
                    padded_ids[:, : prefix_blocks * B],
                    top_cond_taps=prefix_cond_taps,
                )
                tok_h_list = [tok_h_prefix]
                recons_lists: list[list[torch.Tensor]] = [[r] for r in recons_prefix]
            else:
                cur_top = start
                cur_taps = [start for _ in self.config.encoder_tap_layers] if use_taps else None
                tok_h_list = []
                recons_lists = [[] for _ in range(L)]

            w_ov = self.config.decoder_overlap_tokens
            for idx_g, g in enumerate(range(prefix_blocks, num_blocks)):
                top_cond_parts.append(cur_top)
                blk_ids = padded_ids[:, g * B : (g + 1) * B]
                prev_ov = padded_ids[:, g * B - w_ov : g * B] if (L == 1 and w_ov > 0 and g > 0) else None
                tok_h_g, recons_g = self._decode_top_down_all_levels(
                    cur_top,
                    blk_ids,
                    top_cond_taps=cur_taps,
                    initial_overlap_tokens=prev_ov,
                )
                tok_h_list.append(tok_h_g)
                for lvl_0 in range(L):
                    recons_lists[lvl_0].append(recons_g[lvl_0])

                if g < num_blocks - 1:
                    use_rec = use_rec_flags[idx_g]
                    if use_rec and not (L == 1 and self.config.grounded_l1_recgen):
                        bottleneck_rec = recons_g[L - 1]
                        if L == 1 and bottleneck_rec.shape[-1] != self.config.encoder_embed_dim:
                            bottleneck_rec = self.dec_to_enc_proj(bottleneck_rec)
                        next_a = self.chunkers[L - 1](bottleneck_rec)
                        if self.token_feedback_proj is not None:
                            next_a = self._apply_token_feedback(next_a, blk_ids)
                    else:
                        next_a = enc_top_inputs[:, g : g + 1, :]
                    cur_top, cur_taps = self._step_top_encoder(
                        next_a, kv_cache=kv, use_cache=True, return_taps=True
                    )

            top_cond_out = torch.cat(top_cond_parts, dim=1) if top_cond_parts else None
            token_hiddens = torch.cat(tok_h_list, dim=1)
            decoder_reconstructions = [torch.cat(rlist, dim=1) for rlist in recons_lists]

        # Compute recursive loss on full complete meta-blocks (exact unpadded blocks).
        valid_blocks = orig_len // B
        if valid_blocks > 0:
            enc_valid = [
                encoder_states[i][:, : valid_blocks * (B // (1 if i == 0 else self.config.cumulative_compression(i))), :]
                for i in range(L)
            ]
            dec_valid = [
                decoder_reconstructions[i][:, : valid_blocks * (B // (1 if i == 0 else self.config.cumulative_compression(i))), :]
                for i in range(L)
            ]
            rec_loss = self._compute_recursive_loss(enc_valid, dec_valid)
        else:
            # Graph-connected zero so total_loss.backward() works even for T < B.
            rec_loss = token_hiddens[:, :0, :].sum().float()

        # Slice back to exact original length.
        token_hiddens = token_hiddens[:, :orig_len, :]
        normed_hiddens = self.final_norm(token_hiddens)
        logits: torch.Tensor | None = self.lm_head(normed_hiddens) if return_logits else None

        ce_loss: torch.Tensor | None = None
        total_loss: torch.Tensor | None = None
        if labels is not None:
            if logits is None:
                logits = self.lm_head(normed_hiddens)
            # Align logits[:, 1:] -> labels[:, 1:] (matches Paper Eq. 8: sum_{i=1..T-1} -log p(t_{i+1}|t_{1:i}))
            if orig_len > 1:
                shifted_logits = logits[:, 1:, :].reshape(-1, self.config.vocab_size)
                shifted_labels = labels[:, 1:].reshape(-1)
                valid_count = (shifted_labels != -100).sum()
                if valid_count.item() > 0:
                    ce_sum = F.cross_entropy(
                        shifted_logits.float(),
                        shifted_labels,
                        ignore_index=-100,
                        reduction="sum",
                    )
                    ce_loss = ce_sum / valid_count.to(torch.float32)
                else:
                    ce_loss = logits[:, :0, :].sum().float()
            else:
                ce_loss = logits[:, :0, :].sum().float()
            total_loss = ce_loss + self.config.recursive_loss_weight * rec_loss

        return RecGenOutput(
            logits=logits,
            token_hiddens=normed_hiddens,
            encoder_states=encoder_states if return_states else None,
            decoder_reconstructions=decoder_reconstructions if return_states else None,
            encoder_top_state=(top_state_out[:, :valid_blocks, :] if return_boundary_state else None),
            ce_loss=ce_loss,
            recursive_loss=rec_loss,
            total_loss=total_loss,
            top_cond=(
                top_cond_out[:, :valid_blocks, :]
                if (return_states or return_boundary_state) and top_cond_out is not None
                else None
            ),
        )

    def compute_mtp_losses(
        self,
        hidden_states: torch.Tensor,
        top_cond: torch.Tensor,
        input_ids: torch.Tensor,
        lm_head_weight: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        h0_weight: float = 1.0,
        boundary_weight: float = 1.0,
        detach_backbone: bool = True,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Compute supervised CE losses for both `draft_from_h0` and `draft_from_boundary`.

        Args:
            hidden_states: (batch, T, D_dec) post-`final_norm` token hiddens (`out.token_hiddens`).
            top_cond: (batch, M, D_top) per-block conditioning top latents (`start_latent` at g=0,
                `X_{g-1}^(L)` at g>=1).
            input_ids: (batch, T) input token IDs.
            lm_head_weight: optional (V, D_dec) projection weight; defaults to `self.lm_head.weight`.
            labels: optional (batch, T) target labels (uses `-100` ignore index); defaults to `input_ids`.
            h0_weight: loss weight for `draft_from_h0` heads.
            boundary_weight: loss weight for `draft_from_boundary` heads.
            detach_backbone: if True (default), detach backbone features & `lm_head_weight` so MTP
                training does not perturb the base model.
        Returns:
            (mtp_loss, metrics_dict)
        """
        if self.mtp_drafter is None:
            raise ValueError("compute_mtp_losses requires config.mtp_draft_steps > 0 (L=1).")

        bsz, seq_len = input_ids.shape
        B = self.config.chunk_sizes[0]
        num_full_blocks = min(seq_len // B, hidden_states.shape[1] // B, top_cond.shape[1])
        if num_full_blocks <= 0:
            zero = self.mtp_drafter.start_emb[:0].sum().float()
            return zero, {
                "mtp_loss": 0.0,
                "mtp_h0_loss": 0.0,
                "mtp_boundary_loss": 0.0,
                "mtp_h0_acc": 0.0,
                "mtp_boundary_acc": 0.0,
            }

        t_full = num_full_blocks * B
        h_blk = hidden_states[:, :t_full, :].reshape(bsz, num_full_blocks, B, -1)
        ids_blk = input_ids[:, :t_full].reshape(bsz, num_full_blocks, B)
        lbl_src = labels if labels is not None else input_ids
        lbl_blk = lbl_src[:, :t_full].reshape(bsz, num_full_blocks, B)

        lm_w = self.lm_head.weight if lm_head_weight is None else lm_head_weight
        if detach_backbone:
            lm_w = lm_w.detach()

        def _masked_ce_and_acc(
            pred_h: torch.Tensor, target_ids: torch.Tensor
        ) -> tuple[torch.Tensor, float]:
            from recgen.tiled_loss import tiled_linear_dense_ce_kd

            flat_h = pred_h.reshape(-1, pred_h.shape[-1])
            flat_targets = target_ids.reshape(-1)
            valid_mask = flat_targets != -100
            valid_count = int(valid_mask.sum().item())
            if valid_count == 0:
                return flat_h[:0].sum().float(), 0.0
            valid_h = flat_h[valid_mask]
            valid_t = flat_targets[valid_mask]
            loss, _, _ = tiled_linear_dense_ce_kd(
                valid_h,
                lm_w,
                valid_t,
                ce_weight=1.0,
                kl_weight=0.0,
                tile_size=512,
            )
            acc = 0.0
            if lm_w.shape[0] <= 8192:
                with torch.no_grad():
                    preds = F.linear(valid_h.detach(), lm_w.to(valid_h.dtype)).argmax(dim=-1)
                    acc = float((preds == valid_t).float().mean().item())
            return loss, acc

        # 1. Supervise `draft_from_h0`: predicts positions [1 .. K_h0] from (h_0, embed(y_0)).
        k_h0 = self.mtp_drafter.num_h0_steps
        if k_h0 > 0:
            h0 = h_blk[:, :, 0, :]
            tok0_emb = self.dec_embed(ids_blk[:, :, 0])
            if detach_backbone:
                h0 = h0.detach()
                tok0_emb = tok0_emb.detach()
            s_h0 = self.mtp_drafter.draft_from_h0(h0, tok0_emb)  # (bsz, M, K_h0, D)
            h0_targets = lbl_blk[:, :, 1 : 1 + k_h0]
            h0_loss, h0_acc = _masked_ce_and_acc(s_h0, h0_targets)
        else:
            h0_loss = self.mtp_drafter.start_emb[:0].sum().float()
            h0_acc = 0.0

        # 2. Supervise `draft_from_boundary`: predicts positions [0 .. K_bnd-1] from (top_cond, overlap_emb).
        k_bnd = self.mtp_drafter.num_boundary_steps
        z_top = top_cond[:, :num_full_blocks, :]
        if detach_backbone:
            z_top = z_top.detach()
        if self.start_overlap_embed is not None:
            first_ov_raw = self.start_overlap_embed[-1].to(z_top.dtype)
            if detach_backbone:
                first_ov_raw = first_ov_raw.detach()
        else:
            first_ov_raw = self.mtp_drafter.start_emb.to(z_top.dtype)
        first_ov = first_ov_raw.view(1, 1, -1).expand(bsz, 1, -1)
        if num_full_blocks > 1:
            prev_ov = self.dec_embed(ids_blk[:, :-1, -1]).to(z_top.dtype)
            if detach_backbone:
                prev_ov = prev_ov.detach()
            ov_emb = torch.cat([first_ov, prev_ov], dim=1)
        else:
            ov_emb = first_ov

        s_bnd = self.mtp_drafter.draft_from_boundary(z_top, ov_emb)  # (bsz, M, K_bnd, D)
        bnd_targets = lbl_blk[:, :, :k_bnd].clone()
        # Position 0 of block 0 has no preceding token (consistent with RecGenModel.forward logits[:, 1:]).
        bnd_targets[:, 0, 0] = -100
        bnd_loss, bnd_acc = _masked_ce_and_acc(s_bnd, bnd_targets)

        mtp_loss = float(h0_weight) * h0_loss + float(boundary_weight) * bnd_loss
        metrics = {
            "mtp_loss": float(mtp_loss.detach().item()),
            "mtp_h0_loss": float(h0_loss.detach().item()),
            "mtp_boundary_loss": float(bnd_loss.detach().item()),
            "mtp_h0_acc": h0_acc,
            "mtp_boundary_acc": bnd_acc,
        }
        return mtp_loss, metrics

    # ------------------------------------------------------------------
    # Incremental Inference: Prefill + HierGen / RecGen Meta-Block Decode
    # ------------------------------------------------------------------

    @torch.no_grad()
    def prefill(
        self,
        input_ids: torch.Tensor,
        mode: Literal["recgen", "hiergen"] = "recgen",
        *,
        slab_blocks: int = 512,
        speculative: bool = False,
        sparse_top_k: int | None = None,
        archive: bool = False,
    ) -> RecGenGenerationState:
        """One-time hierarchical prefill on an arbitrary-length prompt.

        In `recgen` mode, encoder KV caches for levels 1..L-1 are immediately discarded so ONLY
        KV^(L) persists on device during generation.

        Set speculative=True to reserve rollback space up front, archive=True
        to index committed blocks on the host, or sparse_top_k to opt into
        approximate int4 global attention in the first encoder.
        """
        bsz, prompt_len = input_ids.shape
        B = self.meta_block_size
        full_blocks = prompt_len // B
        full_len = full_blocks * B

        if slab_blocks <= 0:
            raise ValueError("slab_blocks must be positive")
        kv = self._create_kv_cache(mode=mode, speculative=speculative)
        if sparse_top_k is not None:
            stack = kv.encoder_caches[0]
            if speculative or not isinstance(stack, StackKVCache):
                raise ValueError("sparse KV needs a native, non-speculative encoder")
            stack.layers = [
                QuantizedSparseLayerKVCache(top_k=sparse_top_k) if layer.window_size is None else layer
                for layer in stack.layers
            ]
        start = self.start_latent.view(1, -1).expand(bsz, -1).clone()
        use_taps = len(self.config.encoder_tap_layers) > 0

        state = RecGenGenerationState(
            mode=mode,
            kv_cache=kv,
            current_top_state=start,
            total_tokens_seen=full_len,
            trailing_tokens=input_ids[:, full_len:].clone(),
            memory_stores=([ExactMemoryStore(row) for row in input_ids[:, :full_len].tolist()]
                           if archive else None),
            last_top_taps=([start.clone() for _ in self.config.encoder_tap_layers] if use_taps else None),
        )

        if full_blocks > 0:
            # Slab boundaries must align to the coarsest block. Lower
            # levels need their history until the last slab has been encoded.
            chunk_tokens = slab_blocks * B
            for pos in range(0, full_len, chunk_tokens):
                enc_states, top_taps = self._encode_blocks(
                    input_ids[:, pos:min(full_len, pos + chunk_tokens)],
                    kv_cache=kv, use_cache=True,
                    cache_top_only=(mode == "recgen" and full_len <= chunk_tokens),
                    state_counter=state, return_top_taps=True,
                )
            state.current_top_state = enc_states[-1][:, -1, :].clone()
            if use_taps and top_taps is not None:
                state.last_top_taps = [t[:, -1, :].clone() for t in top_taps]
            state.last_boundary_token = input_ids[:, full_len - 1].clone()
            w = self.config.decoder_overlap_tokens
            if w > 0:
                state.last_committed_tokens = input_ids[:, full_len - w : full_len].clone()

        if mode == "recgen":
            kv.discard_lower_encoder_caches()
            # Reset decode-phase counter so tests can strictly assert 0 lower-encoder calls after prefill.
            state.lower_encoder_calls = 0

        return state

    def _local_scratch(self, state: RecGenGenerationState | None):
        local = state.local_kv if state is not None else None
        early = state.early_kv if state is not None else None
        if local is None:
            # Keep all local inputs addressable for arbitrary per-row prefix
            # selection. Attention still applies each layer's configured band.
            local = StackKVCache.empty(self.decoders[0].cfg.num_layers)
            if self.early_token_decoder is not None:
                early = StackKVCache.empty(self.early_token_decoder.cfg.num_layers)
            if state is not None:
                state.local_kv, state.early_kv = local, early
        elif local.seq_len or (early is not None and early.seq_len):
            # Retry following an interrupted decode.
            local.rewind()
            if early is not None:
                early.rewind()
        return local, early

    @torch.no_grad()
    def _top_down_meta_block_generate(
        self,
        top_state: torch.Tensor,
        kv_cache: RecGenKVCache,
        known_prefix_tokens: torch.Tensor | None = None,
        forced_tokens: torch.Tensor | None = None,
        temperature: float = 0.0,
        top_k: int | None = None,
        top_p: float | None = None,
        repetition_penalty: float = 1.0,
        penalty_token_ids: torch.Tensor | None = None,
        last_committed_tokens: torch.Tensor | None = None,
        top_taps: list[torch.Tensor] | None = None,
        return_logits: bool = True,
        state: RecGenGenerationState | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Run TopDownMetaBlock(X_cur^(L)) with chunk-parallel bounded local attention.

        Args:
            top_state: (batch, D_L)
            known_prefix_tokens: optional (batch, r) with 0 <= r < B (trailing prompt tokens).
            forced_tokens: optional (batch, B) ground-truth tokens for exact stepwise scoring.
            last_committed_tokens: optional (batch, w) overlap tokens from preceding meta-block.
            top_taps: optional list of K tensors (batch, D_L) when encoder_tap_layers is enabled.
        Returns:
            tokens: (batch, B) realized meta-block token IDs
            logits: (batch, B, V) exact per-token prediction logits (or None when return_logits=False)
            bottleneck_recon: (batch, C_L, D_{L-1}) decoder-side bottleneck X_hat^(L-1)_{blk}
        """
        bsz = top_state.shape[0]
        L = self.num_levels
        B = self.meta_block_size
        c_1 = self.config.chunk_sizes[0]
        w = self.config.decoder_overlap_tokens
        num_token_chunks = B // c_1

        # 1. Expand top-down through latent levels l = L .. 2 (if L >= 2).
        cur = top_state.unsqueeze(1)  # (batch, 1, D_L)
        bottleneck_recon: torch.Tensor | None = None
        for lvl_idx in range(L - 1, 0, -1):
            cur = self._decode_latent_level(lvl_idx, cur, kv_cache=kv_cache, state=state)
            if lvl_idx == L - 1:
                bottleneck_recon = cur  # (batch, C_L, D_{L-1})

        # Now `cur` has shape (batch, num_token_chunks, D_1).
        # 2. Decode all `num_token_chunks` token chunks IN PARALLEL with strictly bounded local KV!
        if L == 1 and top_taps is not None:
            prefix = self.converters[0](top_taps)  # (batch, R_1, D_dec_0)
        else:
            flat_cond = cur.reshape(bsz * num_token_chunks, -1)
            prefix = self.converters[0](flat_cond)  # (batch * num_token_chunks, R_1, D_dec_0)

        dec1: CausalTransformerStack = self.decoders[0]  # type: ignore[assignment]
        local_kv, early_kv = self._local_scratch(state)

        if state is not None and state.recall_tokens is not None:
            if L != 1:
                raise ValueError("local verbatim injection requires L=1")
            recall = self.dec_embed(state.recall_tokens)
            if self.early_token_decoder is not None:
                recall, early_kv = self.early_token_decoder(recall, past_kv=early_kv, use_cache=True)
            prefix = torch.cat((prefix, self.dec_token_adapter(recall)), dim=1)

        # Step 0: process converter prefix U^(1) (and overlap tokens if w > 0) for all chunks in parallel.
        if w > 0:
            if last_committed_tokens is not None:
                ov_emb = self.dec_embed(last_committed_tokens)
            else:
                assert self.start_overlap_embed is not None
                ov_emb = self.start_overlap_embed.to(prefix.dtype).unsqueeze(0).expand(bsz, w, -1)
            if self.early_token_decoder is not None:
                ov_emb, early_kv = self.early_token_decoder(ov_emb, past_kv=early_kv, use_cache=True)
            lifted_ov = self.dec_token_adapter(ov_emb)
            init_in = torch.cat([prefix, lifted_ov], dim=1)
        else:
            init_in = prefix

        out, local_kv = dec1(init_in, past_kv=local_kv, use_cache=True)
        assert local_kv is not None
        kv_cache.record_local_bytes(local_kv.nbytes() + (early_kv.nbytes() if early_kv is not None else 0))

        need_hiddens = (L == 1 and not self.config.grounded_l1_recgen) or return_logits
        h_step = out[:, -1:, :]  # (batch * num_token_chunks, 1, D_dec_0)
        chunk_hiddens = [h_step] if need_hiddens else []
        step_logits_cur = self.lm_head(self.final_norm(h_step))  # (batch * num_token_chunks, 1, V)
        chunk_logits = [step_logits_cur] if return_logits else []

        # Prepare forced/known token matrix of shape (batch * num_token_chunks, C_1) where -1 means sample.
        known_mask_tokens = torch.full(
            (bsz, B), -1, dtype=torch.long, device=top_state.device
        )
        if known_prefix_tokens is not None and known_prefix_tokens.shape[1] > 0:
            r = known_prefix_tokens.shape[1]
            if forced_tokens is not None:
                overlap = forced_tokens[:, :r]
                specified = overlap >= 0
                if specified.any() and not torch.equal(overlap[specified], known_prefix_tokens[specified]):
                    raise ValueError(
                        "forced_tokens disagrees with known trailing prompt tokens on overlapping prefix."
                    )
                known_mask_tokens = forced_tokens.clone()
                known_mask_tokens[:, :r] = known_prefix_tokens
            else:
                known_mask_tokens[:, :r] = known_prefix_tokens
        elif forced_tokens is not None:
            known_mask_tokens = forced_tokens

        known_chunks = known_mask_tokens.reshape(bsz * num_token_chunks, c_1)
        sampled_chunks: list[torch.Tensor] = []
        chunk_penalty_ids: torch.Tensor | None = None
        if repetition_penalty != 1.0:
            if penalty_token_ids is not None and penalty_token_ids.numel() > 0:
                base_pen = penalty_token_ids.to(top_state.device)
                if base_pen.ndim == 1:
                    base_pen = base_pen.unsqueeze(0).expand(bsz, -1)
                chunk_penalty_ids = base_pen.repeat_interleave(num_token_chunks, dim=0)
            else:
                chunk_penalty_ids = torch.empty((bsz * num_token_chunks, 0), dtype=torch.long, device=top_state.device)

        for j in range(c_1):
            step_logits = step_logits_cur[:, 0, :]  # (batch * num_token_chunks, V)
            sampled = _sample_from_logits(
                step_logits,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                penalty_token_ids=chunk_penalty_ids,
            ).squeeze(-1)
            known_j = known_chunks[:, j]
            tok_j = torch.where(known_j >= 0, known_j, sampled)
            sampled_chunks.append(tok_j.unsqueeze(1))
            if chunk_penalty_ids is not None:
                chunk_penalty_ids = torch.cat([chunk_penalty_ids, tok_j.unsqueeze(1)], dim=1)

            if j < c_1 - 1:
                tok_e = self.dec_embed(tok_j).unsqueeze(1)
                if self.early_token_decoder is not None:
                    tok_e, early_kv = self.early_token_decoder(tok_e, past_kv=early_kv, use_cache=True)
                tok_emb = self.dec_token_adapter(tok_e)
                out, local_kv = dec1(tok_emb, past_kv=local_kv, use_cache=True)
                assert local_kv is not None
                kv_cache.record_local_bytes(local_kv.nbytes() + (early_kv.nbytes() if early_kv is not None else 0))
                h_step = out[:, -1:, :]
                if need_hiddens:
                    chunk_hiddens.append(h_step)
                step_logits_cur = self.lm_head(self.final_norm(h_step))
                if return_logits:
                    chunk_logits.append(step_logits_cur)

        # Immediately discard chunk-local KV cache at chunk boundary!
        local_kv.rewind()
        if early_kv is not None:
            early_kv.rewind()
        kv_cache.clear_local_bytes()

        tokens = torch.cat(sampled_chunks, dim=1).reshape(bsz, B)
        logits = torch.cat(chunk_logits, dim=1).reshape(bsz, B, self.config.vocab_size) if return_logits else None
        if L == 1:
            bottleneck_recon = torch.cat(chunk_hiddens, dim=1).reshape(bsz, B, -1) if need_hiddens else None
        return tokens, logits, bottleneck_recon

    @torch.no_grad()
    def _commit_meta_block_recgen(
        self,
        state: RecGenGenerationState,
        tokens: torch.Tensor,
        bottleneck_recon: torch.Tensor | None,
        bottleneck_override: torch.Tensor | None = None,
    ) -> None:
        """Commit one complete realized meta-block into the top-level RecGen encoder state."""
        state.trailing_tokens = tokens[:, :0]
        if bottleneck_override is not None:
            src = bottleneck_override
            if self.num_levels == 1 and src.shape[-1] != self.config.encoder_embed_dim:
                src = self.dec_to_enc_proj(src)
            a_hat = self.chunkers[-1](src)
        elif self.num_levels == 1 and self.config.grounded_l1_recgen:
            # Grounded L=1 RecGen: exact token embeddings through C^(1) -> F^(1) (0 lower KV, 0 drift).
            a_hat = self.chunkers[0](self.enc_embed(tokens))
        else:
            assert bottleneck_recon is not None
            src = bottleneck_recon
            if self.num_levels == 1 and src.shape[-1] != self.config.encoder_embed_dim:
                src = self.dec_to_enc_proj(src)
            a_hat = self.chunkers[-1](src)  # (batch, 1, D_L)
            if self.token_feedback_proj is not None:
                a_hat = self._apply_token_feedback(a_hat, tokens)
        x_next, next_taps = self._step_top_encoder(
            a_hat, kv_cache=state.kv_cache, use_cache=True, state_counter=state, return_taps=True
        )
        state.current_top_state = x_next[:, -1, :]
        state.last_top_taps = [t[:, -1, :] for t in next_taps] if next_taps is not None else None
        state.last_boundary_token = tokens[:, -1].clone()
        w = self.config.decoder_overlap_tokens
        if w > 0:
            state.last_committed_tokens = tokens[:, -w:].clone()
        state.total_tokens_seen += self.meta_block_size
        state.archive_block(tokens)
        state.meta_blocks_decoded += 1
        state.recgen_updates += 1

    @torch.no_grad()
    def _commit_meta_block_hiergen(
        self,
        state: RecGenGenerationState,
        tokens: torch.Tensor,
    ) -> None:
        """Commit one complete realized meta-block via bottom-up HierGen encoding."""
        state.trailing_tokens = tokens[:, :0]
        enc_states, next_taps = self._encode_blocks(
            tokens, kv_cache=state.kv_cache, use_cache=True, state_counter=state, return_top_taps=True
        )
        state.current_top_state = enc_states[-1][:, -1, :]
        state.last_top_taps = [t[:, -1, :] for t in next_taps] if next_taps is not None else None
        state.last_boundary_token = tokens[:, -1].clone()
        w = self.config.decoder_overlap_tokens
        if w > 0:
            state.last_committed_tokens = tokens[:, -w:].clone()
        state.total_tokens_seen += self.meta_block_size
        state.archive_block(tokens)
        state.meta_blocks_decoded += 1
        state.hiergen_updates += 1

    @torch.no_grad()
    def _top_down_meta_block_generate_mtp(
        self,
        state: RecGenGenerationState,
        temperature: float = 0.0,
        top_k: int | None = None,
        top_p: float | None = None,
        strategy: Literal["h0_mtp2", "boundary_mtp3"] = "h0_mtp2",
        return_logits: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Lossless in-block speculative decoding (KL = 0.0) using `self.mtp_drafter` (L=1)."""
        if self.mtp_drafter is None:
            raise ValueError("MTP speculative decoding requires config.mtp_draft_steps > 0 (L=1).")
        if self.num_levels != 1:
            raise ValueError(f"MTP speculative decoding requires L=1, got L={self.num_levels}.")
        if strategy not in ("h0_mtp2", "boundary_mtp3"):
            raise ValueError(
                f"Unsupported mtp_strategy {strategy!r}; expected 'h0_mtp2' or 'boundary_mtp3'."
            )

        bsz = state.current_top_state.shape[0]
        C = self.config.chunk_sizes[0]
        R = self.config.converter_prefix_lengths[0]
        w = self.config.decoder_overlap_tokens
        device = state.current_top_state.device

        if state.last_top_taps is not None:
            prefix = self.converters[0](state.last_top_taps)  # (bsz, R, D_dec_0)
        else:
            prefix = self.converters[0](state.current_top_state)  # (bsz, R, D_dec_0)

        dec1: CausalTransformerStack = self.decoders[0]  # type: ignore[assignment]
        local_kv, early_kv = self._local_scratch(state)

        tokens = torch.empty((bsz, C), dtype=torch.long, device=device)
        need_hiddens = (not self.config.grounded_l1_recgen) or return_logits
        hiddens = torch.empty((bsz, C, self.config.decoder_embed_dim), dtype=prefix.dtype, device=device)
        logits_out = (
            torch.empty((bsz, C, self.config.vocab_size), dtype=self.lm_head.weight.dtype, device=device)
            if return_logits
            else None
        )

        def _finish_sequential(start_j: int, rows: torch.Tensor | None = None) -> None:
            if start_j >= C:
                return
            # The cache contains the prefix and all inputs *before* the
            # replacement/bonus token. Never feed an unverified draft back.
            length = R + w + start_j - 1
            if rows is None:
                local, early = local_kv, early_kv
                local.truncate(length)
                if early is not None:
                    if length > R:
                        early.truncate(length - R)
                    else:
                        early.rewind()
                rows = slice(None)
            else:
                local = local_kv.select_prefix(rows, length)
                early = early_kv.select_prefix(rows, length - R) if early_kv is not None else None
            for j in range(start_j, C):
                tok_e = self.dec_embed(tokens[rows, j - 1]).unsqueeze(1)
                if self.early_token_decoder is not None:
                    tok_e, early = self.early_token_decoder(tok_e, past_kv=early, use_cache=True)
                step_out, local = dec1(self.dec_token_adapter(tok_e), past_kv=local, use_cache=True)
                state.kv_cache.record_local_bytes(local.nbytes() + (early.nbytes() if early else 0))
                h_j = step_out[:, -1]
                step_logits = self.lm_head(self.final_norm(h_j))
                tokens[rows, j] = _sample_from_logits(step_logits, temperature, top_k, top_p).squeeze(-1)
                hiddens[rows, j] = h_j
                if logits_out is not None:
                    logits_out[rows, j] = step_logits

        def _complete(verified, counts, hidden, logits, offset):
            # One batched transfer for dispatch and statistics. The tokens,
            # logits and hiddens stay on-device, including all accepted rows.
            accepted = counts.tolist()
            state.mtp_accepted_tokens += sum(accepted)
            span = slice(offset, offset + verified.size(1))
            tokens[:, span] = verified
            hiddens[:, span] = hidden
            if logits_out is not None:
                logits_out[:, span] = logits
            if not offset and not any(accepted) and self.mtp_drafter.num_h0_steps:
                local_kv.truncate(R + w)
                if early_kv is not None:
                    if w:
                        early_kv.truncate(w)
                    else:
                        early_kv.rewind()
                _continue_from_h0_mtp2()
                return
            pending = {}
            for row, count in enumerate(accepted):
                start = offset + count + 1
                if start < C:
                    pending.setdefault(start, []).append(row)
            for start, group in pending.items():
                rows = None if len(group) == bsz else torch.tensor(group, device=device)
                _finish_sequential(start, rows)

        def _continue_from_h0_mtp2() -> None:
            nonlocal local_kv, early_kv
            if C <= 1:
                return
            assert self.mtp_drafter is not None
            k_h0 = self.mtp_drafter.num_h0_steps
            if k_h0 == 0:
                _finish_sequential(1)
                return

            h0_norm = self.final_norm(hiddens[:, 0, :])
            tok0_emb = self.dec_embed(tokens[:, 0])
            draft_h = self.mtp_drafter.draft_from_h0(h0_norm, tok0_emb)  # (bsz, K_h0, D)
            draft_logits = self.lm_head(draft_h)  # (bsz, K_h0, V) — ONE batched M=K GEMM
            if temperature <= 0.0:
                y_draft = draft_logits.float().argmax(dim=-1)
                q_probs: torch.Tensor | None = None
            else:
                q_probs = _logits_to_probs(draft_logits, temperature=temperature, top_k=top_k, top_p=top_p)
                y_draft = torch.multinomial(
                    q_probs.reshape(-1, q_probs.shape[-1]), num_samples=1
                ).reshape(bsz, k_h0)
            state.mtp_drafted_tokens += bsz * k_h0

            # Single parallel verification pass on [y_0, y_1_hat, ..., y_{K_h0}_hat]
            ver_toks = torch.cat([tokens[:, 0:1], y_draft], dim=1)  # (bsz, 1 + K_h0)
            ver_emb = self.dec_embed(ver_toks)
            if self.early_token_decoder is not None:
                ver_emb, early_kv = self.early_token_decoder(ver_emb, past_kv=early_kv, use_cache=True)
            ver_in = self.dec_token_adapter(ver_emb)
            ver_out, local_kv = dec1(ver_in, past_kv=local_kv, use_cache=True)
            assert local_kv is not None
            state.mtp_verify_passes += 1
            state.kv_cache.record_local_bytes(
                local_kv.nbytes() + (early_kv.nbytes() if early_kv is not None else 0)
            )
            ver_logits = self.lm_head(self.final_norm(ver_out))  # (bsz, 1 + K_h0, V)

            verified, accepted_counts = _verify_speculative_drafts(
                y_draft, ver_logits, q_probs, temperature=temperature, top_k=top_k, top_p=top_p
            )
            _complete(verified, accepted_counts, ver_out, ver_logits, 1)

        if strategy == "h0_mtp2":
            if w > 0:
                if state.last_committed_tokens is not None:
                    ov_emb = self.dec_embed(state.last_committed_tokens)
                else:
                    assert self.start_overlap_embed is not None
                    ov_emb = self.start_overlap_embed.to(prefix.dtype).unsqueeze(0).expand(bsz, w, -1)
                if self.early_token_decoder is not None:
                    ov_emb, early_kv = self.early_token_decoder(ov_emb, past_kv=early_kv, use_cache=True)
                lifted_ov = self.dec_token_adapter(ov_emb)
                init_in = torch.cat([prefix, lifted_ov], dim=1)
            else:
                init_in = prefix

            out0, local_kv = dec1(init_in, past_kv=local_kv, use_cache=True)
            assert local_kv is not None
            state.kv_cache.record_local_bytes(
                local_kv.nbytes() + (early_kv.nbytes() if early_kv is not None else 0)
            )
            h0_raw = out0[:, -1, :]
            logits0 = self.lm_head(self.final_norm(h0_raw))
            y0 = _sample_from_logits(
                logits0, temperature=temperature, top_k=top_k, top_p=top_p
            ).squeeze(-1)
            tokens[:, 0] = y0
            hiddens[:, 0] = h0_raw
            if logits_out is not None:
                logits_out[:, 0] = logits0
            _continue_from_h0_mtp2()
        else:
            # strategy == "boundary_mtp3": draft [y_0..y_{K_bnd-1}] from boundary before running dec1.
            k_bnd = self.mtp_drafter.num_boundary_steps
            z_top = state.current_top_state
            if state.last_committed_tokens is not None:
                ov_draft_emb: torch.Tensor | None = self.dec_embed(state.last_committed_tokens[:, -1])
            elif state.last_boundary_token is not None:
                ov_draft_emb = self.dec_embed(state.last_boundary_token)
            elif self.start_overlap_embed is not None:
                ov_draft_emb = self.start_overlap_embed[-1].to(z_top.dtype).unsqueeze(0).expand(bsz, -1)
            else:
                ov_draft_emb = None

            draft_h = self.mtp_drafter.draft_from_boundary(z_top, ov_draft_emb)  # (bsz, K_bnd, D)
            draft_logits = self.lm_head(draft_h)  # (bsz, K_bnd, V) — ONE batched M=K GEMM
            if temperature <= 0.0:
                y_draft = draft_logits.float().argmax(dim=-1)
                q_probs = None
            else:
                q_probs = _logits_to_probs(draft_logits, temperature=temperature, top_k=top_k, top_p=top_p)
                y_draft = torch.multinomial(
                    q_probs.reshape(-1, q_probs.shape[-1]), num_samples=1
                ).reshape(bsz, k_bnd)
            state.mtp_drafted_tokens += bsz * k_bnd

            # Single parallel forward pass through early_token_decoder + decoders[0]
            draft_tok_emb = self.dec_embed(y_draft)  # (bsz, K_bnd, D)
            if w > 0:
                if state.last_committed_tokens is not None:
                    ov_raw = self.dec_embed(state.last_committed_tokens)
                else:
                    assert self.start_overlap_embed is not None
                    ov_raw = self.start_overlap_embed.to(prefix.dtype).unsqueeze(0).expand(bsz, w, -1)
                raw_tok_seq = torch.cat([ov_raw, draft_tok_emb], dim=1)
            else:
                raw_tok_seq = draft_tok_emb

            if self.early_token_decoder is not None:
                raw_tok_seq, early_kv = self.early_token_decoder(
                    raw_tok_seq, past_kv=early_kv, use_cache=True
                )
            lifted_seq = self.dec_token_adapter(raw_tok_seq)
            ver_in = torch.cat([prefix, lifted_seq], dim=1)  # (bsz, R + w + K_bnd, D)
            ver_out, local_kv = dec1(ver_in, past_kv=local_kv, use_cache=True)
            assert local_kv is not None
            state.mtp_verify_passes += 1
            state.kv_cache.record_local_bytes(
                local_kv.nbytes() + (early_kv.nbytes() if early_kv is not None else 0)
            )

            start_pos = R + w - 1
            target_h = ver_out[:, start_pos : start_pos + k_bnd + 1, :]  # (bsz, K_bnd + 1, D)
            target_logits = self.lm_head(self.final_norm(target_h))  # (bsz, K_bnd + 1, V)

            verified, accepted_counts = _verify_speculative_drafts(
                y_draft, target_logits, q_probs, temperature=temperature, top_k=top_k, top_p=top_p
            )
            _complete(verified, accepted_counts, target_h, target_logits, 0)

        local_kv.rewind()
        if early_kv is not None:
            early_kv.rewind()
        state.kv_cache.clear_local_bytes()

        bottleneck_recon = hiddens if need_hiddens else None
        return tokens, logits_out, bottleneck_recon

    @torch.no_grad()
    def decode_meta_block_recgen_mtp(
        self,
        state: RecGenGenerationState,
        temperature: float = 0.0,
        top_k: int = 0,
        top_p: float = 1.0,
        strategy: Literal["h0_mtp2", "boundary_mtp3"] = "h0_mtp2",
        return_logits: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Execute one lossless MTP-speculative RecGen meta-block decode step (KL = 0.0).

        Supports `"h0_mtp2"` (drafts y_1..y_{C-2} from h_0) and `"boundary_mtp3"` (drafts
        y_0..y_{C-2} from boundary with automatic fallback to `"h0_mtp2"` on y_0 rejection).
        """
        if state.mode != "recgen":
            raise ValueError(f"Expected state.mode='recgen', got {state.mode!r}")

        prefix = state.trailing_tokens if state.trailing_tokens.shape[1] > 0 else None
        top_k_opt = top_k if (top_k is not None and top_k > 0) else None
        top_p_opt = top_p if (top_p is not None and 0.0 < top_p < 1.0) else None

        if prefix is not None or state.recall_tokens is not None:
            tokens, logits, bottleneck_recon = self._top_down_meta_block_generate(
                state=state,
                top_state=state.current_top_state,
                kv_cache=state.kv_cache,
                known_prefix_tokens=prefix,
                forced_tokens=None,
                temperature=temperature,
                top_k=top_k_opt,
                top_p=top_p_opt,
                last_committed_tokens=state.last_committed_tokens,
                top_taps=state.last_top_taps,
                return_logits=return_logits,
            )
        else:
            tokens, logits, bottleneck_recon = self._top_down_meta_block_generate_mtp(
                state=state,
                temperature=temperature,
                top_k=top_k_opt,
                top_p=top_p_opt,
                strategy=strategy,
                return_logits=return_logits,
            )
        self._commit_meta_block_recgen(state, tokens, bottleneck_recon)
        return tokens, logits, bottleneck_recon

    def _check_block_speculation(self, state: RecGenGenerationState) -> None:
        if state.mode != "recgen" or self.num_levels != 1 or not self.config.grounded_l1_recgen:
            raise ValueError("block speculation requires grounded L=1 RecGen")
        if state.trailing_tokens.size(1) or state.recall_tokens is not None:
            raise ValueError("block speculation requires a clean block boundary")

    def _path_logits(self, state, paths):
        # Flatten paths onto the batch dimension: each leaf has a separate
        # causal context, so siblings cannot leak into one another.
        b, width, c = paths.shape
        def expand(x):
            return x.repeat_interleave(width, dim=0) if width > 1 else x

        taps = state.last_top_taps
        overlap = state.last_committed_tokens
        h = self._decode_token_level_teacher_forced(
            expand(state.current_top_state)[:, None], paths.reshape(b * width, c),
            initial_overlap_tokens=expand(overlap) if overlap is not None else None,
            cond_taps=[expand(t)[:, None] for t in taps] if taps is not None else None,
        )
        return self.lm_head(self.final_norm(h)).reshape(b, width, c, -1)

    def _sample_paths(self, state, paths, logits, temperature, top_k, top_p):
        """Draw from the target conditional, never from a best-of-N distribution.

        Deterministic proposals (including suffix matches) need no proposal
        probabilities. A missing edge only invalidates logits *after* that
        token. Refresh just the affected rows, retaining the sampled prefix.
        """
        b, width, c = paths.shape
        rows = torch.arange(b, device=paths.device)
        def refresh(active, j):
            taps = state.last_top_taps
            overlap = state.last_committed_tokens
            h = self._decode_token_level_teacher_forced(
                state.current_top_state[active, None], output[active],
                initial_overlap_tokens=overlap[active] if overlap is not None else None,
                cond_taps=[t[active, None] for t in taps] if taps is not None else None,
            )
            return self.lm_head(self.final_norm(h[:, j]))

        if temperature <= 0:
            targets = logits.argmax(-1)
            depth = (paths == targets).cumprod(-1).sum(-1)
            branch = depth.argmax(-1)
            output = targets[rows, branch]
            ends = (depth.amax(-1) + 1).clamp_max(c).tolist()
            for j in range(min(ends), c):
                active = torch.tensor([i for i, end in enumerate(ends) if end <= j], device=paths.device)
                output[active, j] = refresh(active, j).argmax(-1)
            return output

        # Draw once per position in the same row order as plain sampling,
        # including after a miss. Never condition a draw on future samples.
        alive = torch.ones((b, width), device=paths.device, dtype=torch.bool)
        output = torch.zeros_like(paths[:, 0])
        for j in range(c):
            branch = alive.long().argmax(-1)
            step = logits[rows, branch, j]
            if j:
                active = rows[~alive.any(-1)]
                if active.numel():
                    step[active] = refresh(active, j)
            sample = _sample_from_logits(step, temperature, top_k, top_p)
            output[:, j] = sample[:, 0]
            alive &= paths[:, :, j] == sample
        return output

    @torch.no_grad()
    def decode_meta_block_recgen_tree(
        self, state: RecGenGenerationState, paths: torch.Tensor, *,
        temperature: float = 0., top_k: int | None = None, top_p: float | None = None,
    ) -> torch.Tensor:
        """Verify (batch, leaves, C) candidate paths in one parallel G pass."""
        self._check_block_speculation(state)
        if (paths.ndim != 3 or not paths.size(1) or paths.size(0) != state.current_top_state.size(0)
                or paths.size(2) != self.meta_block_size):
            raise ValueError("paths must have shape (batch, leaves, C)")
        tokens = self._sample_paths(state, paths, self._path_logits(state, paths), temperature, top_k, top_p)
        self._commit_meta_block_recgen(state, tokens, None)
        return tokens

    @torch.no_grad()
    def decode_meta_block_recgen_lookahead(
        self, state: RecGenGenerationState, drafts: torch.Tensor, *,
        confidence: float | torch.Tensor, threshold: float = 0.60,
        temperature: float = 0., top_k: int | None = None, top_p: float | None = None,
    ) -> torch.Tensor:
        """Commit C tokens below the confidence gate, otherwise exactly 2*C.

        Confidence is a joint first-block survival probability per row. Both
        blocks share a single speculative F pass and a single G verification.
        """
        self._check_block_speculation(state)
        c = self.meta_block_size
        if drafts.shape != (state.current_top_state.size(0), 2 * c):
            raise ValueError("expected two complete draft blocks")
        sampling = dict(temperature=temperature, top_k=top_k, top_p=top_p)
        if not bool((torch.as_tensor(confidence) >= threshold).all()):
            return self.decode_meta_block_recgen_tree(state, drafts[:, None, :c], **sampling)
        cache = state.kv_cache.encoder_caches[0]
        if not isinstance(cache, StackKVCache) or any(
            isinstance(layer, QuantizedSparseLayerKVCache) for layer in cache.layers
        ):
            raise ValueError("lookahead requires rollback-capable dense KV")
        for layer in cache.layers:
            layer.reserve_rollback()
        before = cache.seq_len
        # No state is committed until the target verifies the proposed prefix.
        keep = 0
        try:
            tentative, taps = self._step_top_encoder(
                self.chunkers[0](self.enc_embed(drafts)), kv_cache=state.kv_cache,
                state_counter=state, return_taps=True,
            )
            cond = torch.stack((state.current_top_state, tentative[:, 0]), dim=1)
            joint_taps = None
            if taps is not None:
                joint_taps = [torch.stack((prev, t[:, 0]), 1) for prev, t in zip(state.last_top_taps, taps)]
            h = self._decode_token_level_teacher_forced(
                cond, drafts, initial_overlap_tokens=state.last_committed_tokens, cond_taps=joint_taps
            )
            logits = self.lm_head(self.final_norm(h))
            first = self._sample_paths(state, drafts[:, None, :c], logits[:, None, :c], **sampling)
            if torch.equal(first, drafts[:, :c]):
                w = self.config.decoder_overlap_tokens
                next_state = replace(
                    state, current_top_state=tentative[:, 0],
                    last_top_taps=[t[:, 0] for t in taps] if taps is not None else None,
                    last_committed_tokens=first[:, -w:] if w else None,
                )
                second = self._sample_paths(next_state, drafts[:, None, c:], logits[:, None, c:], **sampling)
                keep = 2 if torch.equal(second, drafts[:, c:]) else 1
        finally:
            cache.truncate(before + keep)

        if not keep:
            self._commit_meta_block_recgen(state, first, None)
            second = self.decode_meta_block_recgen_tree(state, drafts[:, None, c:], **sampling)
        else:
            committed = drafts[:, :keep * c]
            state.current_top_state = tentative[:, keep - 1]
            state.last_top_taps = [t[:, keep - 1] for t in taps] if taps is not None else None
            state.last_boundary_token = committed[:, -1].clone()
            if w:
                state.last_committed_tokens = committed[:, -w:].clone()
            state.total_tokens_seen += keep * c
            state.meta_blocks_decoded += keep
            state.recgen_updates += keep
            state.archive_block(committed)
            if keep == 1:
                self._commit_meta_block_recgen(state, second, None)
        return torch.cat((first, second), 1)

    @torch.no_grad()
    def decode_meta_block_recgen_suffix(
        self, state: RecGenGenerationState, *, temperature: float = 0.,
        top_k: int | None = None, top_p: float | None = None, tree_width: int = 3,
    ) -> torch.Tensor:
        """Host suffix cascade: two blocks on strong hits, one tree otherwise."""
        self._check_block_speculation(state)
        if not state.memory_stores or tree_width < 1:
            raise ValueError("suffix drafting requires archive=True and positive tree_width")
        c = self.meta_block_size
        device = state.current_top_state.device
        sampling = dict(temperature=temperature, top_k=top_k, top_p=top_p)
        hits = [store.suffix_draft(2 * c) for store in state.memory_stores]
        if all(size >= 6 for _, size in hits):
            drafts = torch.tensor([tokens for tokens, _ in hits], device=device)
            return self.decode_meta_block_recgen_lookahead(state, drafts, confidence=1., **sampling)

        hits = [store.suffix_draft(c) for store in state.memory_stores]
        if all(size for _, size in hits):
            paths = torch.tensor([tokens for tokens, _ in hits], device=device)[:, None]
        elif self.mtp_drafter is not None:
            # Boundary heads supply alternative first edges and a common
            # greedy continuation. The last token is always a target bonus.
            last = state.last_boundary_token
            emb = self.dec_embed(last) if last is not None else None
            h = self.mtp_drafter.draft_from_boundary(state.current_top_state, emb)
            scores = self.lm_head(h)
            width = min(tree_width, scores.size(-1))
            paths = torch.zeros((len(hits), width, c), dtype=torch.long, device=device)
            paths[:, :, :h.size(1)] = scores.argmax(-1)[:, None]
            paths[:, :, 0] = scores[:, 0].topk(width).indices
            for row, (tokens, size) in enumerate(hits):
                if size:
                    paths[row, 0] = torch.tensor(tokens, device=device)
        else:
            return self.decode_meta_block_recgen(state, return_logits=False, **sampling)[0]
        return self.decode_meta_block_recgen_tree(state, paths, **sampling)

    @torch.no_grad()
    def decode_meta_block_recgen(
        self,
        state: RecGenGenerationState,
        forced_tokens: torch.Tensor | None = None,
        temperature: float = 0.0,
        top_k: int | None = None,
        top_p: float | None = None,
        repetition_penalty: float = 1.0,
        penalty_token_ids: torch.Tensor | None = None,
        bottleneck_override: torch.Tensor | None = None,
        return_logits: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Execute one exact RecGen meta-block decode step (Paper Algorithm 2).

        Zero calls to lower-level encoders E^(1)..E^(L-1). Only top-level KV^(L) grows by 1 unit.
        """
        if state.mode != "recgen":
            raise ValueError(f"Expected state.mode='recgen', got {state.mode!r}")

        prefix = state.trailing_tokens if state.trailing_tokens.shape[1] > 0 else None
        tokens, logits, bottleneck_recon = self._top_down_meta_block_generate(
            state=state,
            top_state=state.current_top_state,
            kv_cache=state.kv_cache,
            known_prefix_tokens=prefix,
            forced_tokens=forced_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            penalty_token_ids=penalty_token_ids,
            last_committed_tokens=state.last_committed_tokens,
            top_taps=state.last_top_taps,
            return_logits=return_logits,
        )
        self._commit_meta_block_recgen(
            state, tokens, bottleneck_recon, bottleneck_override=bottleneck_override
        )
        return tokens, logits, bottleneck_recon

    @torch.no_grad()
    def decode_meta_block_hiergen(
        self,
        state: RecGenGenerationState,
        forced_tokens: torch.Tensor | None = None,
        temperature: float = 0.0,
        top_k: int | None = None,
        top_p: float | None = None,
        repetition_penalty: float = 1.0,
        penalty_token_ids: torch.Tensor | None = None,
        return_logits: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Execute one exact HierGen meta-block decode step (Paper Algorithm 1).

        Re-encodes newly realized tokens bottom-up through E^(1)..E^(L) using persistent caches.
        """
        if state.mode != "hiergen":
            raise ValueError(f"Expected state.mode='hiergen', got {state.mode!r}")

        prefix = state.trailing_tokens if state.trailing_tokens.shape[1] > 0 else None
        tokens, logits, bottleneck_recon = self._top_down_meta_block_generate(
            state=state,
            top_state=state.current_top_state,
            kv_cache=state.kv_cache,
            known_prefix_tokens=prefix,
            forced_tokens=forced_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            penalty_token_ids=penalty_token_ids,
            last_committed_tokens=state.last_committed_tokens,
            top_taps=state.last_top_taps,
            return_logits=return_logits,
        )
        self._commit_meta_block_hiergen(state, tokens)
        return tokens, logits, bottleneck_recon

    @torch.no_grad()
    def score_stepwise(
        self,
        input_ids: torch.Tensor,
        prefix_len: int = 0,
        mode: Literal["hiergen", "recgen"] = "hiergen",
    ) -> tuple[torch.Tensor, RecGenGenerationState]:
        """Score a complete sequence `input_ids` (length divisible by B) incrementally after `prefix_len`.

        Returns per-token logits for positions `[prefix_blocks * B : T]` and the final state.
        Used to verify exact numerical equivalence between streaming decode and full forward pass.
        """
        B = self.meta_block_size
        bsz, seq_len = input_ids.shape
        if seq_len % B != 0:
            raise ValueError(f"seq_len ({seq_len}) must be divisible by B={B}")
        if not (0 <= prefix_len <= seq_len):
            raise ValueError(f"prefix_len ({prefix_len}) out of bounds for seq_len ({seq_len})")

        state = self.prefill(input_ids[:, :prefix_len], mode=mode)
        start_block = prefix_len // B
        total_blocks = seq_len // B

        logits_blocks: list[torch.Tensor] = []
        for g in range(start_block, total_blocks):
            blk = input_ids[:, g * B : (g + 1) * B]
            if mode == "recgen":
                _, blk_logits, _ = self.decode_meta_block_recgen(state, forced_tokens=blk)
            else:
                _, blk_logits, _ = self.decode_meta_block_hiergen(state, forced_tokens=blk)
            logits_blocks.append(blk_logits)

        all_logits = (
            torch.cat(logits_blocks, dim=1)
            if logits_blocks
            else torch.empty(
                (bsz, 0, self.config.vocab_size),
                device=input_ids.device,
                dtype=self.lm_head.weight.dtype,
            )
        )
        return all_logits, state

    @staticmethod
    def _apply_eos_mask(
        new_part: torch.Tensor,
        finished: torch.Tensor,
        eos_token_id: int | None,
    ) -> tuple[torch.Tensor, torch.Tensor, bool]:
        """Mask post-EOS tokens per row, truncate when all rows finish, return (part, finished, hit_stop)."""
        if eos_token_id is None or new_part.shape[1] == 0:
            return new_part, finished, False
        width = new_part.shape[1]
        hits = (new_part == eos_token_id) | finished[:, None]
        after = hits.cumsum(dim=1) > 0
        out = new_part.masked_fill(after, eos_token_id)
        done = after[:, -1]
        # One scalar for both the Python stop signal and the variable width.
        needed = (~after).sum(dim=1).amax().item() + 1
        return out[:, :needed], done, needed <= width

    @torch.no_grad()
    def _stream_from_state(
        self,
        state: RecGenGenerationState,
        max_new_tokens: int,
        temperature: float = 0.0,
        top_k: int | None = None,
        top_p: float | None = None,
        eos_token_id: int | None = None,
        mtp_strategy: str | None = None,
    ):
        """Core resumable streaming generator that only commits complete delivered blocks."""
        if mtp_strategy is not None:
            if state.mode != "recgen":
                raise ValueError(f"mtp_strategy requires mode='recgen', got {state.mode!r}")
            if self.mtp_drafter is None:
                raise ValueError("mtp_strategy requires config.mtp_draft_steps > 0 (L=1).")
            if mtp_strategy not in ("h0_mtp2", "boundary_mtp3"):
                raise ValueError(
                    f"Unsupported mtp_strategy {mtp_strategy!r}; expected 'h0_mtp2' or 'boundary_mtp3'."
                )
        if max_new_tokens <= 0:
            return
        B = self.meta_block_size
        bsz = state.current_top_state.shape[0]
        device = state.current_top_state.device
        if (
            eos_token_id is not None
            and state.finished_mask is not None
            and state.eos_token_id == eos_token_id
        ):
            if state.finished_mask.shape != (bsz,):
                raise ValueError(
                    f"state.finished_mask shape {tuple(state.finished_mask.shape)} does not match batch size {bsz}"
                )
            finished = state.finished_mask.to(device=device, dtype=torch.bool).clone()
        elif eos_token_id is not None and state.finished_mask is not None and state.eos_token_id is not None:
            raise ValueError(
                f"Cannot continue generation with different eos_token_id={eos_token_id} "
                f"(state recorded eos_token_id={state.eos_token_id}); call state.reset_eos_state() for a fresh turn."
            )
        else:
            finished = torch.zeros(bsz, dtype=torch.bool, device=device)

        if eos_token_id is not None and bool(finished.all().item()):
            state.finished_mask = finished.clone()
            state.eos_token_id = eos_token_id
            return

        produced = 0

        while produced < max_new_tokens:
            prefix = state.trailing_tokens if state.trailing_tokens.shape[1] > 0 else None
            skip_prompt_prefix = int(prefix.shape[1]) if prefix is not None else 0
            if mtp_strategy is not None and prefix is None and state.recall_tokens is None:
                blk_tokens, _, bottleneck_recon = self._top_down_meta_block_generate_mtp(
                    state=state,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                    strategy=mtp_strategy,  # type: ignore[arg-type]
                    return_logits=False,
                )
            else:
                blk_tokens, _, bottleneck_recon = self._top_down_meta_block_generate(
                    state=state,
                    top_state=state.current_top_state,
                    kv_cache=state.kv_cache,
                    known_prefix_tokens=prefix,
                    forced_tokens=None,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                    last_committed_tokens=state.last_committed_tokens,
                    top_taps=state.last_top_taps,
                    return_logits=False,
                )
            new_part = blk_tokens[:, skip_prompt_prefix:]
            remaining = max_new_tokens - produced
            if new_part.shape[1] > remaining:
                new_part = new_part[:, :remaining]

            new_part, finished, stopped_by_eos = self._apply_eos_mask(
                new_part, finished, eos_token_id
            )
            emitted = int(new_part.shape[1])
            delivered_in_block = skip_prompt_prefix + emitted

            if delivered_in_block == B:
                committed_blk = blk_tokens.clone()
                if emitted > 0:
                    committed_blk[:, skip_prompt_prefix:] = new_part
                if state.mode == "recgen":
                    self._commit_meta_block_recgen(state, committed_blk, bottleneck_recon)
                else:
                    self._commit_meta_block_hiergen(state, committed_blk)
            else:
                # Partial final block: keep preceding top state/KV and preserve delivered prefix in trailing_tokens!
                partial = blk_tokens[:, :delivered_in_block].clone()
                if emitted > 0:
                    partial[:, skip_prompt_prefix:delivered_in_block] = new_part
                state.trailing_tokens = partial

            if eos_token_id is not None:
                state.finished_mask = finished.clone()
                state.eos_token_id = eos_token_id
            produced += emitted
            yield new_part, state
            if stopped_by_eos:
                break

    @torch.no_grad()
    def continue_generate(
        self,
        state: RecGenGenerationState,
        max_new_tokens: int,
        temperature: float = 0.0,
        top_k: int | None = None,
        top_p: float | None = None,
        eos_token_id: int | None = None,
        mtp_strategy: str | None = None,
    ) -> tuple[torch.Tensor, RecGenGenerationState]:
        """Resume generation seamlessly from a previously returned `RecGenGenerationState`."""
        bsz = state.current_top_state.shape[0]
        device = state.current_top_state.device
        chunks: list[torch.Tensor] = []
        for new_part, _ in self._stream_from_state(
            state,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            eos_token_id=eos_token_id,
            mtp_strategy=mtp_strategy,
        ):
            chunks.append(new_part)
        if not chunks:
            return torch.empty((bsz, 0), dtype=torch.long, device=device), state
        return torch.cat(chunks, dim=1), state

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int,
        mode: Literal["recgen", "hiergen"] = "recgen",
        temperature: float = 0.0,
        top_k: int | None = None,
        top_p: float | None = None,
        eos_token_id: int | None = None,
        mtp_strategy: str | None = None,
    ) -> tuple[torch.Tensor, RecGenGenerationState]:
        """Generate up to `max_new_tokens` tokens from an arbitrary-length prompt."""
        state = self.prefill(input_ids, mode=mode)
        if max_new_tokens <= 0:
            return input_ids.clone(), state

        generated_chunks: list[torch.Tensor] = [input_ids]
        for new_part, _ in self._stream_from_state(
            state,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            eos_token_id=eos_token_id,
            mtp_strategy=mtp_strategy,
        ):
            generated_chunks.append(new_part)
        return torch.cat(generated_chunks, dim=1), state

    @torch.no_grad()
    def stream_generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int,
        mode: Literal["recgen", "hiergen"] = "recgen",
        temperature: float = 0.0,
        top_k: int | None = None,
        top_p: float | None = None,
        eos_token_id: int | None = None,
        mtp_strategy: str | None = None,
    ):
        """Yield `(new_token_ids_chunk, state)` per meta-block for low-TTFT SSE streaming."""
        state = self.prefill(input_ids, mode=mode)
        yield from self._stream_from_state(
            state,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            eos_token_id=eos_token_id,
            mtp_strategy=mtp_strategy,
        )
