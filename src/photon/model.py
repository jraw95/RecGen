"""PHOTON hierarchical autoregressive model, HierGen/RecGen runtime, and Vanilla baseline."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from photon.cache import PhotonKVCache, StackKVCache
from photon.config import PhotonConfig, TransformerBlockConfig
from photon.layers import (
    CausalTransformerStack,
    ContextChunker,
    ContextConverter,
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
    ) -> dict[str, torch.Tensor | StackKVCache | None]:
        h = self.embed_tokens(input_ids)
        hidden, cache = self.model(h, past_kv=past_kv, use_cache=use_cache)
        logits = self.lm_head(hidden)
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


def _sample_from_logits(
    logits: torch.Tensor,
    temperature: float = 0.0,
    top_k: int | None = None,
) -> torch.Tensor:
    if temperature <= 0.0:
        return logits.argmax(dim=-1, keepdim=True)
    logits_f32 = logits.float()
    logits_f32 = logits_f32 - logits_f32.max(dim=-1, keepdim=True).values
    scaled = logits_f32 / float(temperature)
    if top_k is not None and 0 < top_k < scaled.shape[-1]:
        vals, _ = torch.topk(scaled, top_k, dim=-1)
        cutoff = vals[..., -1:].expand_as(scaled)
        scaled = scaled.masked_fill(scaled < cutoff, float("-inf"))
    probs = F.softmax(scaled, dim=-1)
    return torch.multinomial(probs, num_samples=1)


@dataclass
class PhotonOutput:
    """Outputs of a PHOTON forward pass."""

    logits: torch.Tensor | None
    token_hiddens: torch.Tensor
    encoder_states: list[torch.Tensor] | None = None
    decoder_reconstructions: list[torch.Tensor] | None = None
    encoder_top_state: torch.Tensor | None = None
    ce_loss: torch.Tensor | None = None
    recursive_loss: torch.Tensor | None = None
    total_loss: torch.Tensor | None = None


@dataclass
class PhotonGenerationState:
    """Persistent incremental state between meta-block decode steps."""

    mode: Literal["recgen", "hiergen"]
    kv_cache: PhotonKVCache
    current_top_state: torch.Tensor  # (batch, D_L) — X_g^(L) conditioning meta-block g+1
    total_tokens_seen: int
    trailing_tokens: torch.Tensor  # (batch, r) with 0 <= r < B for non-divisible prompts
    meta_blocks_decoded: int = 0
    lower_encoder_calls: int = 0
    top_encoder_calls: int = 0
    recgen_updates: int = 0
    hiergen_updates: int = 0
    extra: dict[str, object] = field(default_factory=dict)


class PhotonModel(nn.Module):
    """PHOTON: Parallel Hierarchical Operation for Top-down Networks (arXiv:2512.20687).

    Indexing & causality contract (0-based):
      - `logits[:, k]` predicts `input_ids[:, k]` using strictly `input_ids[:, :k]` (zero future
        leakage).
      - Consequently `logits[:, 1:]` aligns 1:1 with standard HF CausalLM `teacher_logits[:, :-1]`
        and next-token targets `input_ids[:, 1:]`.
    """

    def __init__(
        self,
        config: PhotonConfig,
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

        # Optional token-embedding adapter bridging raw token embeddings into deep transplanted layers.
        if config.use_token_adapter:
            self.dec_token_adapter: nn.Module = TokenEmbeddingAdapter(
                config.decoder_embed_dim, eps=config.rms_norm_eps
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

    def set_gradient_checkpointing(self, enabled: bool = True) -> None:
        for stack in list(self.encoders) + list(self.decoders):
            if hasattr(stack, "gradient_checkpointing"):
                stack.gradient_checkpointing = enabled

    def merge_lora(self) -> int:
        """Merge all LoRA adapters into base linear weights for zero-overhead inference."""
        total = 0
        for stack in list(self.encoders) + list(self.decoders):
            if hasattr(stack, "merge_lora"):
                total += stack.merge_lora()
        return total

    def init_bridges_manifold_preserving(self, boundary_biased: bool = False) -> None:
        """Apply manifold-preserving initialization to all chunkers, converters, and start_latent."""
        for chunker in self.chunkers:
            if isinstance(chunker, ContextChunker):
                chunker.init_manifold_preserving(boundary_biased=boundary_biased)
        for converter in self.converters:
            if isinstance(converter, ContextConverter):
                converter.init_manifold_preserving()
        with torch.no_grad():
            if self.enc_embed.weight.shape[1] == self.start_latent.shape[0]:
                self.start_latent.copy_(self.enc_embed.weight.mean(dim=0))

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
        if isinstance(self.dec_token_adapter, TokenEmbeddingAdapter):
            self.dec_token_adapter.norm.weight.fill_(safe_boundary_rms)
            calibrated["dec_token_adapter_norm_gain"] = safe_boundary_rms
        return calibrated

    def _create_kv_cache(self, mode: Literal["recgen", "hiergen"] = "recgen") -> PhotonKVCache:
        """Create per-encoder caches via each encoder's `create_cache()` (supports hybrid adapters)."""
        enc_caches = []
        for idx, enc in enumerate(self.encoders):
            if hasattr(enc, "create_cache"):
                enc_caches.append(enc.create_cache())
            else:
                enc_caches.append(StackKVCache.empty(self.config.encoders[idx].num_layers))
        return PhotonKVCache.create(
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
        kv_cache: PhotonKVCache | None = None,
        use_cache: bool = False,
        cache_top_only: bool = False,
        state_counter: PhotonGenerationState | None = None,
    ) -> list[torch.Tensor]:
        """Run bottom-up hierarchical encoder on `input_ids` (length divisible by B).

        Returns `encoder_states` of length L+1: [X^(0), X^(1), ..., X^(L)].
        When `cache_top_only=True` (RecGen prefill), lower encoders skip KV allocation entirely.
        """
        bsz, seq_len = input_ids.shape
        B = self.meta_block_size
        if seq_len % B != 0:
            raise ValueError(f"Encoded sequence length ({seq_len}) must be divisible by B={B}")

        x = self.enc_embed(input_ids)
        states: list[torch.Tensor] = [x]
        L = self.num_levels

        for lvl_idx in range(L):
            a_l = self.chunkers[lvl_idx](x)
            lvl_use_cache = use_cache and (not cache_top_only or lvl_idx == L - 1)
            level_kv = (
                kv_cache.encoder_caches[lvl_idx] if (lvl_use_cache and kv_cache is not None) else None
            )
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
        return states

    def _step_top_encoder(
        self,
        top_input_a: torch.Tensor,
        kv_cache: PhotonKVCache | None = None,
        use_cache: bool = True,
        state_counter: PhotonGenerationState | None = None,
    ) -> torch.Tensor:
        """Advance ONLY the coarsest context encoder F^(L) by one or more meta-block steps."""
        L = self.num_levels
        top_kv = kv_cache.encoder_caches[L - 1] if (use_cache and kv_cache is not None) else None
        x_top, updated_kv = self.encoders[L - 1](top_input_a, past_kv=top_kv, use_cache=use_cache)
        if use_cache and kv_cache is not None:
            kv_cache.encoder_caches[L - 1] = updated_kv
            kv_cache.update_peaks()
        if state_counter is not None:
            state_counter.top_encoder_calls += 1
        return x_top

    # ------------------------------------------------------------------
    # Top-Down Decoding Primitives (Exact Paper Eq. 6 + Chunk-Parallel)
    # ------------------------------------------------------------------

    def _decode_latent_level(
        self,
        lvl_idx: int,
        cond_latents: torch.Tensor,
        kv_cache: PhotonKVCache | None = None,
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
        local_kv = decoder.create_cache()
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

        # Immediately discard chunk-local KV cache at chunk boundary.
        local_kv.reset()
        if kv_cache is not None:
            kv_cache.clear_local_bytes()

        reconstructed = torch.cat(outputs, dim=1)  # (bsz * num_chunks, C_l, D_{l-1})
        return reconstructed.reshape(bsz, num_chunks * c_l, -1)

    def _decode_token_level_teacher_forced(
        self,
        cond_latents: torch.Tensor,
        target_input_ids: torch.Tensor,
        kv_cache: PhotonKVCache | None = None,
    ) -> torch.Tensor:
        """Run token-level decoder D^(1) in parallel across all chunks with causal local attention.

        Args:
            cond_latents: (batch, M_1, D_1)
            target_input_ids: (batch, M_1 * C_1)
        Returns:
            token_hiddens: (batch, M_1 * C_1, D_dec_0) where position k predicts target_input_ids[k].
        """
        bsz, num_chunks, d_in = cond_latents.shape
        c_1 = self.config.chunk_sizes[0]
        r_1 = self.config.converter_prefix_lengths[0]
        flat_cond = cond_latents.reshape(bsz * num_chunks, d_in)
        prefix = self.converters[0](flat_cond)  # (bsz * num_chunks, R_1, D_dec_0)

        tok_chunks = target_input_ids.reshape(bsz * num_chunks, c_1)
        if c_1 > 1:
            tok_emb = self.dec_token_adapter(self.dec_embed(tok_chunks[:, :-1]))  # (bsz * num_chunks, C_1 - 1, D_dec_0)
            dec_in = torch.cat([prefix, tok_emb], dim=1)  # (bsz * num_chunks, R_1 + C_1 - 1, D_dec_0)
        else:
            dec_in = prefix

        decoder: CausalTransformerStack = self.decoders[0]  # type: ignore[assignment]
        out, _ = decoder(dec_in, use_cache=False)
        token_hiddens = out[:, r_1 - 1 : r_1 - 1 + c_1, :]  # (bsz * num_chunks, C_1, D_dec_0)
        return token_hiddens.reshape(bsz, num_chunks * c_1, -1)

    def _decode_top_down_all_levels(
        self,
        top_cond: torch.Tensor,
        target_input_ids: torch.Tensor,
        kv_cache: PhotonKVCache | None = None,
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
        token_hiddens = self._decode_token_level_teacher_forced(cur, target_input_ids, kv_cache=kv_cache)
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
    ) -> PhotonOutput:
        """Run full causal PHOTON forward pass.

        Supports arbitrary sequence lengths T >= 1 by right-padding internally to a multiple of B
        for meta-block alignment, then slicing outputs back to T. Because PHOTON is strictly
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

        # Compute encoder states for recursive loss supervision, boundary matching, and HierGen path.
        encoder_states = self._encode_blocks(padded_ids, kv_cache=None, use_cache=False)

        start = self.start_latent.to(encoder_states[L].dtype).view(1, 1, -1).expand(bsz, 1, -1)
        top_state_out: torch.Tensor = encoder_states[L]

        if not use_recgen_rollout and recgen_prob <= 0.0:
            # Standard parallel teacher-forced forward pass:
            # meta-block g (0-indexed) is conditioned on X_{g-1}^(L), with X_{-1}^(L) := start_latent.
            if num_blocks > 1:
                top_cond = torch.cat([start, encoder_states[L][:, :-1, :]], dim=1)
            else:
                top_cond = start
            token_hiddens, decoder_reconstructions = self._decode_top_down_all_levels(
                top_cond, padded_ids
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
                        x_pre = self._step_top_encoder(prefix_a, kv_cache=kv, use_cache=True)
                        cur_top = x_pre[:, -1:, :]
                    else:
                        cur_top = start.detach()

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
                                    bottleneck_rec = self._decode_token_level_teacher_forced(cur_top, blk_ids)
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
                        cur_top = self._step_top_encoder(next_a, kv_cache=kv, use_cache=True)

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
                x_top_rollout, _ = self.encoders[L - 1](a_seq, past_kv=None, use_cache=False)
                top_cond = torch.cat([start, x_top_rollout], dim=1)
            else:
                top_cond = start
            token_hiddens, decoder_reconstructions = self._decode_top_down_all_levels(
                top_cond, padded_ids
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

            if prefix_blocks > 0:
                x_top_prefix = self._step_top_encoder(
                    enc_top_inputs[:, :prefix_blocks, :], kv_cache=kv, use_cache=True
                )
                if prefix_blocks > 1:
                    prefix_cond = torch.cat([start, x_top_prefix[:, :-1, :]], dim=1)
                else:
                    prefix_cond = start
                cur_top = x_top_prefix[:, -1:, :]
                tok_h_prefix, recons_prefix = self._decode_top_down_all_levels(
                    prefix_cond, padded_ids[:, : prefix_blocks * B]
                )
                tok_h_list = [tok_h_prefix]
                recons_lists: list[list[torch.Tensor]] = [[r] for r in recons_prefix]
            else:
                cur_top = start
                tok_h_list = []
                recons_lists = [[] for _ in range(L)]

            for idx_g, g in enumerate(range(prefix_blocks, num_blocks)):
                blk_ids = padded_ids[:, g * B : (g + 1) * B]
                tok_h_g, recons_g = self._decode_top_down_all_levels(cur_top, blk_ids)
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
                    cur_top = self._step_top_encoder(next_a, kv_cache=kv, use_cache=True)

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
                        shifted_logits,
                        shifted_labels,
                        ignore_index=-100,
                        reduction="sum",
                    )
                    ce_loss = ce_sum / valid_count.to(ce_sum.dtype)
                else:
                    ce_loss = logits[:, :0, :].sum().float()
            else:
                ce_loss = logits[:, :0, :].sum().float()
            total_loss = ce_loss + self.config.recursive_loss_weight * rec_loss

        return PhotonOutput(
            logits=logits,
            token_hiddens=normed_hiddens,
            encoder_states=encoder_states if return_states else None,
            decoder_reconstructions=decoder_reconstructions if return_states else None,
            encoder_top_state=(top_state_out[:, :valid_blocks, :] if return_boundary_state else None),
            ce_loss=ce_loss,
            recursive_loss=rec_loss,
            total_loss=total_loss,
        )

    # ------------------------------------------------------------------
    # Incremental Inference: Prefill + HierGen / RecGen Meta-Block Decode
    # ------------------------------------------------------------------

    @torch.no_grad()
    def prefill(
        self,
        input_ids: torch.Tensor,
        mode: Literal["recgen", "hiergen"] = "recgen",
    ) -> PhotonGenerationState:
        """One-time hierarchical prefill on an arbitrary-length prompt.

        In `recgen` mode, encoder KV caches for levels 1..L-1 are immediately discarded so ONLY
        KV^(L) persists on device during generation.
        """
        bsz, prompt_len = input_ids.shape
        B = self.meta_block_size
        full_blocks = prompt_len // B
        full_len = full_blocks * B

        kv = self._create_kv_cache(mode=mode)
        start = self.start_latent.view(1, -1).expand(bsz, -1).clone()

        state = PhotonGenerationState(
            mode=mode,
            kv_cache=kv,
            current_top_state=start,
            total_tokens_seen=full_len,
            trailing_tokens=input_ids[:, full_len:].clone(),
        )

        if full_blocks > 0:
            enc_states = self._encode_blocks(
                input_ids[:, :full_len],
                kv_cache=kv,
                use_cache=True,
                cache_top_only=(mode == "recgen"),
                state_counter=state,
            )
            state.current_top_state = enc_states[-1][:, -1, :].clone()

        if mode == "recgen":
            kv.discard_lower_encoder_caches()
            # Reset decode-phase counter so tests can strictly assert 0 lower-encoder calls after prefill.
            state.lower_encoder_calls = 0

        return state

    @torch.no_grad()
    def _top_down_meta_block_generate(
        self,
        top_state: torch.Tensor,
        kv_cache: PhotonKVCache,
        known_prefix_tokens: torch.Tensor | None = None,
        forced_tokens: torch.Tensor | None = None,
        temperature: float = 0.0,
        top_k: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run TopDownMetaBlock(X_cur^(L)) with chunk-parallel bounded local attention.

        Args:
            top_state: (batch, D_L)
            known_prefix_tokens: optional (batch, r) with 0 <= r < B (trailing prompt tokens).
            forced_tokens: optional (batch, B) ground-truth tokens for exact stepwise scoring.
        Returns:
            tokens: (batch, B) realized meta-block token IDs
            logits: (batch, B, V) exact per-token prediction logits
            bottleneck_recon: (batch, C_L, D_{L-1}) decoder-side bottleneck X_hat^(L-1)_{blk}
        """
        bsz = top_state.shape[0]
        L = self.num_levels
        B = self.meta_block_size
        c_1 = self.config.chunk_sizes[0]
        num_token_chunks = B // c_1

        # 1. Expand top-down through latent levels l = L .. 2 (if L >= 2).
        cur = top_state.unsqueeze(1)  # (batch, 1, D_L)
        bottleneck_recon: torch.Tensor | None = None
        for lvl_idx in range(L - 1, 0, -1):
            cur = self._decode_latent_level(lvl_idx, cur, kv_cache=kv_cache)
            if lvl_idx == L - 1:
                bottleneck_recon = cur  # (batch, C_L, D_{L-1})

        # Now `cur` has shape (batch, num_token_chunks, D_1).
        # 2. Decode all `num_token_chunks` token chunks IN PARALLEL with strictly bounded local KV!
        flat_cond = cur.reshape(bsz * num_token_chunks, -1)
        prefix = self.converters[0](flat_cond)  # (batch * num_token_chunks, R_1, D_dec_0)

        dec1: CausalTransformerStack = self.decoders[0]  # type: ignore[assignment]
        local_kv = dec1.create_cache()

        # Step 0: process converter prefix U^(1) (length R_1) for all chunks in parallel.
        out, local_kv = dec1(prefix, past_kv=local_kv, use_cache=True)
        assert local_kv is not None
        kv_cache.record_local_bytes(local_kv.nbytes())

        h_step = out[:, -1:, :]  # (batch * num_token_chunks, 1, D_dec_0)
        chunk_hiddens = [h_step]
        chunk_logits = [self.lm_head(self.final_norm(h_step))]  # (batch * num_token_chunks, 1, V)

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

        for j in range(c_1):
            step_logits = chunk_logits[-1][:, 0, :]  # (batch * num_token_chunks, V)
            sampled = _sample_from_logits(step_logits, temperature=temperature, top_k=top_k).squeeze(-1)
            known_j = known_chunks[:, j]
            tok_j = torch.where(known_j >= 0, known_j, sampled)
            sampled_chunks.append(tok_j.unsqueeze(1))

            if j < c_1 - 1:
                tok_emb = self.dec_token_adapter(self.dec_embed(tok_j).unsqueeze(1))
                out, local_kv = dec1(tok_emb, past_kv=local_kv, use_cache=True)
                assert local_kv is not None
                kv_cache.record_local_bytes(local_kv.nbytes())
                h_step = out[:, -1:, :]
                chunk_hiddens.append(h_step)
                chunk_logits.append(self.lm_head(self.final_norm(h_step)))

        # Immediately discard chunk-local KV cache at chunk boundary!
        local_kv.reset()
        kv_cache.clear_local_bytes()

        tokens = torch.cat(sampled_chunks, dim=1).reshape(bsz, B)
        logits = torch.cat(chunk_logits, dim=1).reshape(bsz, B, self.config.vocab_size)
        token_hiddens = torch.cat(chunk_hiddens, dim=1).reshape(bsz, B, -1)

        if L == 1:
            bottleneck_recon = token_hiddens
        assert bottleneck_recon is not None
        return tokens, logits, bottleneck_recon

    @torch.no_grad()
    def _commit_meta_block_recgen(
        self,
        state: PhotonGenerationState,
        tokens: torch.Tensor,
        bottleneck_recon: torch.Tensor,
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
            src = bottleneck_recon
            if self.num_levels == 1 and src.shape[-1] != self.config.encoder_embed_dim:
                src = self.dec_to_enc_proj(src)
            a_hat = self.chunkers[-1](src)  # (batch, 1, D_L)
            if self.token_feedback_proj is not None:
                a_hat = self._apply_token_feedback(a_hat, tokens)
        x_next = self._step_top_encoder(
            a_hat, kv_cache=state.kv_cache, use_cache=True, state_counter=state
        )
        state.current_top_state = x_next[:, -1, :]
        state.total_tokens_seen += self.meta_block_size
        state.meta_blocks_decoded += 1
        state.recgen_updates += 1

    @torch.no_grad()
    def _commit_meta_block_hiergen(
        self,
        state: PhotonGenerationState,
        tokens: torch.Tensor,
    ) -> None:
        """Commit one complete realized meta-block via bottom-up HierGen encoding."""
        state.trailing_tokens = tokens[:, :0]
        enc_states = self._encode_blocks(
            tokens, kv_cache=state.kv_cache, use_cache=True, state_counter=state
        )
        state.current_top_state = enc_states[-1][:, -1, :]
        state.total_tokens_seen += self.meta_block_size
        state.meta_blocks_decoded += 1
        state.hiergen_updates += 1

    @torch.no_grad()
    def decode_meta_block_recgen(
        self,
        state: PhotonGenerationState,
        forced_tokens: torch.Tensor | None = None,
        temperature: float = 0.0,
        top_k: int | None = None,
        bottleneck_override: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Execute one exact RecGen meta-block decode step (Paper Algorithm 2).

        Zero calls to lower-level encoders E^(1)..E^(L-1). Only top-level KV^(L) grows by 1 unit.
        """
        if state.mode != "recgen":
            raise ValueError(f"Expected state.mode='recgen', got {state.mode!r}")

        prefix = state.trailing_tokens if state.trailing_tokens.shape[1] > 0 else None
        tokens, logits, bottleneck_recon = self._top_down_meta_block_generate(
            top_state=state.current_top_state,
            kv_cache=state.kv_cache,
            known_prefix_tokens=prefix,
            forced_tokens=forced_tokens,
            temperature=temperature,
            top_k=top_k,
        )
        self._commit_meta_block_recgen(
            state, tokens, bottleneck_recon, bottleneck_override=bottleneck_override
        )
        return tokens, logits, bottleneck_recon

    @torch.no_grad()
    def decode_meta_block_hiergen(
        self,
        state: PhotonGenerationState,
        forced_tokens: torch.Tensor | None = None,
        temperature: float = 0.0,
        top_k: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Execute one exact HierGen meta-block decode step (Paper Algorithm 1).

        Re-encodes newly realized tokens bottom-up through E^(1)..E^(L) using persistent caches.
        """
        if state.mode != "hiergen":
            raise ValueError(f"Expected state.mode='hiergen', got {state.mode!r}")

        prefix = state.trailing_tokens if state.trailing_tokens.shape[1] > 0 else None
        tokens, logits, bottleneck_recon = self._top_down_meta_block_generate(
            top_state=state.current_top_state,
            kv_cache=state.kv_cache,
            known_prefix_tokens=prefix,
            forced_tokens=forced_tokens,
            temperature=temperature,
            top_k=top_k,
        )
        self._commit_meta_block_hiergen(state, tokens)
        return tokens, logits, bottleneck_recon

    @torch.no_grad()
    def score_stepwise(
        self,
        input_ids: torch.Tensor,
        prefix_len: int = 0,
        mode: Literal["hiergen", "recgen"] = "hiergen",
    ) -> tuple[torch.Tensor, PhotonGenerationState]:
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
        bsz, width = new_part.shape
        out = new_part.clone()
        new_finished = finished.clone()
        last_needed = 0
        for row in range(bsz):
            if new_finished[row]:
                out[row, :] = eos_token_id
                continue
            eos_pos = (out[row] == eos_token_id).nonzero(as_tuple=False)
            if eos_pos.numel() > 0:
                first_eos = int(eos_pos[0].item())
                if first_eos + 1 < width:
                    out[row, first_eos + 1 :] = eos_token_id
                new_finished[row] = True
                last_needed = max(last_needed, first_eos + 1)
            else:
                last_needed = width
        if new_finished.all():
            out = out[:, : max(1, last_needed)]
            return out, new_finished, True
        return out, new_finished, False

    @torch.no_grad()
    def _stream_from_state(
        self,
        state: PhotonGenerationState,
        max_new_tokens: int,
        temperature: float = 0.0,
        top_k: int | None = None,
        eos_token_id: int | None = None,
    ):
        """Core resumable streaming generator that only commits complete delivered blocks."""
        if max_new_tokens <= 0:
            return
        B = self.meta_block_size
        bsz = state.current_top_state.shape[0]
        device = state.current_top_state.device
        finished = torch.zeros(bsz, dtype=torch.bool, device=device)
        produced = 0

        while produced < max_new_tokens:
            prefix = state.trailing_tokens if state.trailing_tokens.shape[1] > 0 else None
            skip_prompt_prefix = int(prefix.shape[1]) if prefix is not None else 0
            blk_tokens, _, bottleneck_recon = self._top_down_meta_block_generate(
                top_state=state.current_top_state,
                kv_cache=state.kv_cache,
                known_prefix_tokens=prefix,
                forced_tokens=None,
                temperature=temperature,
                top_k=top_k,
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

            produced += emitted
            yield new_part, state
            if stopped_by_eos:
                break

    @torch.no_grad()
    def continue_generate(
        self,
        state: PhotonGenerationState,
        max_new_tokens: int,
        temperature: float = 0.0,
        top_k: int | None = None,
        eos_token_id: int | None = None,
    ) -> tuple[torch.Tensor, PhotonGenerationState]:
        """Resume generation seamlessly from a previously returned `PhotonGenerationState`."""
        bsz = state.current_top_state.shape[0]
        device = state.current_top_state.device
        chunks: list[torch.Tensor] = []
        for new_part, _ in self._stream_from_state(
            state,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            eos_token_id=eos_token_id,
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
        eos_token_id: int | None = None,
    ) -> tuple[torch.Tensor, PhotonGenerationState]:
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
            eos_token_id=eos_token_id,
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
        eos_token_id: int | None = None,
    ):
        """Yield `(new_token_ids_chunk, state)` per meta-block for low-TTFT SSE streaming."""
        state = self.prefill(input_ids, mode=mode)
        yield from self._stream_from_state(
            state,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            eos_token_id=eos_token_id,
        )
