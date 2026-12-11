"""Transformer -> RecGen model converter, weight transplant, and MoE/hybrid hooks."""

from __future__ import annotations

import copy
import fnmatch
import json
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Literal

import torch
import torch.nn as nn

from recgen.cache import HFHybridCacheAdapter
from recgen.config import LoRAConfig, RecGenConfig, TransformerBlockConfig
from recgen.layers import CausalTransformerStack, LoRALinear, RMSNorm, TransformerBlock
from recgen.model import RecGenModel, VanillaCausalLM


@dataclass
class MoEFreezePolicy:
    """Freeze rules for MoE experts (e.g., Qwen4-35B-A3B: 256 routed + shared experts)."""

    enabled: bool = False
    freeze_patterns: tuple[str, ...] = (
        "*experts*",
        "*shared_expert*",
        "*block_sparse_moe*",
        "*moe.experts*",
    )
    train_router_gates: bool = False

    def should_freeze(self, param_name: str) -> bool:
        if not self.enabled:
            return False
        if self.train_router_gates and (
            param_name.endswith(".gate.weight") or ".router." in param_name
        ):
            return False
        return any(fnmatch.fnmatch(param_name, pat) for pat in self.freeze_patterns)


@dataclass
class ConversionSpec:
    """Specification controlling how a pretrained Transformer is mapped into RecGen."""

    chunk_sizes: tuple[int, ...] = (4, 4)
    converter_prefix_lengths: tuple[int, ...] | None = None
    encoder_layers: tuple[int, ...] | None = None
    decoder_layers: tuple[int, ...] | None = None
    lora: LoRAConfig = field(default_factory=lambda: LoRAConfig(enabled=True, rank=16, alpha=32.0))
    freeze_coarse_backbone: bool = True
    freeze_embeddings: bool = True
    freeze_lm_head: bool = True
    recursive_loss_weight: float = 0.3
    use_token_feedback: bool = False
    grounded_l1_recgen: bool = False
    boundary_biased_chunker: bool = False
    token_adapter_type: Literal["linear", "swiglu_residual"] = "linear"
    token_adapter_hidden_dim: int | None = None
    decoder_overlap_tokens: int = 0
    early_token_layers: int = 0
    unfreeze_top_norm: bool = True
    clone_hybrid_backbone: bool = True
    moe_freeze_policy: MoEFreezePolicy = field(default_factory=MoEFreezePolicy)

    encoder_tap_layers: tuple[int, ...] = ()
    encoder_sliding_window: int | None = None
    encoder_global_layers: tuple[int, ...] = ()
    mtp_draft_steps: int = 0
    mtp_hidden_dim: int | None = None

    def configure_top_encoder(self, cfg: TransformerBlockConfig) -> TransformerBlockConfig:
        return replace(cfg, sliding_window=self.encoder_sliding_window, global_layer_indices=self.encoder_global_layers)

    def resolve_prefix_lengths(self) -> tuple[int, ...]:
        if self.converter_prefix_lengths is not None:
            return tuple(self.converter_prefix_lengths)
        return tuple(2 for _ in self.chunk_sizes)

    def resolve_layer_split(self, num_src_layers: int) -> tuple[tuple[int, ...], tuple[int, ...]]:
        """Resolve (encoder_layers, decoder_layers) using backbone-dominant split if unspecified."""
        L = len(self.chunk_sizes)
        if (self.encoder_layers is None) != (self.decoder_layers is None):
            raise ValueError("encoder_layers and decoder_layers must both be provided or both omitted.")
        if self.encoder_layers is not None and self.decoder_layers is not None:
            if len(self.encoder_layers) != L or len(self.decoder_layers) != L:
                raise ValueError(
                    f"Custom layer splits must have length L={L}, got "
                    f"encoder_layers={self.encoder_layers}, decoder_layers={self.decoder_layers}"
                )
            if any(n <= 0 for n in self.encoder_layers) or any(n <= 0 for n in self.decoder_layers):
                raise ValueError("All custom encoder_layers and decoder_layers counts must be > 0.")
            return tuple(self.encoder_layers), tuple(self.decoder_layers)

        if num_src_layers < L + 1:
            # Tiny toy models: reuse layers cleanly.
            enc = tuple(1 for _ in range(L))
            dec = tuple(1 for _ in range(L))
            return enc, dec

        # Backbone-dominant split: keep ~65-75% of pretrained layers in coarsest F^(L),
        # ~15% in token-level decoder G^(1), and lightweight 1-2 layers in intermediate bridges.
        n_dec1 = max(1, min(4, round(num_src_layers * 0.15)))
        n_dec_upper = [max(1, min(2, round(num_src_layers * 0.08))) for _ in range(L - 1)]
        n_enc_lower = [max(1, min(2, round(num_src_layers * 0.08))) for _ in range(L - 1)]
        used = n_dec1 + sum(n_dec_upper) + sum(n_enc_lower)
        n_coarse = max(1, num_src_layers - used)

        enc_layers = tuple(n_enc_lower + [n_coarse])
        dec_layers = tuple([n_dec1] + n_dec_upper)
        return enc_layers, dec_layers


@dataclass
class ConversionReport:
    """Summary of weight transplantation and trainable parameter breakdown."""

    source_architecture: str
    source_num_layers: int
    meta_block_size: int
    encoder_layer_counts: tuple[int, ...]
    decoder_layer_counts: tuple[int, ...]
    layer_mapping: dict[str, list[int]]
    lora_wrapped_modules: int
    total_params: int
    trainable_params: int
    frozen_params: int
    moe_frozen_params: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _compute_layer_assignments(
    num_src_layers: int,
    enc_counts: tuple[int, ...],
    dec_counts: tuple[int, ...],
) -> dict[str, list[int]]:
    """Map source layer indices [0..N-1] sequentially to enc_1..enc_L, dec_L..dec_1.

    If total requested layers <= num_src_layers, layers are partitioned contiguously from bottom
    to top so top layers always land in token decoder G^(1) adjacent to lm_head.
    If total requested layers > num_src_layers (e.g., tiny toy models), indices wrap/clamp cleanly.
    """
    L = len(enc_counts)
    ordered_keys = [f"enc_{i + 1}" for i in range(L)] + [f"dec_{i + 1}" for i in range(L - 1, -1, -1)]
    ordered_counts = list(enc_counts) + [dec_counts[i] for i in range(L - 1, -1, -1)]
    total_needed = sum(ordered_counts)

    mapping: dict[str, list[int]] = {}
    if total_needed <= num_src_layers:
        # Place dec_1 at the very top of the teacher, enc_1 at the bottom, and coarse backbone in middle.
        n_dec1 = dec_counts[0]
        top_start = num_src_layers - n_dec1
        cursor = 0
        for key, count in zip(ordered_keys, ordered_counts):
            if key == "dec_1":
                mapping[key] = list(range(top_start, num_src_layers))
            else:
                end = min(cursor + count, top_start)
                idxs = list(range(cursor, end))
                while len(idxs) < count:
                    idxs.append(max(0, top_start - 1))
                mapping[key] = idxs
                cursor = end
    else:
        # Proportional mapping across [0..num_src_layers-1]
        pos = 0
        for key, count in zip(ordered_keys, ordered_counts):
            idxs = []
            for _ in range(count):
                src_idx = min(num_src_layers - 1, int(pos * num_src_layers / total_needed))
                idxs.append(src_idx)
                pos += 1
            mapping[key] = idxs
    return mapping


@torch.no_grad()
def _copy_linear_params(dst: nn.Linear, src: nn.Linear) -> None:
    if (dst.bias is None) != (src.bias is None):
        raise ValueError(
            f"Bias presence mismatch during weight copy: dst.bias={'present' if dst.bias is not None else 'None'} "
            f"vs src.bias={'present' if src.bias is not None else 'None'}"
        )
    dst.weight.copy_(src.weight)
    if dst.bias is not None and src.bias is not None:
        dst.bias.copy_(src.bias)


@torch.no_grad()
def _copy_native_block(dst: TransformerBlock, src: TransformerBlock) -> None:
    dst.input_layernorm.weight.copy_(src.input_layernorm.weight)
    dst.post_attention_layernorm.weight.copy_(src.post_attention_layernorm.weight)
    _copy_linear_params(dst.self_attn.q_proj, src.self_attn.q_proj)  # type: ignore[arg-type]
    _copy_linear_params(dst.self_attn.k_proj, src.self_attn.k_proj)  # type: ignore[arg-type]
    _copy_linear_params(dst.self_attn.v_proj, src.self_attn.v_proj)  # type: ignore[arg-type]
    _copy_linear_params(dst.self_attn.o_proj, src.self_attn.o_proj)  # type: ignore[arg-type]
    if dst.self_attn.q_norm is not None and src.self_attn.q_norm is not None:
        dst.self_attn.q_norm.weight.copy_(src.self_attn.q_norm.weight)
    if dst.self_attn.k_norm is not None and src.self_attn.k_norm is not None:
        dst.self_attn.k_norm.weight.copy_(src.self_attn.k_norm.weight)
    _copy_linear_params(dst.mlp.gate_proj, src.mlp.gate_proj)  # type: ignore[arg-type]
    _copy_linear_params(dst.mlp.up_proj, src.mlp.up_proj)  # type: ignore[arg-type]
    _copy_linear_params(dst.mlp.down_proj, src.mlp.down_proj)  # type: ignore[arg-type]


@torch.no_grad()
def _copy_hf_decoder_layer(dst: TransformerBlock, src_layer: nn.Module) -> None:
    """Copy a Hugging Face LLaMA/Qwen2/Qwen3 decoder layer into a native RecGen TransformerBlock."""
    dst.input_layernorm.weight.copy_(src_layer.input_layernorm.weight)
    dst.post_attention_layernorm.weight.copy_(src_layer.post_attention_layernorm.weight)

    src_attn = src_layer.self_attn
    _copy_linear_params(dst.self_attn.q_proj, src_attn.q_proj)  # type: ignore[arg-type]
    _copy_linear_params(dst.self_attn.k_proj, src_attn.k_proj)  # type: ignore[arg-type]
    _copy_linear_params(dst.self_attn.v_proj, src_attn.v_proj)  # type: ignore[arg-type]
    _copy_linear_params(dst.self_attn.o_proj, src_attn.o_proj)  # type: ignore[arg-type]
    if dst.self_attn.q_norm is not None and hasattr(src_attn, "q_norm") and src_attn.q_norm is not None:
        dst.self_attn.q_norm.weight.copy_(src_attn.q_norm.weight)
    if dst.self_attn.k_norm is not None and hasattr(src_attn, "k_norm") and src_attn.k_norm is not None:
        dst.self_attn.k_norm.weight.copy_(src_attn.k_norm.weight)

    src_mlp = src_layer.mlp
    _copy_linear_params(dst.mlp.gate_proj, src_mlp.gate_proj)  # type: ignore[arg-type]
    _copy_linear_params(dst.mlp.up_proj, src_mlp.up_proj)  # type: ignore[arg-type]
    _copy_linear_params(dst.mlp.down_proj, src_mlp.down_proj)  # type: ignore[arg-type]


def apply_freeze_and_lora(
    recgen: RecGenModel,
    spec: ConversionSpec,
) -> tuple[int, int]:
    """Apply LoRA to coarse backbone F^(L) and enforce dense/MoE parameter freezing.

    Returns:
        (lora_wrapped_count, moe_frozen_param_count)
    """
    top_enc = recgen.encoders[-1]
    lora_wrapped = 0
    if spec.lora.enabled:
        if spec.lora.rank <= 0:
            raise ValueError(f"LoRA enabled with invalid rank={spec.lora.rank}; rank must be > 0.")
        if not hasattr(top_enc, "inject_lora"):
            raise ValueError(
                f"Top encoder {type(top_enc).__name__} does not support LoRA injection."
            )
        lora_wrapped = top_enc.inject_lora(spec.lora, freeze_base=spec.freeze_coarse_backbone)
        if lora_wrapped == 0 and not any(isinstance(m, LoRALinear) for m in top_enc.modules()):
            raise ValueError(
                f"LoRA enabled with target_modules={spec.lora.target_modules} but wrapped 0 modules."
            )
    elif spec.freeze_coarse_backbone:
        for p in top_enc.parameters():
            p.requires_grad_(False)

    # Keep top encoder output RMSNorm (and inter-loop RMSNorm if looped) trainable for boundary gain calibration.
    if spec.unfreeze_top_norm:
        top_norm = getattr(top_enc, "norm", None)
        if isinstance(top_norm, RMSNorm):
            top_norm.weight.requires_grad_(True)
        top_loop_norm = getattr(top_enc, "loop_norm", None)
        if isinstance(top_loop_norm, RMSNorm):
            top_loop_norm.weight.requires_grad_(True)

    if spec.freeze_embeddings:
        for p in recgen.dec_embed.parameters():
            p.requires_grad_(False)
        for p in recgen.enc_embed.parameters():
            p.requires_grad_(False)
    if spec.freeze_lm_head:
        for p in recgen.lm_head.parameters():
            p.requires_grad_(False)

    moe_frozen = 0
    if spec.moe_freeze_policy.enabled:
        for name, param in recgen.named_parameters():
            if spec.moe_freeze_policy.train_router_gates and (
                name.endswith(".gate.weight") or ".router." in name
            ):
                param.requires_grad_(True)
            elif spec.moe_freeze_policy.should_freeze(name):
                param.requires_grad_(False)
                moe_frozen += param.numel()

    return lora_wrapped, moe_frozen


def _build_report(
    recgen: RecGenModel,
    source_architecture: str,
    source_num_layers: int,
    layer_mapping: dict[str, list[int]],
    lora_wrapped: int,
    moe_frozen: int,
) -> ConversionReport:
    total = sum(p.numel() for p in recgen.parameters())
    trainable = sum(p.numel() for p in recgen.parameters() if p.requires_grad)
    return ConversionReport(
        source_architecture=source_architecture,
        source_num_layers=source_num_layers,
        meta_block_size=recgen.meta_block_size,
        encoder_layer_counts=tuple(e.num_layers for e in recgen.config.encoders),
        decoder_layer_counts=tuple(d.num_layers for d in recgen.config.decoders),
        layer_mapping=layer_mapping,
        lora_wrapped_modules=lora_wrapped,
        total_params=total,
        trainable_params=trainable,
        frozen_params=total - trainable,
        moe_frozen_params=moe_frozen,
    )


def convert_from_toy_transformer(
    teacher: VanillaCausalLM,
    spec: ConversionSpec | None = None,
) -> tuple[RecGenModel, ConversionReport]:
    """Convert a native `VanillaCausalLM` into a weight-transplanted `RecGenModel`."""
    spec = spec or ConversionSpec()
    src_cfg = teacher.block_cfg
    enc_counts, dec_counts = spec.resolve_layer_split(src_cfg.num_layers)
    early_k = int(spec.early_token_layers)
    if early_k < 0:
        raise ValueError(f"early_token_layers must be >= 0, got {early_k}")
    if early_k >= dec_counts[0]:
        raise ValueError(
            f"early_token_layers ({early_k}) must be < decoder_layers[0] ({dec_counts[0]}) so deep decoder has >= 1 layer."
        )
    if early_k > src_cfg.num_layers:
        raise ValueError(f"early_token_layers ({early_k}) exceeds source num_layers ({src_cfg.num_layers}).")
    deep_dec_counts = (dec_counts[0] - early_k, *dec_counts[1:])
    prefix_lengths = spec.resolve_prefix_lengths()
    L = len(spec.chunk_sizes)

    enc_cfgs = tuple(
        TransformerBlockConfig(
            hidden_size=src_cfg.hidden_size,
            intermediate_size=src_cfg.intermediate_size,
            num_layers=n_l,
            num_attention_heads=src_cfg.num_attention_heads,
            num_key_value_heads=src_cfg.num_key_value_heads,
            head_dim=src_cfg.head_dim,
            rms_norm_eps=src_cfg.rms_norm_eps,
            rope_theta=src_cfg.rope_theta,
            partial_rotary_factor=src_cfg.partial_rotary_factor,
            max_position_embeddings=src_cfg.max_position_embeddings,
            attention_bias=src_cfg.attention_bias,
            qk_norm=src_cfg.qk_norm,
            mlp_bias=src_cfg.mlp_bias,
        )
        for n_l in enc_counts
    )
    dec_cfgs = tuple(
        TransformerBlockConfig(
            hidden_size=src_cfg.hidden_size,
            intermediate_size=src_cfg.intermediate_size,
            num_layers=n_l,
            num_attention_heads=src_cfg.num_attention_heads,
            num_key_value_heads=src_cfg.num_key_value_heads,
            head_dim=src_cfg.head_dim,
            rms_norm_eps=src_cfg.rms_norm_eps,
            rope_theta=src_cfg.rope_theta,
            partial_rotary_factor=src_cfg.partial_rotary_factor,
            max_position_embeddings=max(256, prefix_lengths[i] + spec.decoder_overlap_tokens + spec.chunk_sizes[i] + 16),
            attention_bias=src_cfg.attention_bias,
            qk_norm=src_cfg.qk_norm,
            mlp_bias=src_cfg.mlp_bias,
        )
        for i, n_l in enumerate(deep_dec_counts)
    )

    p_cfg = RecGenConfig(
        vocab_size=teacher.vocab_size,
        chunk_sizes=spec.chunk_sizes,
        converter_prefix_lengths=prefix_lengths,
        chunker_types=tuple("linear" for _ in range(L)),
        encoder_embed_dim=src_cfg.hidden_size,
        decoder_embed_dim=src_cfg.hidden_size,
        encoders=(*enc_cfgs[:-1], spec.configure_top_encoder(enc_cfgs[-1])),
        encoder_tap_layers=spec.encoder_tap_layers,
        mtp_draft_steps=spec.mtp_draft_steps,
        mtp_hidden_dim=spec.mtp_hidden_dim,
        decoders=dec_cfgs,
        tie_word_embeddings=teacher.tie_word_embeddings,
        tie_encoder_decoder_embeddings=True,
        use_token_adapter=True,
        token_adapter_type=spec.token_adapter_type,
        token_adapter_hidden_dim=spec.token_adapter_hidden_dim,
        decoder_overlap_tokens=spec.decoder_overlap_tokens,
        early_token_layers=early_k,
        use_token_feedback=spec.use_token_feedback,
        grounded_l1_recgen=spec.grounded_l1_recgen,
        recursive_loss_weight=spec.recursive_loss_weight,
        rms_norm_eps=src_cfg.rms_norm_eps,
        lora=spec.lora,
        backbone_mode="native",
        source_model_name="VanillaCausalLM",
    )

    recgen = RecGenModel(p_cfg).to(
        device=teacher.embed_tokens.weight.device, dtype=teacher.embed_tokens.weight.dtype
    )

    layer_mapping = _compute_layer_assignments(src_cfg.num_layers, enc_counts, dec_counts)
    if early_k > 0:
        layer_mapping["early_dec_1"] = list(range(early_k))
        layer_mapping["dec_1"] = layer_mapping["dec_1"][early_k:]

    with torch.no_grad():
        recgen.dec_embed.weight.copy_(teacher.embed_tokens.weight)
        if not p_cfg.tie_word_embeddings:
            recgen.lm_head.weight.copy_(teacher.lm_head.weight)
        if isinstance(teacher.model.norm, nn.Module) and hasattr(teacher.model.norm, "weight"):
            recgen.final_norm.weight.copy_(teacher.model.norm.weight)

        for lvl_idx in range(L):
            enc_stack: CausalTransformerStack = recgen.encoders[lvl_idx]  # type: ignore[assignment]
            for dst_i, src_i in enumerate(layer_mapping[f"enc_{lvl_idx + 1}"]):
                _copy_native_block(enc_stack.layers[dst_i], teacher.model.layers[src_i])

            dec_stack: CausalTransformerStack = recgen.decoders[lvl_idx]  # type: ignore[assignment]
            for dst_i, src_i in enumerate(layer_mapping[f"dec_{lvl_idx + 1}"]):
                _copy_native_block(dec_stack.layers[dst_i], teacher.model.layers[src_i])

        if early_k > 0 and recgen.early_token_decoder is not None:
            for dst_i, src_i in enumerate(layer_mapping["early_dec_1"]):
                _copy_native_block(recgen.early_token_decoder.layers[dst_i], teacher.model.layers[src_i])

    recgen.init_bridges_manifold_preserving(boundary_biased=spec.boundary_biased_chunker)
    lora_wrapped, moe_frozen = apply_freeze_and_lora(recgen, spec)
    report = _build_report(
        recgen,
        source_architecture="VanillaCausalLM",
        source_num_layers=src_cfg.num_layers,
        layer_mapping=layer_mapping,
        lora_wrapped=lora_wrapped,
        moe_frozen=moe_frozen,
    )
    return recgen, report


class HFHybridBackboneWrapper(nn.Module):
    """Adapter wrapping a Hugging Face hybrid/MoE text model (Qwen3.5, Qwen4-35B-A3B) as F^(L).

    Allows RecGen to treat a pretrained hybrid DeltaNet + Full-Attention + MoE stack as the
    coarsest context encoder F^(L) without re-implementing custom SSM/MoE kernels, while
    supporting native HF hybrid caches (`HFHybridCacheAdapter`), LoRA injection, and eval-mode
    isolation for frozen base weights.
    """

    def __init__(self, hf_text_backbone: nn.Module, hidden_size: int, num_layers: int) -> None:
        super().__init__()
        self.backbone = hf_text_backbone
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self._freeze_base: bool = False

    def create_cache(self) -> HFHybridCacheAdapter:
        return HFHybridCacheAdapter()

    def inject_lora(self, lora_cfg: LoRAConfig, freeze_base: bool = True) -> int:
        if not lora_cfg.enabled:
            return 0
        if lora_cfg.rank <= 0:
            raise ValueError(f"LoRAConfig.rank must be > 0 when enabled, got {lora_cfg.rank}")
        targets = set(lora_cfg.target_modules)
        to_wrap: list[tuple[nn.Module, str, nn.Linear]] = []
        existing_lora: list[LoRALinear] = []
        for mod in self.backbone.modules():
            for child_name, child in list(mod._modules.items()):
                if child_name in targets:
                    if isinstance(child, nn.Linear):
                        to_wrap.append((mod, child_name, child))
                    elif isinstance(child, LoRALinear):
                        existing_lora.append(child)
        if not to_wrap and not existing_lora:
            raise ValueError(
                f"Hybrid LoRA target_modules {tuple(lora_cfg.target_modules)} matched zero Linear projections."
            )
        self._freeze_base = freeze_base
        if freeze_base:
            lora_param_ids = {id(p) for m in existing_lora for p in (m.lora_a, m.lora_b)}
            for p in self.backbone.parameters():
                if id(p) not in lora_param_ids:
                    p.requires_grad_(False)
            self.backbone.eval()
        wrapped = 0
        for parent, child_name, child in to_wrap:
            setattr(
                parent,
                child_name,
                LoRALinear(
                    base=child,
                    rank=lora_cfg.rank,
                    alpha=lora_cfg.alpha,
                    dropout=lora_cfg.dropout,
                    freeze_base=freeze_base,
                ),
            )
            wrapped += 1
        return wrapped

    @torch.no_grad()
    def merge_lora(self) -> int:
        merged = 0
        for mod in self.backbone.modules():
            for child_name, child in list(mod._modules.items()):
                if isinstance(child, LoRALinear):
                    mod._modules[child_name] = child.merge_to_linear()
                    merged += 1
        return merged

    def train(self, mode: bool = True) -> "HFHybridBackboneWrapper":
        super().train(mode)
        if self._freeze_base and mode:
            self.backbone.eval()
            for mod in self.backbone.modules():
                if isinstance(mod, LoRALinear):
                    mod.dropout.train(mode)
        return self

    def forward(
        self,
        x: torch.Tensor,
        past_kv: Any = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, Any]:
        adapter: HFHybridCacheAdapter | None = None
        inner_past: Any = None
        if use_cache:
            if isinstance(past_kv, HFHybridCacheAdapter):
                adapter = past_kv
                inner_past = adapter.inner
            elif past_kv is None:
                adapter = self.create_cache()
                inner_past = None
            else:
                raise TypeError(
                    f"HFHybridBackboneWrapper expects HFHybridCacheAdapter or None for past_kv, got {type(past_kv).__name__}"
                )
        outputs = self.backbone(
            inputs_embeds=x,
            past_key_values=inner_past,
            use_cache=use_cache,
            return_dict=True,
        )
        if use_cache and adapter is not None:
            adapter.update_from_hf(outputs.past_key_values, int(x.shape[1]))
            return outputs.last_hidden_state, adapter
        return outputs.last_hidden_state, None


@torch.no_grad()
def _copy_hf_final_norm(dst_norm: RMSNorm, src_norm: nn.Module) -> bool:
    """Copy HF final RMSNorm weights, detecting offset-RMSNorm (`1 + weight`) via direct parity probe."""
    src_w = src_norm.weight.detach()
    is_offset = False
    try:
        probe = torch.ones((1, 1, src_w.shape[0]), device=src_w.device, dtype=src_w.dtype)
        out = src_norm(probe).float().view(-1)
        err_std = (out - src_w.float()).abs().max().item()
        err_off = (out - (1.0 + src_w.float())).abs().max().item()
        if err_off + 1e-3 < err_std:
            is_offset = True
    except Exception:
        norm_name = type(src_norm).__name__.lower()
        if "qwen3_5" in norm_name or "qwen3next" in norm_name or "gemma" in norm_name:
            is_offset = True
    if is_offset:
        dst_norm.weight.copy_((1.0 + src_w.float()).to(dst_norm.weight.dtype))
    else:
        dst_norm.weight.copy_(src_w.to(dst_norm.weight.dtype))
    return is_offset


def _extract_hf_text_config(hf_cfg: Any) -> Any:
    return getattr(hf_cfg, "text_config", hf_cfg)


def convert_from_hf_causal_lm(
    hf_model: nn.Module,
    spec: ConversionSpec | None = None,
) -> tuple[RecGenModel, ConversionReport]:
    """Convert a Hugging Face CausalLM (Qwen3, Qwen2, LLaMA) into a native `RecGenModel`.

    For hybrid models (Qwen3.5 / Qwen4 with linear_attention / MoE layers), wraps the pretrained
    text backbone inside `HFHybridBackboneWrapper` as coarsest F^(L) and applies `MoEFreezePolicy`.
    """
    spec = spec or ConversionSpec()
    hf_cfg = hf_model.config
    txt_cfg = _extract_hf_text_config(hf_cfg)
    model_type = getattr(txt_cfg, "model_type", getattr(hf_cfg, "model_type", "unknown"))

    # Locate inner text model (handles both Qwen3ForCausalLM and Qwen3_5ForConditionalGeneration).
    inner = getattr(hf_model, "model", hf_model)
    if hasattr(inner, "language_model"):
        inner = inner.language_model

    layer_types = getattr(txt_cfg, "layer_types", None) or []
    is_hybrid = any(lt != "full_attention" for lt in layer_types) or "moe" in str(model_type).lower()

    hidden_size = int(txt_cfg.hidden_size)
    intermediate_size = int(getattr(txt_cfg, "intermediate_size", hidden_size * 4))
    phys_layers = int(txt_cfg.num_hidden_layers)
    num_loops = int(getattr(txt_cfg, "num_loops", 1) or 1)
    if num_loops < 1:
        raise ValueError(f"num_loops must be >= 1, got {num_loops}")
    skip_loop_norm = bool(getattr(txt_cfg, "skip_loop_final_norm", False))
    num_layers = phys_layers * num_loops
    num_heads = int(txt_cfg.num_attention_heads)
    num_kv_heads = int(getattr(txt_cfg, "num_key_value_heads", num_heads) or num_heads)
    raw_head_dim = getattr(txt_cfg, "head_dim", None)
    head_dim = int(raw_head_dim) if raw_head_dim is not None else (hidden_size // num_heads)
    rms_eps = float(getattr(txt_cfg, "rms_norm_eps", 1e-6))
    vocab_size = int(txt_cfg.vocab_size)
    tie_emb = bool(getattr(txt_cfg, "tie_word_embeddings", False))

    rope_params = getattr(txt_cfg, "rope_parameters", None) or {}
    rope_scaling = getattr(txt_cfg, "rope_scaling", None)
    if not is_hybrid:
        rope_type = rope_params.get("rope_type") if isinstance(rope_params, dict) else None
        if rope_type is None and isinstance(rope_scaling, dict):
            rope_type = rope_scaling.get("rope_type") or rope_scaling.get("type")
        if rope_type not in (None, "default"):
            raise ValueError(
                f"Unsupported non-default RoPE scaling '{rope_type}' for native RecGen stack conversion."
            )
        hidden_act = getattr(txt_cfg, "hidden_act", "silu")
        if hidden_act not in (None, "silu"):
            raise ValueError(
                f"Unsupported hidden_act '{hidden_act}' for native RecGen SwiGLU stack (expected 'silu')."
            )

    rope_theta = float(
        rope_params.get("rope_theta", getattr(txt_cfg, "rope_theta", 10_000.0))
    )
    partial_rotary = float(
        rope_params.get("partial_rotary_factor", getattr(txt_cfg, "partial_rotary_factor", 1.0))
    )
    max_pos = int(getattr(txt_cfg, "max_position_embeddings", 32_768))
    attn_dropout = float(getattr(txt_cfg, "attention_dropout", 0.0) or 0.0)

    first_attn = getattr(inner.layers[0], "self_attn", None)
    first_mlp = getattr(inner.layers[0], "mlp", None)
    has_attn_bias = bool(getattr(txt_cfg, "attention_bias", False))
    has_o_proj_bias = False
    has_mlp_bias = bool(getattr(txt_cfg, "mlp_bias", False))
    if first_attn is not None and hasattr(first_attn, "q_proj"):
        has_attn_bias = first_attn.q_proj.bias is not None
    if first_attn is not None and hasattr(first_attn, "o_proj"):
        has_o_proj_bias = first_attn.o_proj.bias is not None
    if first_mlp is not None and hasattr(first_mlp, "gate_proj"):
        has_mlp_bias = first_mlp.gate_proj.bias is not None
    has_qk_norm = first_attn is not None and hasattr(first_attn, "q_norm") and first_attn.q_norm is not None

    enc_counts, dec_counts = spec.resolve_layer_split(num_layers)
    if is_hybrid:
        enc_counts = (*enc_counts[:-1], num_layers)
    early_k = int(spec.early_token_layers)
    if early_k < 0:
        raise ValueError(f"early_token_layers must be >= 0, got {early_k}")
    if early_k >= dec_counts[0]:
        raise ValueError(
            f"early_token_layers ({early_k}) must be < decoder_layers[0] ({dec_counts[0]}) so deep decoder has >= 1 layer."
        )
    if early_k > num_layers:
        raise ValueError(f"early_token_layers ({early_k}) exceeds source num_layers ({num_layers}).")
    deep_dec_counts = (dec_counts[0] - early_k, *dec_counts[1:])
    prefix_lengths = spec.resolve_prefix_lengths()
    L = len(spec.chunk_sizes)

    def _make_blk_cfg(
        n_l: int,
        max_p: int,
        *,
        physical_layers: int | None = None,
        loop_norm_every: int | None = None,
    ) -> TransformerBlockConfig:
        return TransformerBlockConfig(
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_layers=n_l,
            physical_layers=physical_layers,
            loop_norm_every=loop_norm_every,
            num_attention_heads=num_heads,
            num_key_value_heads=num_kv_heads,
            head_dim=head_dim,
            rms_norm_eps=rms_eps,
            rope_theta=rope_theta,
            partial_rotary_factor=partial_rotary,
            max_position_embeddings=max_p,
            attention_bias=has_attn_bias,
            o_proj_bias=has_o_proj_bias,
            qk_norm=has_qk_norm,
            mlp_bias=has_mlp_bias,
            dropout=attn_dropout,
        )

    enc_cfgs_list: list[TransformerBlockConfig] = []
    for i, n_l in enumerate(enc_counts):
        if i == L - 1 and not is_hybrid and num_loops > 1 and n_l > phys_layers:
            enc_cfgs_list.append(
                _make_blk_cfg(
                    n_l,
                    max_pos,
                    physical_layers=phys_layers,
                    loop_norm_every=(None if skip_loop_norm else phys_layers),
                )
            )
        else:
            enc_cfgs_list.append(_make_blk_cfg(n_l, max_pos))
    enc_cfgs = tuple(enc_cfgs_list)
    dec_cfgs = tuple(
        _make_blk_cfg(n_l, max(256, prefix_lengths[i] + spec.decoder_overlap_tokens + spec.chunk_sizes[i] + 16))
        for i, n_l in enumerate(deep_dec_counts)
    )

    p_cfg = RecGenConfig(
        vocab_size=vocab_size,
        chunk_sizes=spec.chunk_sizes,
        converter_prefix_lengths=prefix_lengths,
        chunker_types=tuple("linear" for _ in range(L)),
        encoder_embed_dim=hidden_size,
        decoder_embed_dim=hidden_size,
        encoders=(*enc_cfgs[:-1], spec.configure_top_encoder(enc_cfgs[-1])),
        encoder_tap_layers=spec.encoder_tap_layers,
        mtp_draft_steps=spec.mtp_draft_steps,
        mtp_hidden_dim=spec.mtp_hidden_dim,
        decoders=dec_cfgs,
        tie_word_embeddings=tie_emb,
        tie_encoder_decoder_embeddings=True,
        use_token_adapter=True,
        token_adapter_type=spec.token_adapter_type,
        token_adapter_hidden_dim=spec.token_adapter_hidden_dim,
        decoder_overlap_tokens=spec.decoder_overlap_tokens,
        early_token_layers=early_k,
        use_token_feedback=spec.use_token_feedback,
        grounded_l1_recgen=spec.grounded_l1_recgen,
        recursive_loss_weight=spec.recursive_loss_weight,
        rms_norm_eps=rms_eps,
        lora=spec.lora,
        backbone_mode="hf_hybrid" if is_hybrid else "native",
        source_model_name=getattr(hf_cfg, "_name_or_path", str(model_type)),
    )

    ref_param = next(hf_model.parameters())
    if is_hybrid:
        wrapped_inner = copy.deepcopy(inner) if spec.clone_hybrid_backbone else inner
        top_override: nn.Module | None = HFHybridBackboneWrapper(
            wrapped_inner, hidden_size=hidden_size, num_layers=num_layers
        )
    else:
        top_override = None

    recgen = RecGenModel(p_cfg, top_encoder_override=top_override).to(
        device=ref_param.device, dtype=ref_param.dtype
    )

    if is_hybrid:
        layer_mapping: dict[str, list[int]] = {f"enc_{i + 1}": [] for i in range(L - 1)}
        layer_mapping[f"enc_{L}"] = list(range(num_layers))
        for i in range(L - 1, -1, -1):
            layer_mapping[f"dec_{i + 1}"] = []
    else:
        if (
            early_k > 0
            and (sum(enc_counts) + sum(dec_counts) > num_layers)
            and (sum(enc_counts) + sum(deep_dec_counts) <= num_layers)
        ):
            layer_mapping = _compute_layer_assignments(num_layers, enc_counts, deep_dec_counts)
            layer_mapping["early_dec_1"] = list(range(early_k))
        else:
            layer_mapping = _compute_layer_assignments(num_layers, enc_counts, dec_counts)
            if early_k > 0:
                layer_mapping["early_dec_1"] = list(range(early_k))
                layer_mapping["dec_1"] = layer_mapping["dec_1"][early_k:]

    with torch.no_grad():
        recgen.dec_embed.weight.copy_(inner.embed_tokens.weight)
        if not tie_emb and hasattr(hf_model, "lm_head") and hf_model.lm_head is not None:
            recgen.lm_head.weight.copy_(hf_model.lm_head.weight)
        if hasattr(inner, "norm") and hasattr(inner.norm, "weight"):
            _copy_hf_final_norm(recgen.final_norm, inner.norm)

        if not is_hybrid:
            src_phys = len(inner.layers)
            for lvl_idx in range(L):
                enc_stack: CausalTransformerStack = recgen.encoders[lvl_idx]  # type: ignore[assignment]
                enc_indices = layer_mapping[f"enc_{lvl_idx + 1}"][: len(enc_stack.layers)]
                for dst_i, src_i in enumerate(enc_indices):
                    _copy_hf_decoder_layer(enc_stack.layers[dst_i], inner.layers[src_i % src_phys])
                if enc_stack.loop_norm is not None and hasattr(inner, "norm") and hasattr(inner.norm, "weight"):
                    _copy_hf_final_norm(enc_stack.loop_norm, inner.norm)

                dec_stack: CausalTransformerStack = recgen.decoders[lvl_idx]  # type: ignore[assignment]
                for dst_i, src_i in enumerate(layer_mapping[f"dec_{lvl_idx + 1}"]):
                    _copy_hf_decoder_layer(dec_stack.layers[dst_i], inner.layers[src_i % src_phys])

            if early_k > 0 and recgen.early_token_decoder is not None:
                for dst_i, src_i in enumerate(layer_mapping["early_dec_1"]):
                    _copy_hf_decoder_layer(recgen.early_token_decoder.layers[dst_i], inner.layers[src_i % src_phys])

    recgen.init_bridges_manifold_preserving(boundary_biased=spec.boundary_biased_chunker)
    lora_wrapped, moe_frozen = apply_freeze_and_lora(recgen, spec)
    report = _build_report(
        recgen,
        source_architecture=str(model_type),
        source_num_layers=num_layers,
        layer_mapping=layer_mapping,
        lora_wrapped=lora_wrapped,
        moe_frozen=moe_frozen,
    )
    return recgen, report


def inspect_hf_model(model_dir_or_config: str | Path | dict[str, Any]) -> dict[str, Any]:
    """Inspect a local HF model directory's config.json (zero weight loading, CPU-only)."""
    if isinstance(model_dir_or_config, dict):
        raw = model_dir_or_config
    else:
        p = Path(model_dir_or_config)
        cfg_path = p / "config.json" if p.is_dir() else p
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))

    txt = raw.get("text_config", raw)
    model_type = str(txt.get("model_type", raw.get("model_type", "unknown")))
    layer_types: list[str] = txt.get("layer_types") or []
    phys_layers = int(txt["num_hidden_layers"])
    num_loops = int(txt.get("num_loops", 1) or 1)
    num_layers = phys_layers * num_loops
    num_full_attn = (
        sum(1 for t in layer_types if t == "full_attention") * num_loops if layer_types else num_layers
    )
    num_linear_attn = num_layers - num_full_attn
    is_hybrid = num_linear_attn > 0 or "moe" in model_type.lower()
    num_kv_heads = int(txt.get("num_key_value_heads") or txt["num_attention_heads"])
    raw_hd = txt.get("head_dim")
    head_dim = int(raw_hd) if raw_hd is not None else (int(txt["hidden_size"]) // int(txt["num_attention_heads"]))

    stock_bpt = num_full_attn * 2 * num_kv_heads * head_dim * 2  # BF16
    spec_4x4 = ConversionSpec(chunk_sizes=(4, 4))
    enc_counts, dec_counts = spec_4x4.resolve_layer_split(num_layers)
    if is_hybrid:
        enc_counts = (*enc_counts[:-1], num_layers)
        top_full_attn = num_full_attn
    else:
        top_full_attn = enc_counts[-1]
    recgen_bpt_4x4 = (top_full_attn * 2 * num_kv_heads * head_dim * 2) / 16.0

    return {
        "model_type": model_type,
        "architectures": raw.get("architectures", []),
        "hidden_size": int(txt["hidden_size"]),
        "num_hidden_layers": phys_layers,
        "num_loops": num_loops,
        "logical_num_layers": num_layers,
        "num_full_attention_layers": num_full_attn,
        "num_linear_attention_layers": num_linear_attn,
        "num_attention_heads": int(txt["num_attention_heads"]),
        "num_key_value_heads": num_kv_heads,
        "head_dim": head_dim,
        "vocab_size": int(txt["vocab_size"]),
        "is_hybrid": is_hybrid,
        "recommended_backbone_mode": "hf_hybrid" if is_hybrid else "native",
        "recommended_split_4x4": {"encoder_layers": enc_counts, "decoder_layers": dec_counts},
        "stock_kv_bytes_per_token_bf16": stock_bpt,
        "recgen_4x4_recgen_kv_bytes_per_token_bf16": recgen_bpt_4x4,
        "kv_reduction_ratio_4x4": stock_bpt / max(recgen_bpt_4x4, 1.0),
        "stock_128k_kv_gib": stock_bpt * 131_072 / (1024**3),
        "recgen_4x4_128k_kv_gib": recgen_bpt_4x4 * 131_072 / (1024**3),
    }
