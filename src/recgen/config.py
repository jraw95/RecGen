"""Configuration dataclasses and KV-cache math helpers for RecGen."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Literal


def _layer_indices(indices, num_layers: int, name: str) -> tuple[int, ...]:
    indices = tuple(indices)
    if any(type(i) is not int or not 0 <= i < num_layers for i in indices):
        raise ValueError(f"{name} must contain layer indices in [0, {num_layers})")
    if len(set(indices)) != len(indices):
        raise ValueError(f"{name} contains duplicate layers")
    return indices


@dataclass
class TransformerBlockConfig:
    """Configuration for a causal LLaMA/Qwen-style Transformer stack."""

    hidden_size: int
    intermediate_size: int
    num_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int | None = None
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10_000.0
    partial_rotary_factor: float = 1.0
    max_position_embeddings: int = 131_072
    attention_bias: bool = False
    o_proj_bias: bool = False
    qk_norm: bool = False
    mlp_bias: bool = False
    dropout: float = 0.0
    sliding_window: int | None = None
    global_layer_indices: tuple[int, ...] = ()
    physical_layers: int | None = None
    loop_norm_every: int | None = None

    def __post_init__(self) -> None:
        if self.sliding_window is not None and (type(self.sliding_window) is not int or self.sliding_window < 1):
            raise ValueError("sliding_window must be a positive integer")
        self.global_layer_indices = _layer_indices(self.global_layer_indices, self.num_layers, "global_layer_indices")
        if self.hidden_size <= 0 or self.intermediate_size <= 0 or self.num_layers <= 0:
            raise ValueError(
                f"hidden_size ({self.hidden_size}), intermediate_size ({self.intermediate_size}), "
                f"and num_layers ({self.num_layers}) must be positive"
            )
        if self.physical_layers is not None:
            if type(self.physical_layers) is not int or not (1 <= self.physical_layers <= self.num_layers):
                raise ValueError(
                    f"physical_layers ({self.physical_layers}) must be an int in [1, {self.num_layers}]"
                )
        if self.loop_norm_every is not None:
            if type(self.loop_norm_every) is not int or self.loop_norm_every < 1:
                raise ValueError(f"loop_norm_every ({self.loop_norm_every}) must be a positive integer")
        if self.num_attention_heads <= 0 or self.num_key_value_heads <= 0:
            raise ValueError(
                f"num_attention_heads ({self.num_attention_heads}) and "
                f"num_key_value_heads ({self.num_key_value_heads}) must be positive"
            )
        if self.head_dim is None:
            if self.hidden_size % self.num_attention_heads != 0:
                raise ValueError(
                    f"hidden_size ({self.hidden_size}) must be divisible by "
                    f"num_attention_heads ({self.num_attention_heads}) when head_dim is None"
                )
            self.head_dim = self.hidden_size // self.num_attention_heads
        if self.head_dim <= 0:
            raise ValueError(f"head_dim ({self.head_dim}) must be positive")
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError(
                f"num_attention_heads ({self.num_attention_heads}) must be a multiple of "
                f"num_key_value_heads ({self.num_key_value_heads})"
            )
        if not (0.0 < self.partial_rotary_factor <= 1.0):
            raise ValueError("partial_rotary_factor must be in (0, 1]")
        if self.rotary_dim < 2:
            raise ValueError(
                f"head_dim={self.head_dim} with partial_rotary_factor={self.partial_rotary_factor} "
                f"yields rotary_dim={self.rotary_dim} < 2"
            )

    @property
    def effective_physical_layers(self) -> int:
        return self.num_layers if self.physical_layers is None else self.physical_layers

    @property
    def rotary_dim(self) -> int:
        dim = int(self.head_dim * self.partial_rotary_factor)
        return dim - (dim % 2)

    def kv_bytes_per_position(self, dtype_bytes: int = 2) -> int:
        """Exact bytes stored in KV cache for 1 sequence position across all layers."""
        return self.num_layers * 2 * self.num_key_value_heads * self.head_dim * dtype_bytes

    def window_for_layer(self, index: int) -> int | None:
        return None if index in self.global_layer_indices else self.sliding_window

    def retained_kv_bytes(self, positions: int, dtype_bytes: int) -> int:
        per_layer = self.kv_bytes_per_position(dtype_bytes) // self.num_layers
        global_layers = len(self.global_layer_indices)
        local_len = positions if self.sliding_window is None else min(positions, self.sliding_window)
        return per_layer * (global_layers * positions + (self.num_layers - global_layers) * local_len)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TransformerBlockConfig":
        return cls(**data)


@dataclass
class LoRAConfig:
    """Low-Rank Adaptation configuration for converted coarse backbones."""

    enabled: bool = False
    rank: int = 16
    alpha: float = 32.0
    dropout: float = 0.0
    target_modules: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj")

    @property
    def scaling(self) -> float:
        return self.alpha / float(self.rank) if self.rank > 0 else 0.0


@dataclass
class RecGenConfig:
    """Full configuration for an L-level RecGen hierarchical language model.

    Level convention (matching arXiv:2512.20687):
      - `num_levels` = L >= 1.
      - `chunk_sizes` = (C_1, ..., C_L), with meta-block size B = prod(C_l).
      - `encoders[l-1]` is level-l causal context encoder F^(l) operating at rate T / C_{<=l}.
      - `decoders[l-1]` is level-l local causal context decoder G^(l) operating with bounded
        window R_l + C_l - 1 (l=1 is the token-level decoder; l=L is the top latent decoder).
    """

    vocab_size: int
    chunk_sizes: tuple[int, ...] = (4, 4)
    converter_prefix_lengths: tuple[int, ...] = (2, 2)
    chunker_types: tuple[Literal["concat", "linear"], ...] = ("linear", "linear")
    encoder_embed_dim: int = 256
    decoder_embed_dim: int = 256
    encoders: tuple[TransformerBlockConfig, ...] = field(default_factory=tuple)
    decoders: tuple[TransformerBlockConfig, ...] = field(default_factory=tuple)
    tie_word_embeddings: bool = False
    tie_encoder_decoder_embeddings: bool = True
    use_token_adapter: bool = False
    token_adapter_type: Literal["linear", "swiglu_residual"] = "linear"
    token_adapter_hidden_dim: int | None = None
    decoder_overlap_tokens: int = 0
    early_token_layers: int = 0
    use_token_feedback: bool = False
    grounded_l1_recgen: bool = False
    recursive_loss_weight: float = 0.3
    rms_norm_eps: float = 1e-6
    lora: LoRAConfig = field(default_factory=LoRAConfig)
    backbone_mode: Literal["native", "hf_hybrid"] = "native"
    source_model_name: str | None = None
    encoder_tap_layers: tuple[int, ...] = ()
    mtp_draft_steps: int = 0
    mtp_hidden_dim: int | None = None

    def __post_init__(self) -> None:
        self.chunk_sizes = tuple(int(c) for c in self.chunk_sizes)
        self.converter_prefix_lengths = tuple(int(r) for r in self.converter_prefix_lengths)
        self.chunker_types = tuple(self.chunker_types)  # type: ignore[assignment]
        self.encoders = tuple(
            e if isinstance(e, TransformerBlockConfig) else TransformerBlockConfig(**e)
            for e in self.encoders
        )
        self.decoders = tuple(
            d if isinstance(d, TransformerBlockConfig) else TransformerBlockConfig(**d)
            for d in self.decoders
        )
        if isinstance(self.lora, dict):
            self.lora = LoRAConfig(**self.lora)

        L = len(self.chunk_sizes)
        if L < 1:
            raise ValueError("RecGen requires at least 1 hierarchy level (L >= 1).")
        if any(c < 1 for c in self.chunk_sizes):
            raise ValueError(f"All chunk_sizes must be >= 1, got {self.chunk_sizes}")
        if len(self.converter_prefix_lengths) != L:
            raise ValueError(
                f"converter_prefix_lengths length ({len(self.converter_prefix_lengths)}) "
                f"must match num_levels ({L})"
            )
        if any(r < 1 for r in self.converter_prefix_lengths):
            raise ValueError(
                f"All converter_prefix_lengths must be >= 1, got {self.converter_prefix_lengths}"
            )
        if len(self.chunker_types) != L:
            raise ValueError(
                f"chunker_types length ({len(self.chunker_types)}) must match num_levels ({L})"
            )
        if len(self.encoders) != L or len(self.decoders) != L:
            raise ValueError(
                f"encoders ({len(self.encoders)}) and decoders ({len(self.decoders)}) "
                f"must both have length num_levels ({L})"
            )

        self.encoder_tap_layers = _layer_indices(self.encoder_tap_layers, self.encoders[-1].num_layers, "encoder_tap_layers")
        if self.encoder_tap_layers and (L != 1 or self.converter_prefix_lengths[0] % len(self.encoder_tap_layers)):
            raise ValueError("encoder_tap_layers requires L=1 and an equal number of prefix slots per tap")
        if self.backbone_mode == "hf_hybrid" and (self.encoder_tap_layers or self.encoders[-1].sliding_window is not None):
            raise ValueError("Encoder taps and custom attention windows require a native top encoder")
        if type(self.mtp_draft_steps) is not int or not 0 <= self.mtp_draft_steps < self.chunk_sizes[0]:
            raise ValueError("mtp_draft_steps must be an integer between zero and chunk_sizes[0] - 1")
        if self.mtp_draft_steps and L != 1:
            raise ValueError("In-block MTP requires L=1")
        if self.mtp_hidden_dim is not None and (type(self.mtp_hidden_dim) is not int or self.mtp_hidden_dim < 1):
            raise ValueError("mtp_hidden_dim must be a positive integer")

        # Validate inter-level dimensions.
        prev_enc_dim = self.encoder_embed_dim
        for lvl_idx in range(L):
            enc_dim = self.encoders[lvl_idx].hidden_size
            c_l = self.chunk_sizes[lvl_idx]
            if self.chunker_types[lvl_idx] == "concat" and prev_enc_dim * c_l != enc_dim:
                raise ValueError(
                    f"Level {lvl_idx + 1} concat chunker requires C_l * D_{{l-1}} == D_l "
                    f"({c_l} * {prev_enc_dim} != {enc_dim})"
                )
            prev_enc_dim = enc_dim

        if self.decoders[0].hidden_size != self.decoder_embed_dim:
            raise ValueError(
                f"Level-1 decoder hidden_size ({self.decoders[0].hidden_size}) must equal "
                f"decoder_embed_dim ({self.decoder_embed_dim})"
            )
        for lvl_idx in range(1, L):
            if self.decoders[lvl_idx].hidden_size != self.encoders[lvl_idx - 1].hidden_size:
                raise ValueError(
                    f"Level-{lvl_idx + 1} decoder hidden_size ({self.decoders[lvl_idx].hidden_size}) "
                    f"must equal Level-{lvl_idx} encoder hidden_size ({self.encoders[lvl_idx - 1].hidden_size})"
                )
        if self.tie_encoder_decoder_embeddings and self.encoder_embed_dim != self.decoder_embed_dim:
            raise ValueError(
                "tie_encoder_decoder_embeddings=True requires "
                f"encoder_embed_dim ({self.encoder_embed_dim}) == "
                f"decoder_embed_dim ({self.decoder_embed_dim})"
            )
        if self.token_adapter_type not in ("linear", "swiglu_residual"):
            raise ValueError(
                f"token_adapter_type must be 'linear' or 'swiglu_residual', got {self.token_adapter_type!r}"
            )
        if self.token_adapter_hidden_dim is not None and self.token_adapter_hidden_dim <= 0:
            raise ValueError(
                f"token_adapter_hidden_dim must be positive when set, got {self.token_adapter_hidden_dim}"
            )
        if self.decoder_overlap_tokens < 0 or self.decoder_overlap_tokens > self.chunk_sizes[0]:
            raise ValueError(
                f"decoder_overlap_tokens ({self.decoder_overlap_tokens}) must be in [0, chunk_sizes[0]={self.chunk_sizes[0]}]"
            )
        if self.decoder_overlap_tokens > 0 and L != 1:
            raise ValueError(
                f"decoder_overlap_tokens > 0 currently requires L=1, got L={L}"
            )
        if self.early_token_layers < 0:
            raise ValueError(f"early_token_layers must be >= 0, got {self.early_token_layers}")

    @property
    def num_levels(self) -> int:
        return len(self.chunk_sizes)

    @property
    def meta_block_size(self) -> int:
        return math.prod(self.chunk_sizes)

    def cumulative_compression(self, level_1based: int) -> int:
        """C_{<=l} = prod_{k=1..l} C_k."""
        if not (1 <= level_1based <= self.num_levels):
            raise ValueError(f"level_1based must be in [1, {self.num_levels}]")
        return math.prod(self.chunk_sizes[:level_1based])

    def theoretical_global_kv_bytes(
        self,
        seq_len: int,
        mode: Literal["recgen", "hiergen"] = "recgen",
        batch_size: int = 1,
        dtype_bytes: int = 2,
    ) -> int:
        """Exact global KV cache bytes after encoding `seq_len` tokens."""
        total = 0
        if mode == "recgen":
            n_top = seq_len // self.meta_block_size
            total = batch_size * self.encoders[-1].retained_kv_bytes(n_top, dtype_bytes)
        elif mode == "hiergen":
            encoded_len = (seq_len // self.meta_block_size) * self.meta_block_size
            for lvl_idx, enc_cfg in enumerate(self.encoders):
                n_units = encoded_len // self.cumulative_compression(lvl_idx + 1)
                total += batch_size * enc_cfg.retained_kv_bytes(n_units, dtype_bytes)
        else:
            raise ValueError(f"Unknown mode: {mode}")
        return total

    def theoretical_peak_local_kv_bytes(
        self,
        batch_size: int = 1,
        dtype_bytes: int = 2,
    ) -> int:
        """Exact O(1) peak local decoder KV cache bytes during chunk-parallel decoding."""
        peak = 0
        for lvl_idx, dec_cfg in enumerate(self.decoders):
            # Number of parallel chunks decoded simultaneously at this level inside one meta-block.
            parallel_chunks = math.prod(self.chunk_sizes[lvl_idx + 1 :]) if lvl_idx + 1 < self.num_levels else 1
            overlap = self.decoder_overlap_tokens if lvl_idx == 0 else 0
            window = self.converter_prefix_lengths[lvl_idx] + overlap + self.chunk_sizes[lvl_idx] - 1
            lvl_bytes = (
                batch_size
                * parallel_chunks
                * window
                * dec_cfg.kv_bytes_per_position(dtype_bytes)
            )
            if lvl_idx == 0 and self.early_token_layers > 0:
                early_window = overlap + self.chunk_sizes[0] - 1
                early_cfg = replace(dec_cfg, num_layers=self.early_token_layers)
                lvl_bytes += (
                    batch_size
                    * parallel_chunks
                    * early_window
                    * early_cfg.kv_bytes_per_position(dtype_bytes)
                )
            peak = max(peak, lvl_bytes)
        return peak

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RecGenConfig":
        return cls(**data)

    @classmethod
    def load_json(cls, path: str | Path) -> "RecGenConfig":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    @classmethod
    def toy(
        cls,
        vocab_size: int = 256,
        hidden_size: int = 64,
        intermediate_size: int = 128,
        num_heads: int = 4,
        num_kv_heads: int = 2,
        chunk_sizes: tuple[int, ...] = (2, 2),
        converter_prefix_lengths: tuple[int, ...] | None = None,
        encoder_layers: tuple[int, ...] | None = None,
        decoder_layers: tuple[int, ...] | None = None,
        qk_norm: bool = False,
        tie_word_embeddings: bool = False,
    ) -> "RecGenConfig":
        """Compact CPU-friendly RecGen config for unit tests and toy distillation."""
        L = len(chunk_sizes)
        if converter_prefix_lengths is None:
            converter_prefix_lengths = tuple(2 for _ in range(L))
        if encoder_layers is None:
            encoder_layers = tuple(1 if i < L - 1 else 2 for i in range(L))
        if decoder_layers is None:
            decoder_layers = tuple(1 for _ in range(L))

        encoders = tuple(
            TransformerBlockConfig(
                hidden_size=hidden_size,
                intermediate_size=intermediate_size,
                num_layers=n_l,
                num_attention_heads=num_heads,
                num_key_value_heads=num_kv_heads,
                max_position_embeddings=4096,
                qk_norm=qk_norm,
            )
            for n_l in encoder_layers
        )
        decoders = tuple(
            TransformerBlockConfig(
                hidden_size=hidden_size,
                intermediate_size=intermediate_size,
                num_layers=n_l,
                num_attention_heads=num_heads,
                num_key_value_heads=num_kv_heads,
                max_position_embeddings=256,
                qk_norm=qk_norm,
            )
            for n_l in decoder_layers
        )
        return cls(
            vocab_size=vocab_size,
            chunk_sizes=chunk_sizes,
            converter_prefix_lengths=converter_prefix_lengths,
            chunker_types=tuple("linear" for _ in range(L)),
            encoder_embed_dim=hidden_size,
            decoder_embed_dim=hidden_size,
            encoders=encoders,
            decoders=decoders,
            tie_word_embeddings=tie_word_embeddings,
            tie_encoder_decoder_embeddings=True,
        )

    @classmethod
    def paper_600m(cls, chunk_sizes: tuple[int, int] = (4, 4)) -> "RecGenConfig":
        """Exact RecGen 600M configuration from Table 9 of arXiv:2512.20687."""
        c1, c2 = chunk_sizes
        hidden = 1664
        blk = TransformerBlockConfig(
            hidden_size=hidden,
            intermediate_size=4096,
            num_layers=4,
            num_attention_heads=32,
            num_key_value_heads=32,
            head_dim=52,
            max_position_embeddings=8192,
        )
        enc_emb_dim = hidden // c1 if hidden % c1 == 0 else hidden
        c1_type: Literal["concat", "linear"] = "concat" if enc_emb_dim * c1 == hidden else "linear"
        return cls(
            vocab_size=32_000,
            chunk_sizes=(c1, c2),
            converter_prefix_lengths=(2, 2),
            chunker_types=(c1_type, "linear"),
            encoder_embed_dim=enc_emb_dim,
            decoder_embed_dim=hidden,
            encoders=(replace(blk), replace(blk)),
            decoders=(replace(blk), replace(blk)),
            tie_word_embeddings=False,
            tie_encoder_decoder_embeddings=(enc_emb_dim == hidden),
            recursive_loss_weight=0.3,
        )
