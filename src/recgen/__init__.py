"""RecGen hierarchical generation (arXiv:2512.20687)."""

from recgen.cache import HFHybridCacheAdapter, LayerKVCache, RecGenKVCache, StackKVCache, StaticRecGenKVCache
from recgen.config import LoRAConfig, RecGenConfig, TransformerBlockConfig
from recgen.convert import (
    ConversionReport,
    ConversionSpec,
    HFHybridBackboneWrapper,
    MoEFreezePolicy,
    convert_from_hf_causal_lm,
    convert_from_toy_transformer,
    inspect_hf_model,
)
from recgen.distill import (
    DistillConfig,
    MemoryWatchdog,
    RecGenDistillationTrainer,
    compute_boundary_matching_loss,
)
from recgen.eval_harness import (
    bootstrap_paired_excess_nll,
    evaluate_paired_perplexity,
    recgen_fork_test,
)
from recgen.layers import MultiTapContextConverter, RecGenMTPDrafter
from recgen.model import (
    RecGenGenerationState,
    RecGenModel,
    RecGenOutput,
    VanillaCausalLM,
)
from recgen.recall import ExactMemoryStore
from recgen.sparse_attn import QuantizedSparseLayerKVCache, quest_topk_sparse_attention
from recgen.teacher_cache import (
    CachedTeacherBatch,
    CachedTeacherBatchIterator,
    build_memmap_corpus,
    build_teacher_cache,
)
from recgen.tiled_loss import tiled_linear_ce_bucket_kd, tiled_linear_dense_ce_kd

__all__ = [
    "CachedTeacherBatch",
    "CachedTeacherBatchIterator",
    "ConversionReport",
    "ConversionSpec",
    "DistillConfig",
    "HFHybridBackboneWrapper",
    "HFHybridCacheAdapter",
    "LayerKVCache",
    "LoRAConfig",
    "MemoryWatchdog",
    "MoEFreezePolicy",
    "MultiTapContextConverter",
    "RecGenConfig",
    "RecGenDistillationTrainer",
    "RecGenGenerationState",
    "RecGenKVCache",
    "RecGenMTPDrafter",
    "RecGenModel",
    "RecGenOutput",
    "StackKVCache",
    "StaticRecGenKVCache",
    "ExactMemoryStore",
    "QuantizedSparseLayerKVCache",
    "quest_topk_sparse_attention",
    "TransformerBlockConfig",
    "VanillaCausalLM",
    "bootstrap_paired_excess_nll",
    "build_memmap_corpus",
    "build_teacher_cache",
    "compute_boundary_matching_loss",
    "convert_from_hf_causal_lm",
    "convert_from_toy_transformer",
    "evaluate_paired_perplexity",
    "inspect_hf_model",
    "recgen_fork_test",
    "tiled_linear_ce_bucket_kd",
    "tiled_linear_dense_ce_kd",
]
