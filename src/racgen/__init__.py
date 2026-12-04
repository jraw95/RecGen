"""Racgen hierarchical generation (arXiv:2512.20687)."""

from racgen.cache import HFHybridCacheAdapter, LayerKVCache, RacgenKVCache, StackKVCache
from racgen.config import LoRAConfig, RacgenConfig, TransformerBlockConfig
from racgen.convert import (
    ConversionReport,
    ConversionSpec,
    HFHybridBackboneWrapper,
    MoEFreezePolicy,
    convert_from_hf_causal_lm,
    convert_from_toy_transformer,
    inspect_hf_model,
)
from racgen.distill import (
    DistillConfig,
    MemoryWatchdog,
    RacgenDistillationTrainer,
    compute_boundary_matching_loss,
)
from racgen.eval_harness import (
    bootstrap_paired_excess_nll,
    evaluate_paired_perplexity,
    racgen_fork_test,
)
from racgen.model import (
    RacgenGenerationState,
    RacgenModel,
    RacgenOutput,
    VanillaCausalLM,
)
from racgen.teacher_cache import (
    CachedTeacherBatch,
    CachedTeacherBatchIterator,
    build_memmap_corpus,
    build_teacher_cache,
)
from racgen.tiled_loss import tiled_linear_ce_bucket_kd, tiled_linear_dense_ce_kd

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
    "RacgenConfig",
    "RacgenDistillationTrainer",
    "RacgenGenerationState",
    "RacgenKVCache",
    "RacgenModel",
    "RacgenOutput",
    "StackKVCache",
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
    "racgen_fork_test",
    "tiled_linear_ce_bucket_kd",
    "tiled_linear_dense_ce_kd",
]
