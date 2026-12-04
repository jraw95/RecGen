"""PHOTON: Parallel Hierarchical Operation for Top-down Networks (arXiv:2512.20687)."""

from photon.cache import HFHybridCacheAdapter, LayerKVCache, PhotonKVCache, StackKVCache
from photon.config import LoRAConfig, PhotonConfig, TransformerBlockConfig
from photon.convert import (
    ConversionReport,
    ConversionSpec,
    HFHybridBackboneWrapper,
    MoEFreezePolicy,
    convert_from_hf_causal_lm,
    convert_from_toy_transformer,
    inspect_hf_model,
)
from photon.distill import (
    DistillConfig,
    MemoryWatchdog,
    PhotonDistillationTrainer,
    compute_boundary_matching_loss,
)
from photon.eval_harness import (
    bootstrap_paired_excess_nll,
    evaluate_paired_perplexity,
    recgen_fork_test,
)
from photon.model import (
    PhotonGenerationState,
    PhotonModel,
    PhotonOutput,
    VanillaCausalLM,
)
from photon.teacher_cache import (
    CachedTeacherBatch,
    CachedTeacherBatchIterator,
    build_memmap_corpus,
    build_teacher_cache,
)
from photon.tiled_loss import tiled_linear_ce_bucket_kd, tiled_linear_dense_ce_kd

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
    "PhotonConfig",
    "PhotonDistillationTrainer",
    "PhotonGenerationState",
    "PhotonKVCache",
    "PhotonModel",
    "PhotonOutput",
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
    "recgen_fork_test",
    "tiled_linear_ce_bucket_kd",
    "tiled_linear_dense_ce_kd",
]
