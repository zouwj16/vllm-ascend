# SPDX-License-Identifier: Apache-2.0
"""Plan mixed MXFP8/BF16 attention pools from per-rank cache specifications."""

import hashlib
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

import torch
from vllm.utils.math_utils import cdiv
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    KVCacheSpec,
    KVCacheTensor,
    SlidingWindowSpec,
    UniformTypeKVCacheSpecs,
)

from vllm_ascend.distributed.kv_transfer import supports_mixed_attention_transfer
from vllm_ascend.utils import enable_sfa, model_uses_kpool_indexer

if TYPE_CHECKING:
    from vllm.config import VllmConfig


def can_share_mixed_attention(cfg: "VllmConfig", specs: Sequence[KVCacheSpec]) -> bool:
    """Check physical compatibility independently of layer multiplicity.

    The budget probe can supply one representative per sliding group. Layer
    counts are needed only when constructing or validating the actual groups.
    """
    cache = getattr(cfg, "cache_config", None)
    cache_dtype = getattr(cache, "cache_dtype", None)
    if cache_dtype not in ("mxfp8", "mxfp4"):
        return False
    mx_dtype = torch.uint8 if cache_dtype == "mxfp4" else torch.float8_e4m3fn
    if not specs or any(type(s) not in (FullAttentionSpec, SlidingWindowSpec) for s in specs):
        return False
    full = {s for s in specs if type(s) is FullAttentionSpec and s.dtype == mx_dtype}
    swa = {s for s in specs if type(s) is SlidingWindowSpec}
    dense = {s for s in specs if type(s) is FullAttentionSpec and s.dtype == torch.bfloat16}
    if len(full) != 1 or len(swa) != 1 or len(dense) != 1 or set(specs) != full | swa | dense:
        return False
    mx, window, bf = next(iter(full)), next(iter(swa)), next(iter(dense))
    if window.dtype != mx.dtype or (window.sliding_window or 0) <= 0:
        return False
    extra = getattr(cfg, "additional_config", None) or {}
    # C8 requires neutral-scale layout; C4 stores dynamic V scales per token so cross-group reuse is always safe.
    if cache_dtype == "mxfp8" and (
        extra.get("c8_full_mx_scale_alg") != 1 or extra.get("c8_swa_mx_scale_alg") != 1
    ):
        return False
    # V2 routes indexer caches and KV layer sharding to separate allocators.
    model = getattr(cfg, "model_config", None)
    if extra.get("enable_kvpp") or enable_sfa(cfg) or model_uses_kpool_indexer(model):
        return False
    if any(hasattr(getattr(model, field, None), "compress_ratios") for field in ("hf_config", "hf_text_config")):
        return False
    pc = cfg.parallel_config
    if (
        cfg.scheduler_config.disable_hybrid_kv_cache_manager
        or not cfg.use_v2_model_runner
        or pc.pipeline_parallel_size != 1
        or pc.decode_context_parallel_size != 1
        or pc.prefill_context_parallel_size != 1
        or cache.get_resolved_kv_cache_layout().name != "LBNHC"
        or not supports_mixed_attention_transfer(cfg)
    ):
        return False
    if any(
        s.block_size != mx.block_size
        or s.num_kv_heads != mx.num_kv_heads
        or s.head_size != mx.head_size
        or s.head_size_v != mx.head_size
        or s.page_size_padded is not None
        or s.tokens_per_state != 1
        or s.num_head_slots is not None
        for s in (mx, window, bf)
    ):
        return False
    if bf.state_content_bytes is not None or mx.block_size <= 0 or mx.head_size <= 0:
        return False

    # Lazy import: the MXFP backend loads torch_npu and attention plugins.
    if cache_dtype == "mxfp4":
        from vllm_ascend.attention.attention_c4_hot128 import c4_cache_spec

        try:
            expected = c4_cache_spec(bf)
        except ValueError:
            return False
    else:
        from vllm_ascend.attention.attention_c8_mxfp import mxfp_cache_spec

        try:
            expected = mxfp_cache_spec(bf)
        except ValueError:
            return False
    return mx.page_size_bytes == window.page_size_bytes == expected.page_size_bytes


def group_mixed_attention(cfg: "VllmConfig", specs: Mapping[str, KVCacheSpec]) -> list[KVCacheGroupSpec] | None:
    """Share full block IDs across formats and balance SWA over the MXFP slots."""
    if not can_share_mixed_attention(cfg, list(specs.values())):
        return None
    mx_dtype = torch.uint8 if getattr(cfg.cache_config, "cache_dtype", None) == "mxfp4" else torch.float8_e4m3fn
    full = {n: s for n, s in specs.items() if type(s) is FullAttentionSpec and s.dtype == mx_dtype}
    slots = len(full)
    # The scheduler uses the first full spec as its representative.
    full.update((n, s) for n, s in specs.items() if s.dtype == torch.bfloat16)
    mixed = UniformTypeKVCacheSpecs.from_specs(full)
    if mixed is None:
        return None
    swa = [n for n, s in specs.items() if type(s) is SlidingWindowSpec]
    count = cdiv(len(swa), slots)
    return [KVCacheGroupSpec(list(full), mixed)] + [
        KVCacheGroupSpec(swa[i::count], specs[swa[0]]) for i in range(count)
    ]


def has_mixed_attention_pool(config: KVCacheConfig) -> bool:
    """Identify the overlay even after the scheduler flattens the full group's spec."""
    groups = config.kv_cache_groups
    tensors = getattr(config, "kv_cache_tensors", None)
    if not tensors:
        return False
    if len(groups) < 2 or len(tensors) != len(groups) + 1:
        return False
    if not all(type(g.kv_cache_spec) is SlidingWindowSpec for g in groups[1:]):
        return False
    full, *windows, dense = tensors
    return (
        full.layers + dense.layers == groups[0].layer_names
        and full.offset == 0
        and dense.offset == len(full.layers) * full.layer_stride
        and dense.offset + len(dense.layers) * dense.layer_stride == full.size
        and all(t.size == full.size and t.layer_stride == config.num_blocks * t.block_stride for t in tensors)
        and all(
            t.offset == 0 and t.layer_stride == full.layer_stride and t.layers == g.layer_names
            for t, g in zip(windows, groups[1:])
        )
    )


def mixed_attention_layout(config: KVCacheConfig, tp_size: int) -> str | None:
    """Fingerprint logical groups, including draft placement, independently of TP and pool capacity."""
    if not has_mixed_attention_pool(config):
        return None
    window = config.kv_cache_groups[1].kv_cache_spec
    groups = [(g.layer_names, getattr(g.kv_cache_spec, "sliding_window", None)) for g in config.kv_cache_groups]
    pages = [(t.layers, t.block_stride // window.num_kv_heads) for t in config.kv_cache_tensors]
    key = (window.block_size, window.head_size, window.num_kv_heads * tp_size, groups, pages)
    return hashlib.sha256(repr(key).encode()).hexdigest()


def plan_mixed_attention(cfg: "VllmConfig", groups: Sequence[KVCacheGroupSpec], available: int) -> KVCacheConfig | None:
    """Build descriptors only for valid shared groups. SWA must never reach BF16 storage."""
    from vllm.v1.core.kv_cache_utils import may_override_num_blocks

    if len(groups) < 2 or not isinstance(groups[0].kv_cache_spec, UniformTypeKVCacheSpecs):
        return None
    first = groups[0].kv_cache_spec
    specs = first.kv_cache_specs
    if list(specs) != groups[0].layer_names or any(type(s) is not FullAttentionSpec for s in specs.values()):
        return None
    if any(type(g.kv_cache_spec) is not SlidingWindowSpec for g in groups[1:]):
        return None
    if not can_share_mixed_attention(cfg, [*specs.values(), *(g.kv_cache_spec for g in groups[1:])]):
        return None
    mx_dtype = torch.uint8 if getattr(cfg.cache_config, "cache_dtype", None) == "mxfp4" else torch.float8_e4m3fn
    mx = [n for n, s in specs.items() if s.dtype == mx_dtype]
    dense = [n for n, s in specs.items() if s.dtype == torch.bfloat16]
    names = [n for g in groups for n in g.layer_names]
    if len(set(names)) != len(names) or any(not 0 < len(g.layer_names) <= len(mx) for g in groups[1:]):
        return None
    stride = specs[mx[0]].page_size_bytes
    bf = specs[dense[0]].page_size_bytes
    block = first.page_size_bytes
    count = may_override_num_blocks(cfg, available // block)
    size = count * block
    # The shared allocator never gives a live block ID to two groups at once.
    tensors = [
        KVCacheTensor(size=size, layers=layers, layer_stride=count * stride, block_stride=stride)
        for layers in [mx] + [g.layer_names for g in groups[1:]]
    ]
    tensors.append(
        KVCacheTensor(
            size=size, layers=dense, layer_stride=count * bf, block_stride=bf, offset=count * len(mx) * stride
        )
    )
    return KVCacheConfig(
        num_blocks=count,
        kv_cache_groups=list(groups),
        kv_cache_tensors=tensors,
        prefix_cache_retention_interval=cfg.cache_config.prefix_cache_retention_interval,
    )
