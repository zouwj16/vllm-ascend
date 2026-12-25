"""C4 (MXFP4 Cold + Hot128 BF16 Ring) KV cache attention backend for Ascend 950DT."""
from __future__ import annotations

import math
import os
from dataclasses import replace
from typing import TYPE_CHECKING

import torch
import torch_npu
from vllm.config import VllmConfig
from vllm.logger import logger
from vllm.v1.attention.backend import AttentionCGSupport, AttentionLayer
from vllm.v1.kv_cache_interface import FullAttentionSpec, SlidingWindowSpec

from vllm_ascend.attention.attention_v1 import (
    AscendAttentionBackend,
    AscendAttentionBackendImpl,
    AscendAttentionMetadataBuilder,
    AscendMetadata,
)
from vllm_ascend.attention.utils import enable_dcp, enable_pcp, notify_kv_cache_written

if TYPE_CHECKING:
    from vllm.v1.kv_cache_interface import KVCacheSpec

# Packet-packed C4 (MXFP4) physical page constants:
# One 512-token kernel block per KV head stores:
#   [K_fp4 (32768B) | K_scale (2048B) | V_fp4 (32768B) | V_scale (2048B)] = 69632 B = 68 KiB
# Exact 136 B / token / KV head (1.94x denser than C8 264 B, 3.76x denser than BF16 512 B).
C4_KERNEL_BLOCK_SIZE = 512
C4_MXFP4_GROUP_SIZE = 32
C4_DEFAULT_OP_LIB = (
    "/mnt/sfs_turbo/work/q1_zwj_hot128/ops-transformer/attention/"
    "quant_flash_attn_c4_hot128/build/qfa_c4_hot128_ext.so"
)

C4_DEFAULT_V3_LIB = (
    "/mnt/sfs_turbo/work/q1_zwj_hot128/ops-transformer/attention/"
    "quant_flash_attn_c4_hot128_v3_cube/build/qfa_c4_v3_ext.so"
)
_C4_OP_LOADED = False
_C4_V3_LOADED = False


def ensure_c4_op_loaded() -> None:
    global _C4_OP_LOADED, _C4_V3_LOADED
    if not _C4_OP_LOADED:
        lib_path = os.environ.get("QFA_C4_HOT128_SO", C4_DEFAULT_OP_LIB)
        if not os.path.exists(lib_path):
            raise RuntimeError(f"QFA C4 Hot128 custom op library not found at {lib_path}.")
        torch.ops.load_library(lib_path)
        _C4_OP_LOADED = True
        logger.info("Loaded QFA C4 Hot128 v2 op library: %s", lib_path)
    if not _C4_V3_LOADED:
        v3_path = os.environ.get("QFA_C4_V3_SO", C4_DEFAULT_V3_LIB)
        if os.path.exists(v3_path):
            torch.ops.load_library(v3_path)
            _C4_V3_LOADED = True
            logger.info("Loaded QFA C4 Hot128 v3 (Native MXFP4 MM1 + 4-in-1 Fused) op library: %s", v3_path)


def c4_packet_section_sizes(
    num_kv_heads: int, block_size: int, k_dim: int, v_dim: int
) -> tuple[int, int, int, int]:
    """Byte sizes in physical packet order: K_fp4, K_scale, V_fp4, V_scale."""
    if num_kv_heads <= 0:
        raise ValueError("C4 MXFP4 cache requires at least one KV head.")
    if k_dim != 128 or v_dim != 128:
        raise ValueError(f"QFA C4 Hot128 currently requires head_dim=128, got k={k_dim}, v={v_dim}.")
    if block_size % C4_KERNEL_BLOCK_SIZE != 0:
        raise ValueError(f"C4 MXFP4 cache requires block_size divisible by {C4_KERNEL_BLOCK_SIZE}, got {block_size}.")
    return (
        num_kv_heads * block_size * (k_dim // 2),
        num_kv_heads * block_size * (k_dim // C4_MXFP4_GROUP_SIZE),
        num_kv_heads * block_size * (v_dim // 2),
        num_kv_heads * block_size * (v_dim // C4_MXFP4_GROUP_SIZE),
    )


def c4_cache_spec(
    spec: "FullAttentionSpec | SlidingWindowSpec",
) -> "FullAttentionSpec | SlidingWindowSpec":
    """Budget C4 MXFP4 cache via state_content_bytes = 136 B/tok/head."""
    k_dim, v_dim = spec.head_size, spec.head_size_v
    if spec.tokens_per_state != 1 or spec.num_heads != spec.num_kv_heads:
        raise ValueError("C4 MXFP4 cache requires one stored state per token and one slot per KV head.")
    c4_packet_section_sizes(spec.num_kv_heads, spec.block_size, k_dim, v_dim)
    state_bytes = (k_dim + v_dim) // 2 + (k_dim + v_dim) // C4_MXFP4_GROUP_SIZE  # 136 B
    result = replace(
        spec,
        dtype=torch.uint8,
        state_content_bytes=state_bytes,
    )
    if result.page_size_padded is not None and result.page_size_padded < result.unpadded_page_size_bytes:
        raise ValueError("C4 MXFP4 padded page is smaller than its payload.")
    return result


def is_c4_cache_spec(spec: "KVCacheSpec") -> bool:
    """Whether ``spec`` describes a C4 MXFP4 packet-packed KV cache."""
    return type(spec) in (FullAttentionSpec, SlidingWindowSpec) and spec.dtype == torch.uint8


def c4_paged_cache_views(
    raw_tensor: torch.Tensor,
    num_kernel_blocks: int,
    num_kv_heads: int,
    k_dim: int,
    v_dim: int,
    block_size: int,
    *,
    page_stride_bytes: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Construct 4 zero-copy strided uint8 views: (k_cache, v_cache, k_scale_cache, v_scale_cache)."""
    if raw_tensor.ndim != 1 or raw_tensor.dtype != torch.int8 or raw_tensor.stride(0) != 1:
        raise ValueError("C4 MXFP4 raw cache must be a contiguous 1-D int8 view.")
    if num_kernel_blocks <= 0:
        raise ValueError("C4 MXFP4 cache requires at least one kernel block.")
    k_bytes, ks_bytes, v_bytes, vs_bytes = c4_packet_section_sizes(num_kv_heads, block_size, k_dim, v_dim)
    payload_bytes = k_bytes + ks_bytes + v_bytes + vs_bytes
    pitch = payload_bytes if page_stride_bytes is None else page_stride_bytes
    if pitch < payload_bytes or raw_tensor.numel() < num_kernel_blocks * pitch:
        raise ValueError("C4 MXFP4 raw cache or physical page pitch is smaller than payload.")
    # Order matches C8 4-tuple convention: (k, v, k_scale, v_scale)
    shapes = (
        (num_kernel_blocks, num_kv_heads, block_size, k_dim // 2),
        (num_kernel_blocks, num_kv_heads, block_size, v_dim // 2),
        (num_kernel_blocks, num_kv_heads, block_size, k_dim // C4_MXFP4_GROUP_SIZE),
        (num_kernel_blocks, num_kv_heads, block_size, v_dim // C4_MXFP4_GROUP_SIZE),
    )
    offsets = (0, k_bytes + ks_bytes, k_bytes, k_bytes + ks_bytes + v_bytes)
    raw_u8 = raw_tensor.view(torch.uint8)
    base_off = raw_tensor.storage_offset()
    views = []
    for shape, offset in zip(shapes, offsets):
        strides = (pitch, *(math.prod(shape[i + 1 :]) for i in range(1, len(shape))))
        views.append(torch.as_strided(raw_u8, shape, strides, storage_offset=base_off + offset))
    return tuple(views)  # type: ignore[return-value]


def c4_cache_views_for_spec(
    raw_tensor: torch.Tensor,
    spec: "FullAttentionSpec | SlidingWindowSpec",
    kernel_block_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if kernel_block_size <= 0 or spec.block_size % kernel_block_size:
        raise ValueError("C4 MXFP4 scheduler block must contain a whole number of kernel blocks.")
    ratio = spec.block_size // kernel_block_size
    page_bytes = spec.page_size_bytes
    if page_bytes % ratio or raw_tensor.numel() % page_bytes:
        raise ValueError("C4 MXFP4 raw allocation and physical pitch must contain whole pages.")
    return c4_paged_cache_views(
        raw_tensor,
        raw_tensor.numel() // page_bytes * ratio,
        spec.num_kv_heads,
        spec.head_size,
        spec.head_size_v,
        kernel_block_size,
        page_stride_bytes=page_bytes // ratio,
    )


class C4Hot128RingPool:
    """Worker-wide Hot128 BF16 ring pool shared across all C4 layers on one rank.

    Uses a single stacked ``hot_pos`` tensor ``[num_layers, max_reqs, hot_cap]``
    so resetting newly scheduled request banks across all 88 layers takes one
    device kernel instead of 88.
    """

    def __init__(
        self,
        num_layers: int,
        max_reqs: int,
        hot_cap: int,
        num_kv_heads: int,
        head_dim: int,
        device: torch.device,
    ):
        self.num_layers = num_layers
        self.max_reqs = max_reqs
        self.hot_cap = hot_cap
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.device = device
        # [L, max_reqs, hot_cap, H_kv, D] bf16 — for TP8 (H_kv=1), 88*64*256*128*2*2 = 704 MiB
        self.hot_k = torch.zeros(
            (num_layers, max_reqs, hot_cap, num_kv_heads, head_dim),
            dtype=torch.bfloat16,
            device=device,
        )
        self.hot_v = torch.zeros(
            (num_layers, max_reqs, hot_cap, num_kv_heads, head_dim),
            dtype=torch.bfloat16,
            device=device,
        )
        self.hot_pos = torch.full(
            (num_layers, max_reqs, hot_cap),
            -1,
            dtype=torch.int32,
            device=device,
        )
        # Track active req_id per bank on CPU so any reused bank is invalidated cleanly.
        self._bank_req_id: list[str | None] = [None] * max_reqs
        self._hot_banks_cpu = torch.full((max_reqs,), -1, dtype=torch.int32, device="cpu")
        self.hot_banks_gpu = torch.full((max_reqs,), -1, dtype=torch.int32, device=device)
        mem_mib = (self.hot_k.nbytes + self.hot_v.nbytes + self.hot_pos.nbytes) / (1024 * 1024)
        logger.info(
            "Allocated C4 Hot128RingPool: layers=%d max_reqs=%d hot_cap=%d kv_heads=%d (%.1f MiB/rank)",
            num_layers,
            max_reqs,
            hot_cap,
            num_kv_heads,
            mem_mib,
        )

    def layer_views(self, layer_slot: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.hot_k[layer_slot], self.hot_v[layer_slot], self.hot_pos[layer_slot]

    def prepare_step(
        self,
        req_ids: list[str],
        idx_mapping_np,
        num_reqs: int,
        num_reqs_padded: int,
        *,
        num_computed_tokens_np=None,
        is_dummy: bool = False,
    ) -> torch.Tensor:
        """Update persistent ``hot_banks_gpu`` and invalidate any newly assigned banks."""
        if is_dummy or num_reqs == 0 or idx_mapping_np is None:
            self.hot_banks_gpu[:num_reqs_padded].fill_(-1)
            return self.hot_banks_gpu[:num_reqs_padded]

        reset_banks: list[int] = []
        banks_view = self._hot_banks_cpu[:num_reqs_padded]
        banks_view.fill_(-1)
        for b in range(num_reqs):
            bank = int(idx_mapping_np[b])
            if 0 <= bank < self.max_reqs:
                rid = req_ids[b]
                restarted = (
                    num_computed_tokens_np is not None
                    and b < len(num_computed_tokens_np)
                    and int(num_computed_tokens_np[b]) == 0
                )
                if self._bank_req_id[bank] != rid or restarted:
                    self._bank_req_id[bank] = rid
                    reset_banks.append(bank)
                banks_view[b] = bank
        if reset_banks:
            idx_t = torch.tensor(reset_banks, dtype=torch.long, device=self.device)
            self.hot_pos.index_fill_(1, idx_t, -1)
        self.hot_banks_gpu[:num_reqs_padded].copy_(banks_view, non_blocking=True)
        return self.hot_banks_gpu[:num_reqs_padded]

    def release_finished(self, finished_req_ids) -> None:
        if not finished_req_ids:
            return
        fin_set = set(finished_req_ids)
        for bank, rid in enumerate(self._bank_req_id):
            if rid is not None and rid in fin_set:
                self._bank_req_id[bank] = None


class AscendC4Hot128AttentionBackend(AscendAttentionBackend):
    """Attention backend for C4 MXFP4 cold KV cache + Hot128 BF16 recent window."""

    @staticmethod
    def get_impl_cls() -> type["AscendC4Hot128AttentionBackendImpl"]:
        if enable_pcp() or enable_dcp():
            raise NotImplementedError("C4 Hot128 attention does not support PCP/DCP yet.")
        return AscendC4Hot128AttentionBackendImpl

    @staticmethod
    def get_builder_cls() -> type["AscendC4Hot128MetadataBuilder"]:
        if enable_pcp() or enable_dcp():
            raise NotImplementedError("C4 Hot128 attention does not support PCP/DCP yet.")
        return AscendC4Hot128MetadataBuilder

    @staticmethod
    def get_supported_kernel_block_sizes() -> list[int]:
        return [C4_KERNEL_BLOCK_SIZE]


class AscendC4Hot128MetadataBuilder(AscendAttentionMetadataBuilder):
    @classmethod
    def get_cudagraph_support(
        cls,
        vllm_config: VllmConfig,
        kv_cache_spec,
    ) -> AttentionCGSupport:
        mode = vllm_config.compilation_config.cudagraph_mode
        if mode.has_piecewise_cudagraphs() and not mode.has_full_cudagraphs():
            return AttentionCGSupport.UNIFORM_BATCH
        return AttentionCGSupport.ALWAYS


class AscendC4Hot128AttentionBackendImpl(AscendAttentionBackendImpl):
    """Per-layer C4 MXFP4 + Hot128 BF16 attention implementation (Phase 1: BF16 dequant)."""

    c4_qk_rotation: str = "none"
    c4_hot_window: int = 128
    c4_hot_ring_cap: int = 256
    c4_compute_mode: str = "bf16"
    c4_prefill_cur_hot: bool = True
    c4_v_dynamic_mxfp4: bool = True
    c4_scale_alg: int = 0
    enable_kv_center: bool = False
    qk_hadamard: torch.Tensor | None = None
    _c4_hot_k: torch.Tensor | None = None
    _c4_hot_v: torch.Tensor | None = None
    _c4_hot_pos: torch.Tensor | None = None

    def _c4_sink_key(self, layer):
        sink_key = getattr(layer, "sink_key", None)
        if sink_key is not None and self.c4_qk_rotation == "hadamard":
            return layer._c4_rotated_sink_key
        if sink_key is not None and self.enable_kv_center:
            return layer._c4_centered_sink_key
        return sink_key

    def _c4_step_lengths(self, attn_metadata: AscendMetadata, num_tokens: int) -> tuple[torch.Tensor, torch.Tensor]:
        cache = getattr(attn_metadata, "qfa_shared_metadata_cache", None)
        if cache is None:
            cache = getattr(attn_metadata, "qfa_metadata_cache", None)
            if cache is None:
                cache = {}
                attn_metadata.qfa_metadata_cache = cache
        lengths = cache.get("lengths")
        if lengths is None:
            lengths = (
                attn_metadata.query_start_loc_gpu.clamp(min=0, max=num_tokens).cummax(dim=0).values,
                attn_metadata.seq_lens_gpu.clamp(min=1),
            )
            cache["lengths"] = lengths
        return lengths

    def _quant_mxfp4(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        T, H, D = x.shape
        flat = x.reshape(T * H, D).contiguous()
        q, s = torch_npu.npu_dynamic_mx_quant(
            flat,
            dst_type=torch_npu.float4_e2m1fn_x2,
            scale_alg=self.c4_scale_alg,
        )
        return q.view(torch.uint8).reshape(T, H, D // 2), s.view(torch.uint8).reshape(T, H, D // C4_MXFP4_GROUP_SIZE)

    def forward(
        self,
        layer: AttentionLayer,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: tuple[torch.Tensor, ...],
        attn_metadata: AscendMetadata,
        output: torch.Tensor | None = None,
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        assert output is not None, "Output tensor must be provided."
        if output_scale is not None or output_block_scale is not None:
            raise NotImplementedError("Fused output quantization is not yet supported for C4 Hot128.")
        if attn_metadata is None or kv_cache is None or len(kv_cache) == 0 or kv_cache[0].numel() == 0:
            return output.fill_(0)
        if len(kv_cache) < 4:
            raise RuntimeError(
                f"C4 Hot128 expected 4-tuple KV cache views (k, v, k_scale, v_scale) from V2 Model Runner, got len={len(kv_cache)}."
            )

        ensure_c4_op_loaded()
        num_tokens = int(attn_metadata.num_actual_tokens)
        if num_tokens <= 0:
            return output

        q = query[:num_tokens].reshape(num_tokens, self.num_heads, self.head_size)
        is_owner = key is not None and value is not None and self.kv_sharing_target_layer_name is None
        cur_k = key[:num_tokens].reshape(num_tokens, self.num_kv_heads, self.head_size) if is_owner else None
        cur_v = value[:num_tokens].reshape(num_tokens, self.num_kv_heads, self.head_size) if is_owner else None

        # 1. Optional K-centering (matches Q1 C8 recipe, applied to both cold & hot K + sink_k)
        if self.enable_kv_center and cur_k is not None:
            cur_k = cur_k - layer._c4_k_center

        # 2. Optional Hadamard rotation on Q & K (exact orthogonal transform; V unchanged)
        if self.c4_qk_rotation == "hadamard":
            assert self.qk_hadamard is not None
            q = torch.matmul(q, self.qk_hadamard)
            if cur_k is not None:
                cur_k = torch.matmul(cur_k, self.qk_hadamard)

        # 3. Prepare hot ring tensors & step lengths upfront so 4-in-1 fused kernel can commit Hot128 safely
        k_cache, v_cache, k_scale_cache, v_scale_cache = kv_cache[0], kv_cache[1], kv_cache[2], kv_cache[3]
        owner = self
        if self.kv_sharing_target_layer_name is not None:
            owner = self.vllm_config.compilation_config.static_forward_context[self.kv_sharing_target_layer_name].impl

        hot_banks_in = getattr(attn_metadata, "c4_hot_banks", None)
        hot_window = self.c4_hot_window if (owner._c4_hot_k is not None and hot_banks_in is not None) else 0
        hot_k = owner._c4_hot_k if owner._c4_hot_k is not None else q.new_empty((0, 0, self.num_kv_heads, self.head_size))
        hot_v = owner._c4_hot_v if owner._c4_hot_v is not None else q.new_empty((0, 0, self.num_kv_heads, self.head_size))
        hot_pos = owner._c4_hot_pos if owner._c4_hot_pos is not None else torch.empty((0, 0), dtype=torch.int32, device=q.device)
        cu_seqlens_q, seqused_kv = self._c4_step_lengths(attn_metadata, num_tokens)
        batch_size = int(seqused_kv.shape[0])

        if hot_banks_in is None or hot_window == 0:
            hot_banks = torch.full((batch_size,), -1, dtype=torch.int32, device=q.device)
            hot_window = 0
        else:
            hot_banks = hot_banks_in[:batch_size]

        max_query_len = getattr(attn_metadata, "max_query_len", None)
        if not max_query_len:
            q_lens = getattr(attn_metadata, "query_lens", None)
            max_query_len = int(q_lens.max().item()) if q_lens is not None and len(q_lens) > 0 else num_tokens
        max_seqlen_q = int(max_query_len)
        sliding_window = int(self.sliding_window) if self.sliding_window is not None else -1

        # 4. v3 4-in-1 Fused Quant(K,V) + Scatter + Commit-Hot128 (or 3-in-1 + post-commit when q_len > hot_cap - hot_window)
        hot_committed = False
        if is_owner and cur_k is not None and cur_v is not None:
            slot_mapping = attn_metadata.slot_mapping[:num_tokens]
            if _C4_V3_LOADED and self.c4_scale_alg == 0:
                if hot_window > 0 and max_seqlen_q <= (self.c4_hot_ring_cap - hot_window):
                    torch.ops.qfa_c4_v3.quant_scatter_commit_c4(
                        cur_k, cur_v, k_cache, k_scale_cache, v_cache, v_scale_cache,
                        slot_mapping, hot_k, hot_v, hot_pos, hot_banks,
                        cu_seqlens_q, seqused_kv, hot_window,
                    )
                    hot_committed = True
                else:
                    torch.ops.qfa_c4_v3.quant_scatter_c4(
                        cur_k, cur_v, k_cache, k_scale_cache, v_cache, v_scale_cache,
                        slot_mapping,
                    )
            else:
                k_fp4, k_scale = self._quant_mxfp4(cur_k)
                v_fp4, v_scale = self._quant_mxfp4(cur_v)
                torch.ops.qfa_c4_hot128.scatter_pa_kv(
                    k_fp4, k_scale, v_fp4, v_scale,
                    k_cache, k_scale_cache, v_cache, v_scale_cache, slot_mapping,
                )
            notify_kv_cache_written()

        cur_k_arg = cur_k if cur_k is not None else q.new_empty((0, self.num_kv_heads, self.head_size))
        cur_v_arg = cur_v if cur_v is not None else q.new_empty((0, self.num_kv_heads, self.head_size))

        sink_key = self._c4_sink_key(layer)
        if sink_key is not None and os.environ.get("C4_DISABLE_SINK") == "1":
            sink_key = None

        G = self.num_heads // self.num_kv_heads
        is_decode_merged = max_seqlen_q > 0 and (G * max_seqlen_q <= 64)
        base_units = batch_size * self.num_kv_heads
        num_splits = max(1, min(32, 32 // base_units)) if is_decode_merged else 1

        attn_op = torch.ops.qfa_c4_v3.attention_fp4_mm1 if _C4_V3_LOADED else torch.ops.qfa_c4_hot128.attention_bf16
        attn_out, lse = attn_op(
            q,
            k_cache,
            k_scale_cache,
            v_cache,
            v_scale_cache,
            cur_k_arg,
            cur_v_arg,
            hot_k,
            hot_v,
            hot_pos,
            hot_banks,
            attn_metadata.block_tables[:batch_size],
            cu_seqlens_q,
            seqused_kv,
            q if (sink_key is not None and num_splits > 1) else None,
            sink_key if (sink_key is not None and num_splits > 1) else None,
            float(self.scale),
            sliding_window,
            hot_window,
            max_seqlen_q,
            num_splits,
            self.c4_prefill_cur_hot,
        )

        # 5. Post-attention commit only needed for large prefill chunks (q_len > hot_cap - hot_window)
        if is_owner and (not hot_committed) and hot_window > 0 and cur_k is not None and cur_v is not None:
            torch.ops.qfa_c4_hot128.commit_hot128(
                cur_k, cur_v, hot_k, hot_v, hot_pos, hot_banks,
                cu_seqlens_q, seqused_kv, hot_window,
            )

        # 6. Fold Q1 learned-key sink when num_splits == 1 (unsplit Prefill / large-batch Decode)
        if sink_key is not None and num_splits == 1:
            from vllm_ascend.ops.triton.sink import qfa_sink_apply_triton

            qfa_sink_apply_triton(
                q,
                None,
                attn_out,
                lse,
                sink_key,
                self.scale,
                num_tokens,
                self.num_heads,
                self.num_kv_heads,
                self.head_size,
                output[:num_tokens],
                v_output_scale=None,
            )
        else:
            output[:num_tokens].copy_(attn_out.reshape(output[:num_tokens].shape))
        return output
