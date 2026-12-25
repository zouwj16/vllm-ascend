"""C4 (MXFP4 + Hot128 BF16) KV cache attention quantization method for Ascend 950DT."""
from __future__ import annotations

from pathlib import Path

import torch
from vllm.config import get_current_vllm_config
from vllm.distributed import get_tensor_model_parallel_rank, get_tensor_model_parallel_world_size
from vllm.logger import logger

from vllm_ascend.ascend_config import get_ascend_config

from ..base import AscendAttentionScheme
from .mxfp_c8 import _quant_weight_loader


class AscendC4MXFPKVCacheAttentionMethod(AscendAttentionScheme):
    """MXFP4 cold KV cache + fixed-128 BF16 recent hot history ring.

    Enabled with ``--kv-cache-dtype mxfp4``. By default all target attention
    layers (both Global Full and SWA) enter C4; set ``additional_config``
    ``c4_skip_swa=True`` (or ``--kv-cache-dtype-skip-layers``) to keep SWA
    layers out of C4.
    """

    def __init__(self, quant_description: dict, prefix: str):
        self.quant_description = quant_description
        self.prefix = prefix

    def create_weights(self, layer: torch.nn.Module) -> None:
        if not get_current_vllm_config().use_v2_model_runner:
            raise ValueError(
                "C4 MXFP4 + Hot128 KV cache requires V2 Model Runner (export VLLM_USE_V2_MODEL_RUNNER=1)."
            )
        layer.kv_cache_torch_dtype = torch.uint8
        if hasattr(layer, "impl"):
            from vllm_ascend.attention.attention_c4_hot128 import (
                AscendC4Hot128AttentionBackend,
                AscendC4Hot128AttentionBackendImpl,
            )

            config = get_ascend_config()
            rotation = getattr(config, "c4_qk_rotation", None) or getattr(config, "c8_qk_rotation", "none")
            if rotation == "hadamard" and layer.head_size != 128:
                raise ValueError("c4_qk_rotation=hadamard requires Q/K head dimension 128.")

            layer.attn_backend = AscendC4Hot128AttentionBackend
            layer.impl.__class__ = AscendC4Hot128AttentionBackendImpl
            layer.impl.c4_qk_rotation = rotation
            layer.impl.c4_hot_window = int(getattr(config, "c4_hot_window", 128))
            layer.impl.c4_hot_ring_cap = int(getattr(config, "c4_hot_ring_cap", 256))
            layer.impl.c4_compute_mode = str(getattr(config, "c4_compute_mode", "bf16"))
            layer.impl.c4_prefill_cur_hot = bool(getattr(config, "c4_prefill_cur_hot", True))
            layer.impl.c4_v_dynamic_mxfp4 = bool(getattr(config, "c4_v_dynamic_mxfp4", True))
            layer.impl.c4_scale_alg = int(getattr(config, "c4_mx_scale_alg", 0))
            is_swa = getattr(layer, "sliding_window", None) is not None
            allow_swa_center = bool(getattr(config, "c4_kv_center_swa", True))
            layer.impl.enable_kv_center = bool(getattr(config, "enable_kv_center", False)) and (
                (not is_swa) or allow_swa_center
            )
            layer.impl._c4_hot_k = None
            layer.impl._c4_hot_v = None
            layer.impl._c4_hot_pos = None

        # Register v_cache_scale so ModelSlim C4/C8 checkpoints carrying fa_v.scale
        # load cleanly (and remain available for optional static-V pre-scaling).
        hidden_size = layer.num_kv_heads * layer.head_size_v
        weight_param = torch.nn.Parameter(
            torch.full((hidden_size,), 127, dtype=torch.uint8),
            requires_grad=False,
        )
        layer.register_parameter("v_cache_scale", weight_param)
        weight_param.weight_loader = _quant_weight_loader

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        impl = getattr(layer, "impl", None)
        vllm_config = get_current_vllm_config()
        target_dtype = vllm_config.model_config.dtype

        if getattr(impl, "c4_qk_rotation", "none") == "hadamard":
            import scipy.linalg  # type: ignore

            sink_key = getattr(layer, "sink_key", None)
            device = sink_key.device if sink_key is not None else layer.v_cache_scale.device
            hadamard = torch.tensor(scipy.linalg.hadamard(128), dtype=torch.float32, device=device)
            hadamard_scaled = (hadamard * 0.08838834764831845).to(target_dtype).contiguous()
            if getattr(layer, "_c4_qk_hadamard", None) is None:
                layer.register_buffer("_c4_qk_hadamard", hadamard, persistent=False)
            if getattr(layer, "_c4_qk_hadamard_bf16", None) is None:
                layer.register_buffer("_c4_qk_hadamard_bf16", hadamard_scaled, persistent=False)
            impl.qk_hadamard = layer._c4_qk_hadamard_bf16
            if sink_key is not None:
                layer.register_buffer(
                    "_c4_rotated_sink_key",
                    (sink_key.float() @ hadamard) * 0.08838834764831845,
                    persistent=False,
                )

        if getattr(impl, "enable_kv_center", False):
            from vllm.model_executor.models.utils import extract_layer_index

            center_prefix = getattr(impl, "kv_sharing_target_layer_name", None) or self.prefix
            layer_idx = extract_layer_index(center_prefix)
            path = Path(vllm_config.model_config.model) / "kv_center" / f"{layer_idx}.pt"
            if not path.exists():
                logger.warning_once(
                    "[c4/kv_center] layer %d: %s missing; disabling K centering on layers without kv_center.",
                    layer_idx,
                    path,
                )
                impl.enable_kv_center = False
            else:
                center = torch.load(path, weights_only=True, map_location="cpu")[0].reshape(-1, layer.head_size)
                total_heads = center.shape[0]
                if total_heads != layer.num_kv_heads:
                    tp_rank = get_tensor_model_parallel_rank()
                    tp_size = get_tensor_model_parallel_world_size()
                    if total_heads >= tp_size:
                        if total_heads % tp_size != 0:
                            raise RuntimeError(
                                f"[c4/kv_center] layer {layer_idx}: {total_heads} kv heads cannot split across TP={tp_size}"
                            )
                        first_head = tp_rank * layer.num_kv_heads
                    else:
                        first_head = tp_rank // (tp_size // total_heads) * layer.num_kv_heads
                    center = center[first_head : first_head + layer.num_kv_heads]
                sink_key = getattr(layer, "sink_key", None)
                device = sink_key.device if sink_key is not None else layer.v_cache_scale.device
                center = center.to(device=device, dtype=target_dtype)
                layer.register_buffer("_c4_k_center", center, persistent=False)
                if sink_key is not None:
                    centered_sink = sink_key.float() - center.reshape_as(sink_key).float()
                    layer.register_buffer("_c4_centered_sink_key", centered_sink, persistent=False)
                    if getattr(layer, "_c4_qk_hadamard", None) is not None:
                        layer.register_buffer(
                            "_c4_rotated_sink_key",
                            (centered_sink @ layer._c4_qk_hadamard) * 0.08838834764831845,
                            persistent=False,
                        )

        raw = layer.v_cache_scale.data
        if bool((raw == 0).any()):
            raw[raw == 0] = 127
        descale = torch.exp2(raw.to(torch.float32) - 127.0)
        layer.v_cache_scale_float_reciprocal = torch.nn.Parameter(
            (1.0 / descale).to(target_dtype),
            requires_grad=False,
        )

    def apply(
        self,
        layer: torch.nn.Module,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache,
        attn_metadata,
        attn_type,
        scale,
        output,
    ) -> torch.Tensor:
        raise RuntimeError(
            "AscendC4MXFPKVCacheAttentionMethod.apply should not be called. "
            "C4-MXFP KV cache quantization is handled by AscendC4Hot128AttentionBackend."
        )
