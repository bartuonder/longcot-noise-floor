"""Apply calibrated KV scales when vLLM 0.11.0's Triton backend reads an FP8 cache.

The cache is written as value / scale, but with an FP8 query the kernel uses the
stored codes as they are. Both factors are linear, so they are applied around it.
"""

import logging
import os
from collections.abc import Callable
from typing import Any

logger = logging.getLogger(__name__)

# Set for the engine process, which vLLM may spawn instead of fork.
FLAG = "SERVE_KV_SCALES_ON_READ"


def descaled(forward: Callable[..., Any]) -> Callable[..., Any]:
    """`TritonAttentionImpl.forward` with the scales applied; a no-op at scale 1."""

    def wrapped(self, layer, query, key, value, kv_cache, attn_metadata, *args, **kwargs):
        if attn_metadata is None or not self.kv_cache_dtype.startswith("fp8"):
            return forward(self, layer, query, key, value, kv_cache, attn_metadata, *args, **kwargs)
        softmax_scale = self.scale
        self.scale = softmax_scale * layer._k_scale_float
        try:
            output = forward(
                self, layer, query, key, value, kv_cache, attn_metadata, *args, **kwargs
            )
        finally:
            self.scale = softmax_scale
        output[: attn_metadata.num_actual_tokens].mul_(layer._v_scale)
        if not getattr(wrapped, "reported", False):
            wrapped.reported = True
            logger.warning(
                "applying KV scales on read, first layer k=%g v=%g",
                layer._k_scale_float,
                layer._v_scale_float,
            )
        return output

    return wrapped


def patch() -> None:
    from vllm.v1.attention.backends.triton_attn import TritonAttentionImpl

    if not getattr(TritonAttentionImpl, "kv_scales_applied", False):
        TritonAttentionImpl.forward = descaled(TritonAttentionImpl.forward)
        TritonAttentionImpl.kv_scales_applied = True


def apply_kv_scales() -> None:
    """Patch the backend here and in the engine process started afterwards."""
    os.environ[FLAG] = "1"
    patch()


# A spawned engine imports the main module again, and with it this one.
if os.environ.get(FLAG):
    patch()
