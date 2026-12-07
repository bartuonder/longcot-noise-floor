"""Serving measurements, without a GPU."""

import pytest

from serve import kv_cache

QWEN_HALF = {
    "num_hidden_layers": 24,
    "num_attention_heads": 14,
    "num_key_value_heads": 2,
    "hidden_size": 896,
}
LOG = """INFO x [gpu_worker.py:298] Available KV cache memory: 37.62 GiB
INFO x [kv_cache_utils.py:1087] GPU KV cache size: 3,287,104 tokens
"""


def test_computed_kv_size_matches_the_engine_report():
    assert kv_cache.bytes_per_token(QWEN_HALF) == 12288
    assert kv_cache.bytes_per_token(QWEN_HALF, "fp8") == 6144
    row = kv_cache.report_row("m", QWEN_HALF, LOG, dtype="bfloat16", gpu="G", pod_id="p")
    assert row["measured_bytes_per_token"] == pytest.approx(12288, rel=0.001)
    assert row["sequences_of_16384_tokens"] == 200
    assert (row["gpu"], row["pod_id"]) == ("G", "p")


def test_a_log_without_a_report_is_an_error():
    with pytest.raises(ValueError, match="no KV cache report"):
        kv_cache.parse_engine_log("nothing here")
