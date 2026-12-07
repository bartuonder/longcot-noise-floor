"""Serving measurements, without a GPU."""

import pytest
import torch

from serve import kv_cache, throughput
from tests.tiny import VOCAB, tiny_model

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


def test_both_backends_are_asked_for_the_same_tokens():
    lengths = throughput.requested_lengths(40)
    assert lengths == throughput.requested_lengths(40)
    assert all(64 <= n <= 1024 for n in lengths) and len(set(lengths)) > 20
    assert throughput.request_count(1) == 16 and throughput.request_count(128) == 256


def test_hf_batches_are_left_padded():
    ids, mask = throughput.left_padded([[5, 6, 7], [8]], pad=0)
    assert ids.tolist() == [[5, 6, 7], [0, 0, 8]]
    assert mask.tolist() == [[1, 1, 1], [0, 0, 1]]


def test_hf_generation_runs_every_batch_to_its_longest_request():
    model = tiny_model().eval()
    produced = []
    original = model.generate

    def generate(**kwargs):
        output = original(**kwargs)
        produced.append(output.shape[1] - kwargs["input_ids"].shape[1])
        return output

    model.generate = generate
    prompts = [[1, 2], [3], [4, 5, 6]]
    with torch.no_grad():
        tokens = throughput.run_hf(model, prompts, [3, 5, 4], 2, pad=VOCAB - 1)
    assert produced == [5, 4]
    assert tokens == 12
    row = throughput.row("hf", 2, prompts, tokens, 2.0)
    assert row["output_tokens_per_second"] == 6 and row["prompt_tokens"] == 6
