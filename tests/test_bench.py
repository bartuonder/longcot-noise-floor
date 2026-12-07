"""Benchmark code on the tiny model; the numbers themselves come from pods."""

import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from bench import attention, common, kernel
from bench import compile as compile_bench
from src.train.loop import _batch_loss
from src.train.model import prepare_model
from tests.tiny import tiny_examples, tiny_model

CPU = torch.device("cpu")


def prepared(implementation="sdpa"):
    config = common.bench_config("full", f"attention={implementation}")
    return prepare_model(tiny_model(attention=implementation), config), config


@pytest.mark.parametrize("bucket", [None, 64])
def test_the_measured_step_is_the_training_loss(bucket):
    model, config = prepared()
    examples = tiny_examples(8)
    expected = _batch_loss(model, examples, config, CPU, max_tokens=200, backward=True)
    reference = [p.grad.clone() for p in model.parameters() if p.grad is not None]
    groups = compile_bench.group_by_tokens(examples, 200, padded=False)
    loss = common.training_step(model, groups, config, CPU, bucket=bucket)
    assert loss == pytest.approx(expected, rel=1e-5)
    for grad, wanted in zip(
        (p.grad for p in model.parameters() if p.grad is not None), reference, strict=True
    ):
        torch.testing.assert_close(grad, wanted, rtol=1e-4, atol=1e-6)


def test_bucket_padding_adds_one_ignored_sequence():
    batch = common.collate_packed(tiny_examples(2))
    padded = common.pad_to_bucket(batch, 64)
    width = batch.input_ids.shape[1]
    assert padded.input_ids.shape[1] % 64 == 0
    assert (padded.labels[0, width:] == common.IGNORE_INDEX).all()
    assert padded.position_ids[0, width] == 0


def test_attention_benchmark_rows():
    rows = attention.run(
        lambda implementation, device: prepared(implementation)[0],
        CPU,
        implementations=("eager", "sdpa"),
        lengths=(16, 32),
        warmup=1,
        repeats=3,
    )
    assert [(r["attention"], r["length"]) for r in rows] == [
        ("eager", 16),
        ("eager", 32),
        ("sdpa", 16),
        ("sdpa", 32),
    ]
    assert all(r["status"] == "ok" and r["tokens_per_second"] > 0 for r in rows)
    assert all({"gpu", "pod_id"} <= set(r) for r in rows)


def test_running_out_of_memory_is_recorded():
    def step():
        raise torch.cuda.OutOfMemoryError("full")

    assert common.measure(step, CPU) == {"status": "oom"}


def test_compile_counts_graphs():
    model, _ = prepared()
    config = common.bench_config("full", "attention=sdpa", "micro_batch_tokens=200")
    batches = compile_bench.global_batches(tiny_examples(32), config, 3)
    # aot_eager traces graphs without generating native code.
    result = compile_bench.run_mode(
        model, batches, config, CPU, compiled=True, bucket=None, backend="aot_eager"
    )
    assert result["status"] == "ok"
    assert result["graphs_first_step"] >= 1


def test_profile_writes_a_trace_and_ranks_operators(tmp_path):
    model, config = prepared()
    groups = [tiny_examples(4)]
    rows = compile_bench.profile(
        lambda: common.training_step(model, groups, config, CPU), CPU, tmp_path, steps=1
    )
    assert json.loads((tmp_path / "trace.json").read_text())["traceEvents"]
    shares = [r["share"] for r in rows]
    assert shares == sorted(shares, reverse=True)


def test_kernel_benchmark_compares_the_same_loss():
    functions = {"naive": kernel.naive, "chunked_pytorch": kernel.chunked}
    rows = kernel.run(
        functions,
        CPU,
        lengths=(8,),
        hidden_size=16,
        vocab=50,
        dtype=torch.float32,
        warmup=1,
        repeats=2,
    )
    assert [r["head_gradient"] for r in rows] == [True, True, False, False]
    assert rows[0]["loss"] == pytest.approx(rows[1]["loss"], rel=1e-5)


def test_pod_modules_do_not_need_analysis_packages():
    """The training environment on pods has neither scipy nor matplotlib."""
    modules = "bench.attention, bench.compile, bench.kernel, bench.distributed"
    block = "import sys; sys.modules['scipy'] = sys.modules['matplotlib'] = None; "
    command = [sys.executable, "-c", f"{block}import {modules}"]
    done = subprocess.run(
        command, cwd=Path(__file__).parents[1], capture_output=True, text=True, timeout=300
    )
    assert done.returncode == 0, done.stderr[-2000:]
