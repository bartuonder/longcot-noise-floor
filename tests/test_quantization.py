"""Quantization measurements without a GPU or llm-compressor."""

import json
import math
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from eval.benchmarks import Question
from eval.generate import Completion, StubGenerator
from scripts.report import tex
from scripts.report.runs import find_evaluations
from scripts.tables import read_csv
from serve import evaluate, kv_scales, quant_report, quantize
from src.train.data import Example


class Tokenizer:
    def apply_chat_template(self, messages, **kwargs):
        return [len(messages[-1]["content"]), 1, 2]


def test_variant_evaluation_writes_what_the_analysis_reads(tmp_path):
    questions = [Question(f"q{i}", "x" * (i + 1), "2") for i in range(500)]
    reply = Completion([5, 151645], r"<think>a</think> \boxed{2}", "stop")
    summary = evaluate.evaluate_variant(
        StubGenerator(lambda request: reply),
        Tokenizer(),
        questions,
        model_id="base-0.5b.fp8",
        out_dir=tmp_path / "job" / "generations",
        samples=8,
    )
    assert summary["accuracy"] == 1.0
    folder = tmp_path / "job" / "generations" / "base-0.5b.fp8"
    assert read_csv(folder / "timing.csv")[0]["new_samples"] == "4000"
    (folder / "meta.json").write_text(
        json.dumps({"seeds": {"eval_base": 0}, "hardware": {"gpus": ["G"], "pod_id": "p"}})
    )
    assert [k.model_id for k in find_evaluations(tmp_path)] == ["base-0.5b.fp8"]

    (folder / "timing.csv").write_text(
        "benchmark,new_samples,new_tokens,seconds\nmath500,4000,8000,3600\n"
    )
    log = (
        "Model loading took 0.5 GiB and 1.0 seconds\n"
        "Available KV cache memory: 10.00 GiB\nGPU KV cache size: 1,638,400 tokens\n"
    )
    row = quant_report.variant_row(folder, log, price_per_hour=2.0)
    assert (row["model_id"], row["scheme"]) == ("base-0.5b", "fp8")
    assert row["samples_per_question"] == 8
    assert row["weight_gib"] == 0.5 and row["sequences_of_16384_tokens"] == 100
    assert row["usd_per_1000_correct"] == 0.5

    (tmp_path / "job" / "logs").mkdir()
    (tmp_path / "job" / "logs" / "eval-base-0.5b.fp8.log").write_text(log)
    other = tmp_path / "other"
    (other / "logs").mkdir(parents=True)
    shutil.copytree(folder, other / "generations" / "full-d1-t1.awq")
    (other / "logs" / "eval-full-d1-t1.awq.log").write_text(log)
    rows = quant_report.collect([tmp_path / "job", other], price_per_hour=2.0)
    assert [(r["model_id"], r["scheme"]) for r in rows] == [
        ("base-0.5b", "fp8"),
        ("full-d1-t1", "awq"),
    ]
    with pytest.raises(ValueError, match="two job folders"):
        quant_report.collect([other, other], price_per_hour=2.0)

    header = (folder / "summary.csv").read_text().splitlines()[0].split(",")
    values = {name: "0" for name in header}
    (folder / "summary.csv").write_text(
        ",".join(header) + "\n" + ",".join(values[name] for name in header) + "\n"
    )
    assert quant_report.variant_row(folder, log, price_per_hour=2.0)["usd_per_1000_correct"] == ""


def test_nll_is_binned_by_position_in_the_response():
    example = Example([10, 11, 12, 13, 14, 15], prompt_length=2)
    entries = [None] + [
        {token: SimpleNamespace(logprob=-float(i)), 99: SimpleNamespace(logprob=0.0)}
        for i, token in enumerate(example.input_ids[1:], start=1)
    ]
    rows = evaluate.nll_by_position([entries], [example], bin_size=3)
    assert [(r["position_from"], r["tokens"]) for r in rows] == [(0, 3), (3, 1)]
    assert rows[0]["mean_nll"] == pytest.approx(3.0)
    assert math.isclose(rows[1]["mean_nll"], 5.0)
    with pytest.raises(ValueError, match="log probabilities"):
        evaluate.nll_by_position([entries[:-1]], [example])


def test_calibration_traces_are_truncated_and_hashed(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    path = tmp_path / "subset.parquet"
    pq.write_table(pa.table({"input_ids": [[1, 2, 3, 4], [5, 6]], "prompt_length": [1, 1]}), path)
    rows = quantize.calibration_ids(path, samples=5, max_length=3)
    assert rows == [[1, 2, 3], [5, 6]]
    assert quantize.digest(rows) != quantize.digest(rows[:1])


def test_quant_environment_modules_import_without_optional_packages():
    """The quant environment has no scipy, math-verify or matplotlib."""
    block = "import sys; sys.modules['scipy'] = sys.modules['matplotlib'] = None; "
    block += "sys.modules['math_verify'] = None; "
    command = [sys.executable, "-c", block + "import serve.quantize"]
    done = subprocess.run(
        command, cwd=Path(__file__).parents[1], capture_output=True, text=True, timeout=300
    )
    assert done.returncode == 0, done.stderr[-2000:]


def test_calibrated_kv_scales_are_applied_around_the_attention_kernel():
    import torch

    seen = []

    def forward(impl, layer, query, key, value, kv_cache, metadata, output=None):
        seen.append(impl.scale)
        return torch.ones(3, 2) if output is None else output

    impl = SimpleNamespace(scale=0.5, kv_cache_dtype="fp8")
    layer = SimpleNamespace(_k_scale_float=0.25, _v_scale_float=0.1, _v_scale=torch.tensor(0.1))
    metadata = SimpleNamespace(num_actual_tokens=2)
    wrapped = kv_scales.descaled(forward)

    out = wrapped(impl, layer, None, None, None, None, metadata)
    assert seen == [0.125] and impl.scale == 0.5
    assert out[:2].eq(torch.tensor(0.1)).all() and out[2:].eq(1).all()

    impl.kv_cache_dtype = "auto"
    assert wrapped(impl, layer, None, None, None, None, metadata).eq(1).all()
    assert seen[-1] == 0.5


def test_post_hoc_variants_are_marked_in_the_tables():
    assert tex.posthoc("fp8kvcal") == "fp8kvcal (post-hoc)"
    assert tex.posthoc("base-0.5b-recheck.bf16").endswith("(post-hoc)")
    assert tex.posthoc("fp8kv") == "fp8kv"


def test_system_table_marks_post_hoc_rows():
    old = {"model_id": "base-0.5b", "scheme": "fp8kv"}
    assert tex.marked(old) == old
    assert tex.marked({"model_id": "base-0.5b", "scheme": "fp8kvcal"})["model_id"] == (
        "base-0.5b (post-hoc)"
    )
    assert tex.marked({"model_id": "base-0.5b-recheck", "scheme": "bf16"})["model_id"].endswith(
        "(post-hoc)"
    )
    assert tex.marked({"kernel": "x"}) == {"kernel": "x"}
