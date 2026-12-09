"""The measurement job files call modules that exist, with the names reports read."""

import importlib.util
from functools import partial
from pathlib import Path

import pytest

from scripts import measurement_jobs
from scripts.jobs import Job
from scripts.pod.supervisor import fill
from src.common.config import load_config

REPO = Path(__file__).resolve().parents[1]
QUANT = tuple(f"quant-{kind}" for kind in measurement_jobs.QUANT_MODELS)
JOBS = ("measure-single", "measure-distributed", *QUANT, "quant-kvcal")
QUANT_KINDS = tuple(measurement_jobs.QUANT_MODELS)
VALUES = {"repo": "/r", "venvs": "/v", "volume": "/w", "out": "/w/out"}


@pytest.mark.parametrize("name", JOBS)
def test_committed_job_files_match_the_generator(name):
    job = load_config(REPO / "jobs" / f"{name}.yaml", Job)
    make = {
        "measure-single": measurement_jobs.bench_job,
        "measure-distributed": measurement_jobs.distributed_job,
        "quant-kvcal": measurement_jobs.quant_kv_job,
        **{f"quant-{k}": partial(measurement_jobs.quant_job, kind=k) for k in QUANT_KINDS},
    }[name]
    assert job == make(job.gpu_type, job.estimated_hours)


@pytest.mark.parametrize("name", JOBS)
def test_every_stage_runs_an_existing_module_in_an_installed_environment(name):
    job = load_config(REPO / "jobs" / f"{name}.yaml", Job)
    for stage in job.stages:
        command = fill(stage.command, VALUES)
        environment = command[0].split("/")[2]
        assert environment in job.environments, stage.name
        for index, part in enumerate(command):
            if part == "-m" and command[index + 1] not in ("gpu", "pytest"):
                assert importlib.util.find_spec(command[index + 1]), command[index + 1]
        assert not [p for p in command if "{" in p], stage.name


def test_distributed_uses_one_pod_with_four_gpus_and_runs_one_gpu_first():
    job = measurement_jobs.distributed_job("G", 1)
    assert job.gpu_count == 4
    names = [s.name for s in job.stages]
    assert names.index("distributed-1") < names.index("distributed-2")


def test_quantization_covers_three_models_in_four_schemes_one_model_per_pod():
    evaluations, quantized = [], []
    for kind in QUANT_KINDS:
        names = [s.name for s in measurement_jobs.quant_job("G", 1, kind).stages]
        own = [n.removeprefix("eval-") for n in names if n.startswith("eval-")]
        assert len({n.rsplit(".", 1)[0] for n in own}) == 1
        assert ("export-lora" in names) == (kind == "lora")
        assert ("fetch" in names) == (kind != "base")
        evaluations += own
        quantized += [n for n in names if n.startswith("quantize-")]
    assert len(set(evaluations)) == 12
    assert "full-d1-t1.fp8kv" in evaluations and "base-0.5b.bf16" in evaluations
    assert len(quantized) == 6


def test_calibrated_kv_job_evaluates_three_models_and_rechecks_the_base():
    names = [s.name for s in measurement_jobs.quant_kv_job("G", 1).stages]
    assert [n.removeprefix("eval-") for n in names if n.startswith("eval-")] == [
        "base-0.5b.fp8kvcal",
        "base-0.5b-recheck.bf16",
        "lora-d1-t1.fp8kvcal",
        "full-d1-t1.fp8kvcal",
    ]
    assert len([n for n in names if n.startswith("quantize-")]) == 3
    assert max(names.index(n) for n in names if n.startswith("quantize-")) < names.index(
        "eval-base-0.5b.fp8kvcal"
    )
