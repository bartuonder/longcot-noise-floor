"""The measurement job files call modules that exist, with the names reports read."""

import importlib.util
from pathlib import Path

import pytest

from scripts import measurement_jobs
from scripts.jobs import Job
from scripts.pod.supervisor import fill
from src.common.config import load_config

REPO = Path(__file__).resolve().parents[1]
JOBS = ("measure-single", "measure-distributed", "measure-quantization")
VALUES = {"repo": "/r", "venvs": "/v", "volume": "/w", "out": "/w/out"}


@pytest.mark.parametrize("name", JOBS)
def test_committed_job_files_match_the_generator(name):
    job = load_config(REPO / "jobs" / f"{name}.yaml", Job)
    make = {
        "measure-single": measurement_jobs.bench_job,
        "measure-distributed": measurement_jobs.distributed_job,
        "measure-quantization": measurement_jobs.quant_job,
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


def test_quantization_covers_three_models_in_four_schemes():
    job = measurement_jobs.quant_job("G", 1)
    evaluations = [s.name.removeprefix("eval-") for s in job.stages if s.name.startswith("eval-")]
    assert len(evaluations) == 12
    assert "full-d1-t1.fp8kv" in evaluations and "base-0.5b.bf16" in evaluations
    quantized = [s.name for s in job.stages if s.name.startswith("quantize-")]
    assert len(quantized) == 6
