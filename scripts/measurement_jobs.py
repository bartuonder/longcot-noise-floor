"""Job files of the system measurements; the training matrix is in `make_jobs`."""

import argparse
from collections.abc import Sequence
from pathlib import Path

import yaml

from scripts.jobs import Job, Stage
from scripts.make_jobs import BASE_MODELS, TRAIN_PYTHON, VLLM_PYTHON, checksum_stage

QUANT_PYTHON = "{venvs}/quant/bin/python"
DATA = "{volume}/data"
SYSTEM = "{out}/system"
GPU_COUNTS = (1, 2, 4)


def stage(name: str, *command: str, progress: Sequence[str] = (), stall: float = 30) -> Stage:
    return Stage(name=name, command=list(command), progress=list(progress), stall_minutes=stall)


def check_data() -> Stage:
    return stage("check-data", TRAIN_PYTHON, "-m", "scripts.check_data", DATA)


def bench_job(gpu_type: str, hours: float) -> Job:
    """Attention, compile and profiler, loss kernels and inference on one GPU."""
    bench = [TRAIN_PYTHON, "-m"]
    tests = ["tests/test_gpu_packing.py", "tests/test_kernel.py", "-m", "gpu", "-v"]
    stages = [
        check_data(),
        stage("gpu-tests", *bench, "pytest", *tests),
        stage("attention", *bench, "bench.attention", "--out", SYSTEM),
        stage(
            "compile",
            *bench,
            "bench.compile",
            "--data",
            f"{DATA}/subset1.parquet",
            "--out",
            SYSTEM,
        ),
        stage("kernel", *bench, "bench.kernel", "--out", SYSTEM),
        stage("inference-hf", *bench, "serve.throughput", "--backend", "hf", "--out", SYSTEM),
        stage(
            "inference-vllm",
            VLLM_PYTHON,
            "-m",
            "serve.throughput",
            "--backend",
            "vllm",
            "--out",
            SYSTEM,
        ),
        checksum_stage(),
    ]
    return Job(
        run_id="measure-single",
        purpose="attention, compile, loss kernel and inference measurements",
        gpu_type=gpu_type,
        estimated_hours=hours,
        needs_data=True,
        stages=stages,
    )


def distributed_job(gpu_type: str, hours: float) -> Job:
    """1, 2 and 4 GPUs of one pod, after a correctness test on those GPUs."""
    stages = [
        check_data(),
        stage("gpu-tests", TRAIN_PYTHON, "-m", "pytest", "tests/test_distributed.py", "-v"),
    ]
    for count in GPU_COUNTS:
        stages.append(
            stage(
                f"distributed-{count}",
                TRAIN_PYTHON,
                "-m",
                "torch.distributed.run",
                "--standalone",
                f"--nproc_per_node={count}",
                "-m",
                "bench.distributed",
                "--data",
                f"{DATA}/subset1.parquet",
                "--out",
                SYSTEM,
            )
        )
    return Job(
        run_id="measure-distributed",
        purpose="DDP and FSDP scaling",
        gpu_type=gpu_type,
        gpu_count=max(GPU_COUNTS),
        estimated_hours=hours,
        needs_data=True,
        environments=["train"],
        stages=[*stages, checksum_stage()],
    )


def quant_job(gpu_type: str, hours: float) -> Job:
    """Base, one merged LoRA and one full model: bf16, FP8, FP8 KV cache and AWQ."""
    inputs = "{volume}/inputs"
    base, revision = BASE_MODELS["base-0.5b"]
    models = {
        "base-0.5b": (base, revision),
        "lora-d1-t1": ("{volume}/served/lora-d1-t1", None),
        "full-d1-t1": (f"{inputs}/full-d1-t1/model", None),
    }
    runs = ["lora-d1-t1", "full-d1-t1"]
    stages = [
        check_data(),
        stage("fetch", TRAIN_PYTHON, "-m", "serve.fetch", "--runs", *runs, "--out", inputs),
        stage(
            "export-lora",
            TRAIN_PYTHON,
            "-m",
            "src.train.export",
            "--run",
            f"{inputs}/lora-d1-t1/train",
            "--out",
            models["lora-d1-t1"][0],
        ),
    ]
    for name, (model, pinned) in models.items():
        extra = ["--revision", pinned] if pinned else []
        for scheme in ("fp8", "awq"):
            stages.append(
                stage(
                    f"quantize-{name}-{scheme}",
                    QUANT_PYTHON,
                    "-m",
                    "serve.quantize",
                    "--model",
                    model,
                    *extra,
                    "--scheme",
                    scheme,
                    "--calibration",
                    f"{DATA}/subset1.parquet",
                    "--out",
                    f"{{volume}}/quant/{name}-{scheme}",
                    "--record",
                    f"{{out}}/quantization/{name}-{scheme}.json",
                )
            )
    for name, (model, pinned) in models.items():
        for scheme in ("bf16", "fp8", "fp8kv", "awq"):
            quantized = scheme in ("fp8", "awq")
            source = f"{{volume}}/quant/{name}-{scheme}" if quantized else model
            extra = ["--revision", pinned] if pinned and not quantized else []
            model_id = f"{name}.{scheme}"
            stages.append(
                stage(
                    f"eval-{model_id}",
                    VLLM_PYTHON,
                    "-m",
                    "serve.evaluate",
                    "--model",
                    source,
                    *extra,
                    "--name",
                    name,
                    "--scheme",
                    scheme,
                    "--validation",
                    f"{DATA}/validation.parquet",
                    "--out",
                    "{out}/generations",
                    progress=[f"generations/{model_id}/math500.raw.jsonl"],
                )
            )
    return Job(
        run_id="measure-quantization",
        purpose="quantized serving accuracy and cost",
        gpu_type=gpu_type,
        disk_gb=60,
        estimated_hours=hours,
        needs_data=True,
        environments=["train", "vllm", "quant"],
        stages=[*stages, checksum_stage()],
    )


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", choices=["single", "distributed", "quantization"])
    parser.add_argument("--gpu-type", required=True)
    parser.add_argument("--hours", type=float, required=True)
    parser.add_argument("--out", type=Path, default=Path("jobs"))
    args = parser.parse_args(argv)
    make = {"single": bench_job, "distributed": distributed_job, "quantization": quant_job}
    job = make[args.job](args.gpu_type, args.hours)
    path = args.out / f"{job.run_id}.yaml"
    path.write_text(
        yaml.safe_dump(job.model_dump(mode="json"), sort_keys=False, width=100), encoding="utf-8"
    )
    print(path)


if __name__ == "__main__":
    main()
