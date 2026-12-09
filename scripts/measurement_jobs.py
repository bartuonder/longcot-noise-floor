"""Job files of the system measurements; the training matrix is in `make_jobs`."""

import argparse
from collections.abc import Sequence
from functools import partial
from pathlib import Path

import yaml

from scripts.jobs import Job, Stage
from scripts.make_jobs import BASE_MODELS, TRAIN_PYTHON, VLLM_PYTHON, checksum_stage

QUANT_PYTHON = "{venvs}/quant/bin/python"
DATA = "{volume}/data"
SYSTEM = "{out}/system"
GPU_COUNTS = (1, 2, 4)
# One pod per model, so the four schemes of a model are compared on the same card.
QUANT_MODELS = {"base": "base-0.5b", "lora": "lora-d1-t1", "full": "full-d1-t1"}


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


def quant_job(gpu_type: str, hours: float, kind: str) -> Job:
    """One model (base, merged LoRA or full): bf16, FP8, FP8 KV cache and AWQ."""
    inputs = "{volume}/inputs"
    name = QUANT_MODELS[kind]
    stages = [check_data()]
    if kind != "base":
        stages.append(
            stage("fetch", TRAIN_PYTHON, "-m", "serve.fetch", "--runs", name, "--out", inputs)
        )
    if kind == "base":
        model, pinned = BASE_MODELS[name]
    elif kind == "lora":
        model, pinned = f"{{volume}}/served/{name}", None
        stages.append(
            stage(
                "export-lora",
                TRAIN_PYTHON,
                "-m",
                "src.train.export",
                "--run",
                f"{inputs}/{name}/train",
                "--out",
                model,
            )
        )
    else:
        model, pinned = f"{inputs}/{name}/model", None
    models = {name: (model, pinned)}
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
        run_id=f"quant-{kind}",
        purpose=f"quantized serving accuracy and cost of {name}",
        gpu_type=gpu_type,
        disk_gb=60,
        estimated_hours=hours,
        needs_data=True,
        environments=["train", "vllm", "quant"],
        stages=[*stages, checksum_stage()],
    )


def quant_kv_job(gpu_type: str, hours: float) -> Job:
    """Post-hoc: the FP8 KV cache with calibrated scales, all three models on one pod.

    The base bf16 evaluation is repeated to show how much a second pod changes it.
    """
    inputs = "{volume}/inputs"
    base, pinned = BASE_MODELS[QUANT_MODELS["base"]]
    lora, full = QUANT_MODELS["lora"], QUANT_MODELS["full"]
    sources = {
        QUANT_MODELS["base"]: (base, ["--revision", pinned]),
        lora: (f"{{volume}}/served/{lora}", []),
        full: (f"{inputs}/{full}/model", []),
    }
    export = ["-m", "src.train.export", "--run", f"{inputs}/{lora}/train"]
    stages = [
        check_data(),
        stage("fetch", TRAIN_PYTHON, "-m", "serve.fetch", "--runs", lora, full, "--out", inputs),
        stage("export-lora", TRAIN_PYTHON, *export, "--out", sources[lora][0]),
    ]
    for name, (model, extra) in sources.items():
        stages.append(
            stage(
                f"quantize-{name}-fp8kvcal",
                QUANT_PYTHON,
                "-m",
                "serve.quantize",
                "--model",
                model,
                *extra,
                "--scheme",
                "fp8kvcal",
                "--calibration",
                f"{DATA}/subset1.parquet",
                "--out",
                f"{{volume}}/quant/{name}-fp8kvcal",
                "--record",
                f"{{out}}/quantization/{name}-fp8kvcal.json",
            )
        )

    def evaluation(name: str, scheme: str, source: str, extra: Sequence[str]) -> Stage:
        model_id = f"{name}.{scheme}"
        return stage(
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

    for name, (_, extra) in sources.items():
        stages.append(evaluation(name, "fp8kvcal", f"{{volume}}/quant/{name}-fp8kvcal", []))
        if name == QUANT_MODELS["base"]:
            stages.append(evaluation(f"{name}-recheck", "bf16", base, extra))
    return Job(
        run_id="quant-kvcal",
        purpose="calibrated FP8 KV cache of base, lora and full (post-hoc)",
        gpu_type=gpu_type,
        disk_gb=60,
        estimated_hours=hours,
        needs_data=True,
        environments=["train", "vllm", "quant"],
        stages=[*stages, checksum_stage()],
    )


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    quant = {f"quant-{kind}": partial(quant_job, kind=kind) for kind in QUANT_MODELS}
    make = {"single": bench_job, "distributed": distributed_job, **quant}
    make["quant-kvcal"] = quant_kv_job
    parser.add_argument("job", choices=list(make))
    parser.add_argument("--gpu-type", required=True)
    parser.add_argument("--hours", type=float, required=True)
    parser.add_argument("--out", type=Path, default=Path("jobs"))
    args = parser.parse_args(argv)
    job = make[args.job](args.gpu_type, args.hours)
    path = args.out / f"{job.run_id}.yaml"
    path.write_text(
        yaml.safe_dump(job.model_dump(mode="json"), sort_keys=False, width=100), encoding="utf-8"
    )
    print(path)


if __name__ == "__main__":
    main()
