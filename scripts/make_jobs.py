"""Generate the job files so the run matrix is written down in one place."""

import argparse
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import yaml

from scripts.jobs import Job, Stage

BASE_MODELS = {
    "base-0.5b": ("Qwen/Qwen2.5-0.5B-Instruct", "7ae557604adf67be50417f59c2c2f167def9a775"),
    "base-1.5b": ("Qwen/Qwen2.5-1.5B-Instruct", "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"),
}
BENCHMARKS = ("math500", "amc23", "aime24")
TRAIN_PYTHON = "{venvs}/train/bin/python"
VLLM_PYTHON = "{venvs}/vllm/bin/python"


def eval_stage(
    name: str,
    *,
    model: str,
    model_id: str,
    revision: str | None = None,
    benchmarks: Sequence[str] = BENCHMARKS,
    base_seed: int = 0,
    folder: str = "generations",
) -> Stage:
    command = [VLLM_PYTHON, "-m", "eval.main", "--model", model, "--model-id", model_id]
    if revision:
        command += ["--revision", revision]
    command += ["--out", "{out}/" + folder, "--base-seed", str(base_seed)]
    command += ["--benchmarks", *benchmarks]
    progress = [f"{folder}/{model_id}/{b}.raw.jsonl" for b in benchmarks]
    return Stage(name=name, command=command, progress=progress, stall_minutes=20)


def checksum_stage() -> Stage:
    return Stage(
        name="checksums",
        command=[TRAIN_PYTHON, "-m", "scripts.checksums", "write", "{out}"],
        stall_minutes=30,
    )


def replicate_stages(seeds: Sequence[int]) -> list[Stage]:
    """Independent sampling seeds to check the evaluation noise estimate."""
    model, revision = BASE_MODELS["base-0.5b"]
    return [
        eval_stage(
            f"eval-replicate-{seed}",
            model=model,
            revision=revision,
            model_id="base-0.5b",
            benchmarks=["math500"],
            base_seed=seed,
            folder=f"replicate-{seed}",
        )
        for seed in seeds
    ]


def base_eval_job(gpu_type: str, hours: float) -> Job:
    stages = [
        eval_stage(f"eval-{model_id}", model=model, revision=revision, model_id=model_id)
        for model_id, (model, revision) in BASE_MODELS.items()
    ]
    stages += replicate_stages((1, 2, 3))
    return Job(
        run_id="base-eval",
        purpose="base model evaluation",
        gpu_type=gpu_type,
        estimated_hours=hours,
        stages=[*stages, checksum_stage()],
        after_upload="stop",
    )


def train_stage(name: str, config: str, **overrides: object) -> Stage:
    settings = {
        "train_data": "{volume}/data/subset1.parquet",
        "validation_data": "{volume}/data/validation.parquet",
        "seed": 1,
    } | overrides
    command = [TRAIN_PYTHON, "-m", "src.train.main", "--config", f"configs/train/{config}.yaml"]
    command += ["--out", "{out}/" + name, "--set"]
    command += [f"{key}={value}" for key, value in settings.items()]
    return Stage(name=name, command=command, progress=[f"{name}/metrics.csv"])


def throughput_job(gpu_type: str, label: str, hours: float) -> Job:
    """Short runs of the real training path to compare GPU types and check memory."""
    short = {"stop_after_steps": 40, "checkpoint_minutes": 1000, "validate_every": 1000}
    lora = short | {"optim.learning_rate": 1e-4}
    large, revision = BASE_MODELS["base-1.5b"]
    stages = [
        Stage(
            name="check-data",
            command=[TRAIN_PYTHON, "-m", "scripts.check_data", "{volume}/data"],
        ),
        Stage(
            name="gpu-tests",
            command=[TRAIN_PYTHON, "-m", "pytest", "tests/test_gpu_packing.py", "-v"],
        ),
        train_stage("full", "full", run_id="bench-full", **short),
        train_stage("lora", "lora", run_id="bench-lora", **lora),
        train_stage(
            "lora-1.5b",
            "lora",
            run_id="bench-lora-1.5b",
            model=large,
            model_revision=revision,
            **lora,
        ),
        checksum_stage(),
    ]
    return Job(
        run_id=f"bench-{label}",
        purpose="training throughput and memory",
        gpu_type=gpu_type,
        estimated_hours=hours,
        needs_data=True,
        environments=["train"],
        stages=stages,
    )


def lr_pilot_job(gpu_type: str, hours: float) -> Job:
    """The preregistered LoRA learning rate choice, by validation loss at step 150."""
    short = {"stop_after_steps": 150, "checkpoint_minutes": 1000, "validate_every": 150}
    stages = [
        Stage(
            name="check-data",
            command=[TRAIN_PYTHON, "-m", "scripts.check_data", "{volume}/data"],
        ),
        *(
            train_stage(
                f"lr-{rate}",
                "lora",
                run_id=f"lr-pilot-{rate}",
                **{"optim.learning_rate": float(rate)},
                **short,
            )
            for rate in ("1e-4", "2e-4")
        ),
        # The base evaluation pod ran out of time before these two.
        *replicate_stages((2, 3)),
        checksum_stage(),
    ]
    return Job(
        run_id="lr-pilot",
        purpose="LoRA learning rate pilot",
        gpu_type=gpu_type,
        estimated_hours=hours,
        needs_data=True,
        stages=stages,
    )


@dataclass(frozen=True)
class Run:
    run_id: str
    method: str
    subset: int
    seed: int
    base: str = "base-0.5b"
    hours: float = 0.0
    replicates: tuple[int, ...] = ()


# Estimates from the A40 pilots: training at the measured tokens per second, plus an
# allowance for evaluating long answers (base answers took 0.35 h per model).
HOURS = {"full": 5.7, "lora": 6.2, "lora-1.5b": 12.2}
REPLICATE_HOURS = 0.7


def run_matrix() -> list[Run]:
    """The preregistered runs; the first one is launched alone as a health check."""
    runs = []
    for method in ("lora", "full"):
        for subset in (1, 2, 3):
            for seed in (1, 2):
                run = Run(f"{method}-d{subset}-t{seed}", method, subset, seed, hours=HOURS[method])
                runs.append(run)
        runs.append(Run(f"{method}-d1-t1-repeat", method, 1, 1, hours=HOURS[method]))
    # Full subset 1 / seed 1 is evaluated three more times to measure evaluation noise.
    first_full = next(i for i, r in enumerate(runs) if r.run_id == "full-d1-t1")
    runs[first_full] = replace(
        runs[first_full],
        replicates=(1, 2, 3),
        hours=HOURS["full"] + 3 * REPLICATE_HOURS,
    )
    runs.append(Run("lora-1.5b-d1-t1", "lora", 1, 1, "base-1.5b", HOURS["lora-1.5b"]))
    return runs


def training_job(run: Run, gpu_type: str, *, gpu_tests: bool = False) -> Job:
    model, revision = BASE_MODELS[run.base]
    # A merged LoRA model is rebuilt from base and adapter, so it is not uploaded.
    served = "{out}/model" if run.method == "full" else "{volume}/served/" + run.run_id
    stages = [
        Stage(
            name="check-data",
            command=[TRAIN_PYTHON, "-m", "scripts.check_data", "{volume}/data"],
        )
    ]
    if gpu_tests:
        tests = ["tests/test_gpu_packing.py", "tests/test_train.py"]
        stages.append(
            Stage(
                name="gpu-tests",
                command=[TRAIN_PYTHON, "-m", "pytest", "-m", "gpu", "-v", "-s", *tests],
            )
        )
    train = train_stage(
        "train",
        run.method,
        run_id=run.run_id,
        model=model,
        model_revision=revision,
        train_data="{volume}/data/subset" + f"{run.subset}.parquet",
        seed=run.seed,
    )
    export = Stage(
        name="export",
        command=[TRAIN_PYTHON, "-m", "src.train.export", "--run", "{out}/train", "--out", served],
        stall_minutes=30,
    )
    stages += [train, export, eval_stage("eval", model=served, model_id=run.run_id)]
    stages += [
        eval_stage(
            f"eval-replicate-{seed}",
            model=served,
            model_id=run.run_id,
            benchmarks=["math500"],
            base_seed=seed,
            folder=f"replicate-{seed}",
        )
        for seed in run.replicates
    ]
    return Job(
        run_id=run.run_id,
        purpose="training and evaluation",
        gpu_type=gpu_type,
        estimated_hours=run.hours + (0.2 if gpu_tests else 0.0),
        needs_data=True,
        stages=[*stages, checksum_stage()],
    )


def training_jobs(gpu_type: str) -> list[Job]:
    return [training_job(r, gpu_type, gpu_tests=i == 0) for i, r in enumerate(run_matrix())]


SHORT_SEEDS = (1, 2)


def short_job(method: str, gpu_type: str, hours: float) -> Job:
    """Short chain-of-thought control: subset 1, the same settings, the solution as target."""
    model, revision = BASE_MODELS["base-0.5b"]
    stages = [
        Stage(
            name="check-data",
            command=[TRAIN_PYTHON, "-m", "scripts.check_data", "{volume}/data"],
        )
    ]
    for seed in SHORT_SEEDS:
        run_id = f"{method}-short-d1-t{seed}"
        served = "{out}/model-t" + str(seed) if method == "full" else "{volume}/served/" + run_id
        stages += [
            train_stage(
                f"train-t{seed}",
                method,
                run_id=run_id,
                model=model,
                model_revision=revision,
                train_data="{volume}/data/short_subset1.parquet",
                validation_data="{volume}/data/short_validation.parquet",
                seed=seed,
            ),
            Stage(
                name=f"export-t{seed}",
                command=[
                    TRAIN_PYTHON,
                    "-m",
                    "src.train.export",
                    "--run",
                    "{out}/train-t" + str(seed),
                    "--out",
                    served,
                ],
                stall_minutes=30,
            ),
            eval_stage(f"eval-t{seed}", model=served, model_id=run_id),
        ]
    return Job(
        run_id=f"short-{method}-d1",
        purpose=f"short chain-of-thought control, {method} fine-tuning (post-hoc)",
        gpu_type=gpu_type,
        estimated_hours=hours,
        needs_data=True,
        stages=[*stages, checksum_stage()],
    )


def extension_job(label: str, run_ids: Sequence[str], gpu_type: str, hours: float) -> Job:
    """Continue the unfinished, non-looping MATH-500 responses of runs to 32,768 tokens."""
    stages: list[Stage] = []
    for run_id in run_ids:
        base = run_id == "base-0.5b"
        source = "base-eval" if base else run_id
        model, revision = BASE_MODELS["base-0.5b"] if base else (None, None)
        command_model = model or "{volume}/inputs/" + run_id + "/model"
        stages.append(
            Stage(
                name=f"fetch-{run_id}",
                command=[
                    TRAIN_PYTHON,
                    "-m",
                    "serve.fetch",
                    "--runs",
                    source,
                    "--out",
                    "{volume}/inputs",
                ],
                stall_minutes=30,
            )
        )
        if run_id.startswith("lora"):
            command_model = "{volume}/served/" + run_id
            stages.append(
                Stage(
                    name=f"export-{run_id}",
                    command=[
                        TRAIN_PYTHON,
                        "-m",
                        "src.train.export",
                        "--run",
                        "{volume}/inputs/" + run_id + "/train",
                        "--out",
                        command_model,
                    ],
                    stall_minutes=30,
                )
            )
        command = [VLLM_PYTHON, "-m", "eval.extend", "--model", command_model]
        if revision:
            command += ["--revision", revision]
        raw = "{volume}/inputs/" + source + f"/generations/{run_id}/math500.raw.jsonl"
        command += ["--model-id", run_id, "--source", raw, "--out", "{out}/extend"]
        stages.append(
            Stage(
                name=f"extend-{run_id}",
                command=command,
                progress=[f"extend/{run_id}/math500.extend.jsonl"],
                stall_minutes=60,
            )
        )
    return Job(
        run_id=f"extend-32k-{label}",
        purpose=f"32,768-token continuation of unfinished MATH-500 responses, {label} (post-hoc)",
        gpu_type=gpu_type,
        estimated_hours=hours,
        persistent_gb=60,
        stages=[*stages, checksum_stage()],
    )


def longmatch_job(gpu_type: str, hours: float) -> Job:
    """Full fine-tuning of `full-d1-t1` on the long traces of the problems of the short set."""
    run = Run("full-longmatch-d1-t1", "full", 1, 1, hours=hours)
    job = training_job(run, gpu_type)
    old = "train_data={volume}/data/subset1.parquet"
    new = "train_data={volume}/data/longmatch_subset1.parquet"
    stages = [
        stage.model_copy(
            update={"command": [new if part == old else part for part in stage.command]}
        )
        for stage in job.stages
    ]
    assert any(new in stage.command for stage in stages)
    return job.model_copy(
        update={"stages": stages, "purpose": "matched long-trace control (post-hoc)"}
    )


def write_job(job: Job, folder: Path) -> Path:
    path = folder / f"{job.run_id}.yaml"
    data = job.model_dump(mode="json", exclude_defaults=True)
    text = yaml.safe_dump(data, sort_keys=False, width=100)
    path.write_text(text, encoding="utf-8", newline="\n")
    return path


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("jobs"))
    commands = parser.add_subparsers(dest="kind", required=True)
    bench = commands.add_parser("throughput")
    bench.add_argument("--gpu-type", required=True)
    bench.add_argument("--label", required=True)
    bench.add_argument("--hours", type=float, required=True)
    base = commands.add_parser("base-eval")
    base.add_argument("--gpu-type", required=True)
    base.add_argument("--hours", type=float, required=True)
    pilot = commands.add_parser("lr-pilot")
    pilot.add_argument("--gpu-type", required=True)
    pilot.add_argument("--hours", type=float, required=True)
    matrix = commands.add_parser("training")
    matrix.add_argument("--gpu-type", required=True)
    short = commands.add_parser("short")
    short.add_argument("--method", choices=("full", "lora"), required=True)
    short.add_argument("--gpu-type", required=True)
    short.add_argument("--hours", type=float, required=True)
    match = commands.add_parser("longmatch")
    match.add_argument("--gpu-type", required=True)
    match.add_argument("--hours", type=float, required=True)
    extension = commands.add_parser("extension")
    extension.add_argument("--label", required=True)
    extension.add_argument("--runs", nargs="+", required=True)
    extension.add_argument("--gpu-type", required=True)
    extension.add_argument("--hours", type=float, required=True)
    args = parser.parse_args(argv)
    args.out.mkdir(exist_ok=True)
    if args.kind == "training":
        jobs = training_jobs(args.gpu_type)
    elif args.kind == "throughput":
        jobs = [throughput_job(args.gpu_type, args.label, args.hours)]
    elif args.kind == "lr-pilot":
        jobs = [lr_pilot_job(args.gpu_type, args.hours)]
    elif args.kind == "short":
        jobs = [short_job(args.method, args.gpu_type, args.hours)]
    elif args.kind == "longmatch":
        jobs = [longmatch_job(args.gpu_type, args.hours)]
    elif args.kind == "extension":
        jobs = [extension_job(args.label, args.runs, args.gpu_type, args.hours)]
    else:
        jobs = [base_eval_job(args.gpu_type, args.hours)]
    for job in jobs:
        print(write_job(job, args.out))


if __name__ == "__main__":
    main()
