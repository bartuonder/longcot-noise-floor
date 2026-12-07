"""Locate evaluations and training logs under a directory of run outputs.

Layout: `<root>/<run>/<folder>/<model_id>/{meta.json,<benchmark>.jsonl}` for
evaluations and `<root>/<run>/train/` for training logs.
"""

import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from eval.benchmarks import BENCHMARKS
from eval.metrics import Row
from eval.runner import read_rows
from eval.stats import Evaluation

# Suffixes of the model ids written by the quantization measurements.
SCHEMES = ("bf16", "fp8", "fp8kv", "awq")


def is_variant(model_id: str) -> bool:
    """True for a serving variant such as `full-d1-t1.fp8`."""
    return model_id.rpartition(".")[2] in SCHEMES


@dataclass(frozen=True, order=True)
class Key:
    model_id: str
    eval_seed: int
    benchmark: str


def find_evaluations(root: Path) -> dict[Key, Path]:
    found: dict[Key, Path] = {}
    for meta in sorted(Path(root).glob("*/*/*/meta.json")):
        seed = json.loads(meta.read_text(encoding="utf-8"))["seeds"]["eval_base"]
        for name in BENCHMARKS:
            path = meta.parent / f"{name}.jsonl"
            if not path.exists():
                continue
            key = Key(meta.parent.name, seed, name)
            if key in found:
                raise ValueError(f"two evaluations for {key}: {found[key]} and {path}")
            found[key] = path
    return found


@dataclass(frozen=True)
class Loaded:
    rows: list[Row]
    evaluation: Evaluation
    # Mean generated tokens per question, in the order of `evaluation.questions`.
    lengths: np.ndarray


def load(path: Path, benchmark: str) -> Loaded:
    rows = read_rows(path)
    questions = {row["question_id"] for row in rows}
    if len(questions) != BENCHMARKS[benchmark].size:
        raise ValueError(f"{path}: {len(questions)} of {BENCHMARKS[benchmark].size} questions")
    evaluation = Evaluation.from_rows(rows, len(rows) // len(questions))
    totals = dict.fromkeys(evaluation.questions, 0)
    for row in rows:
        totals[row["question_id"]] += row["num_tokens"]
    lengths = np.array([totals[q] / evaluation.samples for q in evaluation.questions])
    return Loaded(rows, evaluation, lengths)


def read_csv(path: Path) -> list[dict[str, str]]:
    with Path(path).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def training_summary(run_dir: Path) -> dict[str, object] | None:
    """Final losses, speed and provenance of one training run, if it has logs."""
    train = Path(run_dir) / "train"
    if not (train / "metrics.csv").exists():
        return None
    steps = read_csv(train / "metrics.csv")
    validation = read_csv(train / "validation.csv")
    meta = json.loads((train / "meta.json").read_text(encoding="utf-8"))
    hardware = meta.get("hardware", {})
    seconds = sum(float(s["seconds"]) for s in steps)
    return {
        "run_id": Path(run_dir).name,
        "steps": len(steps),
        "final_train_loss": float(np.mean([float(s["loss"]) for s in steps[-100:]])),
        "final_validation_loss": float(validation[-1]["loss"]),
        "step_hours": seconds / 3600,
        "tokens_per_second": sum(int(s["tokens"]) for s in steps) / seconds,
        "peak_memory_gib": max(float(s["peak_memory_gib"]) for s in steps),
        "gpu": ";".join(hardware.get("gpus", [])),
        "pod_id": hardware.get("pod_id", ""),
        "commit": meta.get("git", {}).get("commit", ""),
    }
