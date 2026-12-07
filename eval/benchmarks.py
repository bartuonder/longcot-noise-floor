"""Pinned benchmark sources, normalized to (id, problem, answer)."""

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

from eval.verifier import last_boxed


@dataclass(frozen=True)
class Question:
    id: str
    problem: str
    answer: str


@dataclass(frozen=True)
class Benchmark:
    name: str
    repo: str
    revision: str
    filename: str
    size: int
    samples: int  # k in avg@k
    to_question: Callable[[dict[str, Any]], Question]


def _math500(row: dict[str, Any]) -> Question:
    return Question(row["unique_id"], row["problem"], row["answer"])


def _amc23(row: dict[str, Any]) -> Question:
    answer = float(row["answer"])
    text = str(int(answer)) if answer.is_integer() else str(answer)
    return Question(f"amc23-{row['id']}", row["question"], text)


def _aime24(row: dict[str, Any]) -> Question:
    boxed = last_boxed(row["solution"])
    if boxed is None:
        raise ValueError(f"no boxed answer for AIME item {row['id']}")
    return Question(f"aime24-{row['id']}", row["problem"], boxed)


BENCHMARKS = {
    b.name: b
    for b in (
        Benchmark(
            "math500",
            "HuggingFaceH4/MATH-500",
            "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be",
            "test.jsonl",
            500,
            4,
            _math500,
        ),
        Benchmark(
            "amc23",
            "math-ai/amc23",
            "80815d37005feb82cd7f8fbc6901d5d3eff43057",
            "test-00000-of-00001.parquet",
            40,
            8,
            _amc23,
        ),
        Benchmark(
            "aime24",
            "math-ai/aime24",
            "83a7f387baaa524a8bda0022eac0541582297103",
            "test-00000-of-00001.parquet",
            30,
            8,
            _aime24,
        ),
    )
}


def _read_rows(path: Path) -> list[dict[str, Any]]:
    if path.suffix == ".jsonl":
        with path.open(encoding="utf-8") as handle:
            return [json.loads(line) for line in handle if line.strip()]
    return pq.read_table(path).to_pylist()


def load_questions(name: str, path: Path | None = None) -> list[Question]:
    """Load a benchmark from `path`, or from the pinned Hub revision."""
    benchmark = BENCHMARKS[name]
    if path is None:
        path = hf_hub_download(
            benchmark.repo,
            benchmark.filename,
            revision=benchmark.revision,
            repo_type="dataset",
        )
    questions = [benchmark.to_question(row) for row in _read_rows(Path(path))]
    if len(questions) != benchmark.size or len({q.id for q in questions}) != benchmark.size:
        raise ValueError(f"{name}: expected {benchmark.size} unique questions")
    return questions
