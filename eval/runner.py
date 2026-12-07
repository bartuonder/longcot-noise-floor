"""Resumable generation into JSONL, followed by grading."""

import hashlib
import json
import os
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from eval.benchmarks import Question
from eval.generate import Generator, Request
from eval.pool import map_with_timeout
from eval.verifier import extract_answer, grade
from src.common.files import atomic_write_text

Row = dict[str, Any]


def derive_seed(
    model_id: str, benchmark: str, question_id: str, sample_index: int, base_seed: int
) -> int:
    key = json.dumps([model_id, benchmark, question_id, sample_index, base_seed])
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:4], "big") >> 1


def read_rows(path: Path) -> list[Row]:
    """Read complete lines; a line torn by a crash is ignored."""
    if not Path(path).exists():
        return []
    lines = Path(path).read_bytes().split(b"\n")[:-1]
    return [json.loads(line) for line in lines]


def _drop_torn_line(path: Path) -> None:
    if path.exists():
        data = path.read_bytes()
        complete = data.rfind(b"\n") + 1
        if complete != len(data):
            with path.open("r+b") as handle:
                handle.truncate(complete)


def build_requests(
    questions: Sequence[Question],
    encode: Callable[[str], list[int]],
    *,
    model_id: str,
    benchmark: str,
    samples: int,
    base_seed: int,
) -> list[Request]:
    requests = []
    for question in questions:
        prompt_ids = encode(question.problem)
        for index in range(samples):
            seed = derive_seed(model_id, benchmark, question.id, index, base_seed)
            requests.append(Request(question.id, index, seed, prompt_ids))
    return requests


def generate_to_jsonl(generator: Generator, requests: Sequence[Request], path: Path) -> int:
    """Append one line per finished sample, skipping samples already on disk."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    _drop_torn_line(path)
    done = {(row["question_id"], row["sample_index"]) for row in read_rows(path)}
    todo = [r for r in requests if (r.question_id, r.sample_index) not in done]
    if not todo:
        return 0
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        for request, completion in generator.generate(todo):
            row = {
                "question_id": request.question_id,
                "sample_index": request.sample_index,
                "seed": request.seed,
                "finish_reason": completion.finish_reason,
                "num_tokens": len(completion.token_ids),
                "token_ids": completion.token_ids,
                "text": completion.text,
            }
            handle.write(json.dumps(row) + "\n")
            handle.flush()
    return len(todo)


def grade_rows(
    rows: Sequence[Row],
    gold: dict[str, str],
    *,
    workers: int | None = None,
    timeout: float = 20.0,
) -> list[Row]:
    """Add the strict and lenient answers and their grades to each row."""
    answers = [
        (extract_answer(row["text"]), extract_answer(row["text"], lenient=True)) for row in rows
    ]
    pairs = sorted(
        {
            (gold[row["question_id"]], answer)
            for row, both in zip(rows, answers, strict=True)
            for answer in both
            if answer is not None
        }
    )
    outcomes = map_with_timeout(
        grade, pairs, workers=workers or min(16, os.cpu_count()), timeout=timeout
    )
    verdicts = {
        pair: outcome.value if outcome.status == "ok" else outcome.status
        for pair, outcome in zip(pairs, outcomes, strict=True)
    }
    graded = []
    for row, (strict, lenient) in zip(rows, answers, strict=True):
        reference = gold[row["question_id"]]
        graded.append(
            row
            | {
                "answer": strict,
                "grade": verdicts.get((reference, strict), "no_answer"),
                "lenient_answer": lenient,
                "lenient_grade": verdicts.get((reference, lenient), "no_answer"),
            }
        )
    return graded


def write_graded(raw_path: Path, out_path: Path, questions: Sequence[Question]) -> list[Row]:
    rows = sorted(read_rows(raw_path), key=lambda r: (r["question_id"], r["sample_index"]))
    graded = grade_rows(rows, {q.id: q.answer for q in questions})
    atomic_write_text(out_path, "".join(json.dumps(row) + "\n" for row in graded))
    return graded
