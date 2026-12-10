"""Accuracy at 16,384 and at 32,768 tokens from the continued responses (post-hoc, descriptive).

The raw MATH-500 responses of a run are joined with the continuations written by
`eval.extend`. A continued response gets its tokens and text extended, its finish reason
replaced by that of the continuation, and is graded again with the same extraction and
grader. All other responses are unchanged. Accuracy at the two lengths is compared per
question with the paired bootstrap of the main analysis.
"""

import argparse
import csv
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from eval import stats
from eval.benchmarks import load_questions
from eval.metrics import Row, has_loop, is_finished
from eval.runner import grade_rows, read_rows

BENCHMARK = "math500"
SAMPLES = 4

FIELDS = (
    "run_id",
    "samples",
    "continued",
    "accuracy_16k",
    "accuracy_32k",
    "difference",
    "low",
    "high",
    "finished_16k",
    "finished_32k",
    "continued_finished",
    "continued_looping",
    "continued_unfinished",
    "continued_correct",
    "continued_gained",
    "continued_lost",
    "mean_new_tokens",
)


def merge(rows: Sequence[Row], extension: Sequence[Row], tokenizer: Any) -> list[Row]:
    """The rows at the longer limit; `extended` marks the continued ones."""
    new = {(e["question_id"], e["sample_index"]): e for e in extension}
    merged = []
    for row in rows:
        found = new.get((row["question_id"], row["sample_index"]))
        if found is None:
            merged.append(row | {"extended": False})
            continue
        ids = [*row["token_ids"], *found["new_token_ids"]]
        merged.append(
            row
            | {
                "token_ids": ids,
                "num_tokens": len(ids),
                "text": tokenizer.decode(ids, skip_special_tokens=True),
                "finish_reason": found["finish_reason"],
                "extended": True,
            }
        )
    return merged


def per_question_accuracy(rows: Sequence[Row], questions: Sequence[str]) -> np.ndarray:
    scores = stats_by_question(rows)
    return np.array([np.mean(scores[q]) for q in questions])


def stats_by_question(rows: Sequence[Row]) -> dict[str, list[float]]:
    grouped: dict[str, list[float]] = {}
    for row in rows:
        grouped.setdefault(row["question_id"], []).append(float(row["grade"] == "correct"))
    return grouped


def key(row: Row) -> tuple[str, int]:
    return (row["question_id"], row["sample_index"])


def summarize(before: Sequence[Row], after: Sequence[Row], run_id: str) -> dict[str, Any]:
    questions = sorted({r["question_id"] for r in before})
    first = per_question_accuracy(before, questions)
    second = per_question_accuracy(after, questions)
    difference = stats.paired_difference(second, first)
    continued = [r for r in after if r["extended"]]
    looping = [r for r in continued if not is_finished(r) and has_loop(r["token_ids"])]
    unfinished = [r for r in continued if not is_finished(r)]
    original = {(r["question_id"], r["sample_index"]): r for r in before}
    new_tokens = [
        r["num_tokens"] - original[(r["question_id"], r["sample_index"])]["num_tokens"]
        for r in continued
    ]
    correct = [r for r in continued if is_finished(r) and r["grade"] == "correct"]
    was_correct = {k for k, r in original.items() if r["grade"] == "correct"}
    gained = [r for r in continued if r["grade"] == "correct" and key(r) not in was_correct]
    lost = [r for r in continued if r["grade"] != "correct" and key(r) in was_correct]
    return {
        "run_id": run_id,
        "samples": len(after),
        "continued": len(continued),
        "accuracy_16k": float(first.mean()),
        "accuracy_32k": float(second.mean()),
        "difference": difference.mean,
        "low": difference.low,
        "high": difference.high,
        "finished_16k": sum(is_finished(r) for r in before),
        "finished_32k": sum(is_finished(r) for r in after),
        "continued_finished": len(continued) - len(unfinished),
        "continued_looping": len(looping),
        "continued_unfinished": len(unfinished) - len(looping),
        "continued_correct": len(correct),
        "continued_gained": len(gained),
        "continued_lost": len(lost),
        "mean_new_tokens": float(np.mean(new_tokens)) if new_tokens else 0.0,
    }


def run_rows(run_dir: Path, run_id: str, extend_dir: Path, tokenizer: Any) -> tuple[list, list]:
    """Graded rows at 16k and at 32k for one run."""
    raw = read_rows(run_dir / "generations" / run_id / f"{BENCHMARK}.raw.jsonl")
    extension = read_rows(extend_dir / run_id / f"{BENCHMARK}.extend.jsonl")
    gold = {q.id: q.answer for q in load_questions(BENCHMARK)}
    before = grade_rows(raw, gold, workers=3)
    merged = merge(raw, extension, tokenizer)
    changed = [r for r in merged if r["extended"]]
    regraded = {
        (r["question_id"], r["sample_index"]): r for r in grade_rows(changed, gold, workers=3)
    }
    graded = {(r["question_id"], r["sample_index"]): r | {"extended": False} for r in before}
    after = [
        regraded.get(
            (r["question_id"], r["sample_index"]), graded[(r["question_id"], r["sample_index"])]
        )
        for r in merged
    ]
    return before, after


def unchanged_rows_keep_their_grade(before: Sequence[Row], after: Sequence[Row]) -> bool:
    kept = {(r["question_id"], r["sample_index"]): r["grade"] for r in before}
    return all(
        r["extended"] or kept[(r["question_id"], r["sample_index"])] == r["grade"] for r in after
    )


def run_directory(runs: Path, run_id: str) -> Path:
    return runs / ("base-eval" if run_id == "base-0.5b" else run_id)


def main(argv: Sequence[str] | None = None) -> None:
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--runs-dir", type=Path, default=Path("results/runs"))
    parser.add_argument("--extend-dir", type=Path, default=Path("results/extra/extend"))
    parser.add_argument("--out", type=Path, default=Path("results/extra/extend-summary.csv"))
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--revision", default="7ae557604adf67be50417f59c2c2f167def9a775")
    args = parser.parse_args(argv)
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    table = []
    for run_id in args.runs:
        before, after = run_rows(
            run_directory(args.runs_dir, run_id), run_id, args.extend_dir, tokenizer
        )
        if not unchanged_rows_keep_their_grade(before, after):
            raise SystemExit(f"{run_id}: a response that was not continued changed its grade")
        table.append(summarize(before, after, run_id))
        print(json.dumps(table[-1]))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)


if __name__ == "__main__":
    main()
