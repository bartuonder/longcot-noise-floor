"""Preregistered response metrics computed from graded rows."""

from collections import Counter
from collections.abc import Sequence
from typing import Any

import numpy as np

BUDGETS = (1024, 2048, 4096, 8192, 16384)
CATEGORIES = ("finished_correct", "finished_wrong", "unfinished_looping", "unfinished_not_looping")

Row = dict[str, Any]


def has_loop(
    token_ids: Sequence[int],
    *,
    window: int = 1024,
    min_block: int = 8,
    max_block: int = 200,
    repeats: int = 4,
) -> bool:
    """True if some block occurs `repeats` times in a row within the final window."""
    tail = np.asarray(token_ids[-window:])
    for block in range(min_block, min(max_block, len(tail) // repeats) + 1):
        same = tail[block:] == tail[:-block]
        # `repeats` copies means (repeats - 1) * block consecutive shifted matches.
        needed = (repeats - 1) * block
        mismatches = np.flatnonzero(~same)
        edges = np.concatenate(([-1], mismatches, [len(same)]))
        if np.diff(edges).max() - 1 >= needed:
            return True
    return False


def is_finished(row: Row) -> bool:
    return row["finish_reason"] == "stop"


def category(row: Row) -> str:
    if is_finished(row):
        return "finished_correct" if row["grade"] == "correct" else "finished_wrong"
    return "unfinished_looping" if has_loop(row["token_ids"]) else "unfinished_not_looping"


def per_question(rows: Sequence[Row], samples: int, value) -> dict[str, float]:
    """Mean of `value(row)` per question; every question needs exactly `samples` rows."""
    grouped: dict[str, list[float]] = {}
    seen = set()
    for row in rows:
        key = (row["question_id"], row["sample_index"])
        if key in seen:
            raise ValueError(f"duplicate sample {key}")
        seen.add(key)
        grouped.setdefault(row["question_id"], []).append(float(value(row)))
    incomplete = sorted(q for q, values in grouped.items() if len(values) != samples)
    if incomplete:
        raise ValueError(f"questions without {samples} samples: {incomplete[:5]}")
    return {question: float(np.mean(values)) for question, values in grouped.items()}


def summarize(rows: Sequence[Row], samples: int) -> dict[str, float]:
    def mean(value) -> float:
        return float(np.mean(list(per_question(rows, samples, value).values())))

    correct = sum(row["grade"] == "correct" for row in rows)
    tokens = sum(row["num_tokens"] for row in rows)
    categories = Counter(category(row) for row in rows)
    summary = {
        "questions": len(rows) // samples,
        "samples": samples,
        "accuracy": mean(lambda r: r["grade"] == "correct"),
        "accuracy_lenient": mean(lambda r: r["lenient_grade"] == "correct"),
        "mean_tokens": tokens / len(rows),
        "unfinished_rate": mean(lambda r: not is_finished(r)),
        "unfinished_wrong_rate": mean(lambda r: not is_finished(r) and r["grade"] != "correct"),
        "loop_rate": mean(lambda r: has_loop(r["token_ids"])),
        "tokens_per_correct": tokens / correct if correct else float("inf"),
    }
    for budget in BUDGETS:
        summary[f"accuracy_at_{budget}"] = mean(
            lambda r, b=budget: is_finished(r) and r["num_tokens"] <= b and r["grade"] == "correct"
        )
    for name in CATEGORIES:
        summary[name] = categories[name] / len(rows)
    for failure in ("no_answer", "timeout", "error", "unparsable_gold"):
        summary[f"grade_{failure}"] = sum(row["grade"] == failure for row in rows)
    return summary
