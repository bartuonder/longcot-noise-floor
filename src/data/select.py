"""Eligible traces, problem identity and the one-trace-per-problem draw."""

import hashlib
import re
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

THINK_CLOSE = "</think>"
_LATEX_NOISE = re.compile(r"\\left|\\right|\\[,;:!]|\$|~")


@dataclass(frozen=True)
class Problem:
    key: str  # digest of the normalized problem text
    uuid: str
    source: str
    problem: str
    traces: tuple[str, ...]  # eligible traces, sorted


def normalize(text: str) -> str:
    """Case, spacing and LaTeX layout differences do not make a new problem."""
    text = unicodedata.normalize("NFKC", text).casefold()
    text = _LATEX_NOISE.sub(" ", text).replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    return " ".join(text.split())


def eligible_traces(row: dict[str, Any]) -> list[str]:
    """Preregistered rule (v1.1): verified, complete, closed once, not cut off."""
    generations = row["generations"] or []
    correct = row["correctness_math_verify"] or []
    complete = row["is_reasoning_complete"] or []
    finish = row["finish_reasons"]
    traces = []
    for index, trace in enumerate(generations):
        if index >= len(correct) or index >= len(complete):
            break
        reason = None if finish is None or index >= len(finish) else finish[index]
        if (
            correct[index]
            and complete[index]
            and reason in (None, "stop")
            and trace.count(THINK_CLOSE) == 1
        ):
            traces.append(trace)
    return traces


def group_problems(rows: Iterable[dict[str, Any]]) -> list[Problem]:
    """Merge rows that share a problem; keep only problems with an eligible trace."""
    first: dict[str, dict[str, Any]] = {}
    traces: dict[str, set[str]] = {}
    for row in rows:
        key = hashlib.sha256(normalize(row["problem"]).encode()).hexdigest()
        found = eligible_traces(row)
        if not found:
            continue
        kept = first.get(key)
        # Independent of shard order: the smallest uuid represents the problem.
        if kept is None or row["uuid"] < kept["uuid"]:
            first[key] = {name: row[name] for name in ("uuid", "source", "problem")}
        traces.setdefault(key, set()).update(found)
    return [Problem(key, traces=tuple(sorted(traces[key])), **first[key]) for key in sorted(first)]


def draw(key: str, seed: int, count: int) -> int:
    """Deterministic pseudo-random index in [0, count) for a problem."""
    digest = hashlib.sha256(f"{seed}:{key}".encode()).digest()
    return int.from_bytes(digest[:8], "big") % count
