"""Short chain-of-thought control against the long-trace runs and the base model (post-hoc).

Per method and benchmark: the mean over the two seeds of the per-question accuracy of the
short-solution runs, the long-trace runs of the same subset and seeds, and the base model,
and their paired differences with the question-level bootstrap of the main analysis. The
decision rule is the one written in the deviations before the runs.
"""

import argparse
import csv
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from eval import stats
from eval.benchmarks import BENCHMARKS
from eval.metrics import Row
from eval.runner import read_rows
from eval.stats import Evaluation

SEEDS = (1, 2)
FIELDS = (
    "method",
    "benchmark",
    "comparison",
    "mean",
    "low",
    "high",
    "short",
    "other",
    "short_unfinished",
    "other_unfinished",
    "short_tokens",
    "other_tokens",
)


def evaluation(path: Path, benchmark: str) -> tuple[Evaluation, list[Row]]:
    rows = read_rows(path)
    size = BENCHMARKS[benchmark].size
    if len({r["question_id"] for r in rows}) != size:
        raise ValueError(f"{path}: not every question of {benchmark}")
    return Evaluation.from_rows(rows, len(rows) // size), rows


def seed_mean(items: Sequence[Evaluation], value) -> np.ndarray:
    return np.mean([value(e) for e in items], axis=0)


def verdict(short_long: stats.Interval, short_base: stats.Interval) -> str:
    """The rule fixed in the deviations before the runs."""
    if short_long.low > 0:
        return "follows_long_traces" if short_base.high >= 0 else "partly"
    return "not_attributable_to_trace_length"


def compare(runs_dir: Path, short_dir: Path, method: str, benchmark: str) -> list[dict]:
    def path(folder: Path, run_id: str) -> Path:
        return folder / "generations" / run_id / f"{benchmark}.jsonl"

    job = short_dir / f"short-{method}-d1"
    short = [evaluation(path(job, f"{method}-short-d1-t{s}"), benchmark)[0] for s in SEEDS]
    long = [
        evaluation(path(runs_dir / f"{method}-d1-t{s}", f"{method}-d1-t{s}"), benchmark)[0]
        for s in SEEDS
    ]
    base = evaluation(path_base(runs_dir, benchmark), benchmark)[0]
    stats.check_same_questions(*short, *long, base)
    first, second = seed_mean(short, lambda e: e.accuracy), seed_mean(long, lambda e: e.accuracy)
    pairs = {
        "short_minus_long": stats.paired_difference(first, second),
        "short_minus_base": stats.paired_difference(first, base.accuracy),
        "long_minus_base": stats.paired_difference(second, base.accuracy),
    }
    rows = []
    for name, interval in pairs.items():
        left, right = name.split("_minus_")
        group = {"short": short, "long": long, "base": [base]}
        rows.append(
            {
                "method": method,
                "benchmark": benchmark,
                "comparison": name,
                "mean": interval.mean,
                "low": interval.low,
                "high": interval.high,
                "short": float(seed_mean(group[left], lambda e: e.accuracy).mean()),
                "other": float(seed_mean(group[right], lambda e: e.accuracy).mean()),
                "short_unfinished": float(seed_mean(group[left], lambda e: e.unfinished).mean()),
                "other_unfinished": float(seed_mean(group[right], lambda e: e.unfinished).mean()),
                "short_tokens": float(np.mean([e.mean_tokens for e in group[left]])),
                "other_tokens": float(np.mean([e.mean_tokens for e in group[right]])),
            }
        )
    return rows


def path_base(runs_dir: Path, benchmark: str) -> Path:
    return runs_dir / "base-eval" / "generations" / "base-0.5b" / f"{benchmark}.jsonl"


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--methods", nargs="+", default=["full"])
    parser.add_argument("--runs-dir", type=Path, default=Path("results/runs"))
    parser.add_argument("--short-dir", type=Path, default=Path("results/extra/short"))
    parser.add_argument("--out", type=Path, default=Path("results/extra/short-control.csv"))
    args = parser.parse_args(argv)
    table = [
        row
        for method in args.methods
        for benchmark in ("math500", "amc23", "aime24")
        for row in compare(args.runs_dir, args.short_dir, method, benchmark)
    ]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)
    for row in table:
        if row["benchmark"] == "math500":
            print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()})


if __name__ == "__main__":
    main()
