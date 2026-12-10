"""Short-solution control against matched long traces and the base model (post-hoc).

The comparisons and the decision rule are the ones written in the deviations (rewritten on
2026-12-10 before any result of the short runs was seen). MATH-500, average of 4 samples,
16,384 tokens, question-level paired bootstrap; the interval adds the run-to-run variance
of the trained arms (fixed beforehand at 0.8 points) and, where the base model is the
reference with its four evaluations, the standard error of their mean.
"""

import argparse
import csv
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from eval import stats
from eval.benchmarks import BENCHMARKS
from eval.metrics import Row, is_finished
from eval.runner import read_rows
from eval.stats import Evaluation

BENCHMARK = "math500"
RUN_SD = 0.008  # standard deviation of the six main Full runs, in accuracy (0.8 points)
THRESHOLD = 0.02  # smallest effect of interest, in accuracy (2 points)
Z = 1.96

BASE_FILES = (
    "base-eval/generations/base-0.5b",
    "base-eval/replicate-1/base-0.5b",
    "lr-pilot/replicate-2/base-0.5b",
    "lr-pilot/replicate-3/base-0.5b",
)


def load(path: Path) -> tuple[Evaluation, list[Row]]:
    rows = read_rows(path)
    size = BENCHMARKS[BENCHMARK].size
    if len({r["question_id"] for r in rows}) != size:
        raise ValueError(f"{path}: not every question of {BENCHMARK}")
    return Evaluation.from_rows(rows, len(rows) // size), rows


def arm_summary(rows_by_run: Sequence[list[Row]]) -> dict[str, float]:
    """Accuracy over all responses, accuracy among finished ones and the share cut off."""
    rows = [r for run in rows_by_run for r in run]
    finished = [r for r in rows if is_finished(r)]
    return {
        "accuracy": float(np.mean([r["grade"] == "correct" for r in rows])),
        "finished_accuracy": float(np.mean([r["grade"] == "correct" for r in finished])),
        # From the counts: 1 - finished / all falls just below an exact half (95 of 2,000 would
        # print as 4.7 here and as 4.8 in the table of runs).
        "cut_off_share": (len(rows) - len(finished)) / len(rows),
        "mean_tokens": float(np.mean([r["num_tokens"] for r in rows])),
    }


def difference(
    first: np.ndarray, second: np.ndarray, runs: Sequence[int], base_se: float = 0.0
) -> dict[str, float]:
    """Mean difference with the interval of the preregistered-style variance sum."""
    diff = first - second
    draws = diff[stats.resample_indices(len(diff))].mean(axis=1)
    se = float(np.sqrt(draws.std(ddof=1) ** 2 + RUN_SD**2 * sum(1 / n for n in runs) + base_se**2))
    mean = float(diff.mean())
    return {"mean": mean, "se": se, "low": mean - Z * se, "high": mean + Z * se}


def decide(i: dict[str, float], ii: dict[str, float]) -> str:
    """The rule of the deviations; every other outcome is undecided."""
    if i["high"] < -THRESHOLD and ii["low"] > THRESHOLD:
        return "mixed"
    if ii["low"] > THRESHOLD and i["low"] > -THRESHOLD:
        return "traces_and_style"
    if i["high"] < -THRESHOLD and ii["high"] < THRESHOLD:
        return "general_sft"
    return "undecided"


def descriptive(
    runs_dir: Path, short_dir: Path, base: Sequence[tuple[Evaluation, list[Row]]]
) -> dict:
    """The LoRA short arm and the two long LoRA runs of subset 1, outside the decision rule."""
    job = short_dir / "short-lora-d1"
    short_paths = [
        job / "generations" / f"lora-short-d1-t{s}" / f"{BENCHMARK}.jsonl" for s in (1, 2)
    ]
    long_paths = [
        runs_dir / f"lora-d1-t{s}/generations/lora-d1-t{s}" / f"{BENCHMARK}.jsonl" for s in (1, 2)
    ]
    if not all(path.exists() for path in [*short_paths, *long_paths]):
        return {}
    short = [load(path) for path in short_paths]
    long = [load(path) for path in long_paths]
    short_mean = np.mean([e.accuracy for e, _ in short], axis=0)
    long_mean = np.mean([e.accuracy for e, _ in long], axis=0)
    base_means = [float(e.accuracy.mean()) for e, _ in base]
    base_se = float(np.std(base_means, ddof=1) / np.sqrt(len(base_means)))
    base_mean = np.mean([e.accuracy for e, _ in base], axis=0)
    return {
        "comparisons": {
            "lora_short_minus_lora_long": difference(short_mean, long_mean, [2, 2]),
            "lora_short_minus_base_four": difference(short_mean, base_mean, [2], base_se),
        },
        "arms": {
            "lora_short_both": arm_summary([r for _, r in short]),
            "lora_long_both": arm_summary([r for _, r in long]),
        },
    }


def analyse(runs_dir: Path, short_dir: Path, longmatch_dir: Path) -> dict:
    job = short_dir / "short-full-d1"
    short = [
        load(job / "generations" / f"full-short-d1-t{s}" / f"{BENCHMARK}.jsonl") for s in (1, 2)
    ]
    long = load(longmatch_dir / "generations" / "full-longmatch-d1-t1" / f"{BENCHMARK}.jsonl")
    original = load(runs_dir / "full-d1-t1/generations/full-d1-t1" / f"{BENCHMARK}.jsonl")
    base = [load(runs_dir / folder / f"{BENCHMARK}.jsonl") for folder in BASE_FILES]
    stats.check_same_questions(*(e for e, _ in [*short, long, original, *base]))
    short_mean = np.mean([e.accuracy for e, _ in short], axis=0)
    base_mean = np.mean([e.accuracy for e, _ in base], axis=0)
    base_means = [float(e.accuracy.mean()) for e, _ in base]
    base_se = float(np.std(base_means, ddof=1) / np.sqrt(len(base_means)))
    comparisons = {
        "i_short_minus_base_seed0": difference(short_mean, base[0][0].accuracy, [2]),
        "i_short_minus_base_four": difference(short_mean, base_mean, [2], base_se),
        "ii_short_minus_longmatch": difference(short_mean, long[0].accuracy, [2, 1]),
        "iii_longmatch_minus_full_d1_t1": difference(
            long[0].accuracy, original[0].accuracy, [1, 1]
        ),
    }
    arms = {
        "base_seed0": arm_summary([base[0][1]]),
        "base_four": arm_summary([r for _, r in base]),
        "short_t1": arm_summary([short[0][1]]),
        "short_t2": arm_summary([short[1][1]]),
        "short_both": arm_summary([r for _, r in short]),
        "longmatch": arm_summary([long[1]]),
        "full_d1_t1": arm_summary([original[1]]),
    }
    decision = decide(
        comparisons["i_short_minus_base_four"], comparisons["ii_short_minus_longmatch"]
    )
    mix = comparisons["iii_longmatch_minus_full_d1_t1"]
    return {
        "decision": decision,
        "problem_mix_influential": bool(mix["low"] < -THRESHOLD or mix["high"] > THRESHOLD),
        "base_se_of_four": base_se,
        "base_four_accuracies": base_means,
        "comparisons": comparisons,
        "arms": arms,
        "descriptive": descriptive(runs_dir, short_dir, base),
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path, default=Path("results/runs"))
    parser.add_argument("--short-dir", type=Path, default=Path("results/extra/short"))
    parser.add_argument("--longmatch-dir", type=Path, default=Path("results/extra/longmatch"))
    parser.add_argument("--out", type=Path, default=Path("results/extra/short-control.json"))
    args = parser.parse_args(argv)
    result = analyse(args.runs_dir, args.short_dir, args.longmatch_dir)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    csv_path = args.out.with_suffix(".csv")
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["comparison", "mean", "se", "low", "high"])
        for name, row in result["comparisons"].items():
            writer.writerow([name, *(row[k] for k in ("mean", "se", "low", "high"))])
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
