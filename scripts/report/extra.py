"""Post-hoc analyses added after the preregistered ones (see "Post-hoc additions").

They are written by `scripts.report.analyze` with the other tables. To refresh only these
tables from existing run outputs:

    python -m scripts.report.extra [--runs results/runs] [--out results/analysis]
"""

import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from eval import finished
from scripts.report.analyze import CELLS, Study
from scripts.tables import write_csv


def finished_rows(study: Study) -> list[dict[str, Any]]:
    """Accuracy among finished responses, per model, and the paired difference to base."""
    base = study.get("base-0.5b")
    base_counts = finished.counts(base.rows, base.evaluation.questions)
    samples = base.evaluation.samples
    rows: list[dict[str, Any]] = [
        {
            "group": "base",
            "run_id": "base-0.5b",
            "finished_share": finished.finished_share(base_counts, samples),
            "finished_accuracy": finished.pooled_accuracy(base_counts),
        }
    ]
    for method in ("full", "lora"):
        runs = {}
        for subset, seed in CELLS:
            loaded = study.get(f"{method}-d{subset}-t{seed}")
            runs[f"{method}-d{subset}-t{seed}"] = finished.counts(
                loaded.rows, loaded.evaluation.questions
            )
        for run_id, model in runs.items():
            interval, questions = finished.paired_difference(base_counts, [model])
            rows.append(
                {
                    "group": method,
                    "run_id": run_id,
                    "finished_share": finished.finished_share(model, samples),
                    "finished_accuracy": finished.pooled_accuracy(model),
                    "questions_paired": questions,
                    "difference": interval.mean,
                    "difference_low": interval.low,
                    "difference_high": interval.high,
                }
            )
        interval, questions = finished.paired_difference(base_counts, list(runs.values()))
        models = list(runs.values())
        rows.append(
            {
                "group": method,
                "run_id": "mean",
                "finished_share": sum(finished.finished_share(m, samples) for m in models)
                / len(models),
                "finished_accuracy": sum(finished.pooled_accuracy(m) for m in models) / len(models),
                "questions_paired": questions,
                "difference": interval.mean,
                "difference_low": interval.low,
                "difference_high": interval.high,
            }
        )
    return rows


def write(study: Study, out: Path) -> None:
    out = Path(out)
    write_csv(out / "finished.csv", finished_rows(study))


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("results/runs"))
    parser.add_argument("--out", type=Path, default=Path("results/analysis"))
    args = parser.parse_args(argv)
    write(Study(args.runs), args.out)


if __name__ == "__main__":
    main()
