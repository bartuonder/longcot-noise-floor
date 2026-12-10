"""Post-hoc analyses added after the preregistered ones (see "Post-hoc additions").

They are written by `scripts.report.analyze` with the other tables. To refresh only these
tables from existing run outputs:

    python -m scripts.report.extra [--runs results/runs] [--out results/analysis]
"""

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import chi2, f

from eval import decisions, finished, stats
from scripts.report import boxed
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


NOISE_MODELS = ("base-0.5b", "full-d1-t1")  # the models evaluated more than once


def pod_of(study: Study, model_id: str, seed: int) -> str:
    key = next(k for k in study.found if (k.model_id, k.eval_seed) == (model_id, seed))
    meta = json.loads((study.found[key].parent / "meta.json").read_text(encoding="utf-8"))
    return meta.get("hardware", {}).get("pod_id", "unknown")


def noise_model_rows(study: Study) -> list[dict[str, Any]]:
    """Where the measured evaluation noise comes from: models, evaluations, seeds, pods."""
    rows = []
    for model_id in NOISE_MODELS:
        seeds = sorted(
            k.eval_seed for k in study.found if k.model_id == model_id and k.benchmark == "math500"
        )
        values = np.array([study.get(model_id, seed=s).evaluation.accuracy.mean() for s in seeds])
        analytic = np.mean(
            [stats.sampling_variance(study.get(model_id, seed=s).evaluation) for s in seeds]
        )
        rows.append(
            {
                "model_id": model_id,
                "evaluations": len(seeds),
                "seeds": " ".join(map(str, seeds)),
                "pods": len({pod_of(study, model_id, s) for s in seeds}),
                "df": len(seeds) - 1,
                "mean_accuracy": values.mean(),
                "measured_sd": values.std(ddof=1),
                "analytic_sd": analytic**0.5,
            }
        )
    return rows


def noise_sensitivity_rows(study: Study) -> list[dict[str, Any]]:
    """The RQ2 decision rule with the noise taken from each model alone, or from none."""
    base = study.get("base-0.5b")
    full, lora = study.grid("full"), study.grid("lora")
    replicates = {model_id: study.replicates(model_id) for model_id in NOISE_MODELS}
    sources = {
        "pooled": [replicates[m] for m in NOISE_MODELS],
        "base": [replicates["base-0.5b"]],
        "trained": [replicates["full-d1-t1"]],
        "analytic": [],
    }
    rows = []
    for source, groups in sources.items():
        result = decisions.rq2(base.evaluation, full, lora, groups)
        for method in ("full", "lora"):
            noise, ratio = result["noise"][method], result["sigma_ratio"][method]
            runs = len(full)
            if noise.df is None:
                least = float(np.sqrt(chi2.ppf(0.975, runs - 1) / (runs - 1)))
            else:
                least = float(np.sqrt(f.ppf(0.975, runs - 1, noise.df)))
            rows.append(
                {
                    "source": source,
                    "method": method,
                    "noise_sd": noise.variance**0.5,
                    "noise_df": "" if noise.df is None else noise.df,
                    "ratio": ratio.mean,
                    "ratio_low": ratio.low,
                    "ratio_high": ratio.high,
                    "least_detectable_ratio": least,
                    "verdict": result["verdict"],
                }
            )
    return rows


def relative_loss(
    base: np.ndarray, runs: Sequence[np.ndarray], index: np.ndarray
) -> stats.Interval:
    """Accuracy of the mean of `runs` over that of `base`, minus one, resampling questions."""
    trained = np.mean(runs, axis=0)
    draws = trained[index].mean(axis=1) / base[index].mean(axis=1) - 1
    return stats.percentile_interval(float(trained.mean() / base.mean() - 1), draws)


def relative_rows(study: Study) -> list[dict[str, Any]]:
    """Relative loss of the LoRA runs of subset 1 / seed 1 against the base model of their size.

    The same resampled questions are used for all models, so the difference between the two
    relative losses has a paired interval as well.
    """
    small_base = study.get("base-0.5b").evaluation.accuracy
    large_base = study.get("base-1.5b").evaluation.accuracy
    small = study.get("lora-d1-t1").evaluation.accuracy
    large = study.get("lora-1.5b-d1-t1").evaluation.accuracy
    six = [study.get(f"lora-d{subset}-t{seed}").evaluation.accuracy for subset, seed in CELLS]
    index = stats.resample_indices(len(small_base))
    rows = []
    for label, base, runs in (
        ("0.5B LoRA subset 1 seed 1", small_base, [small]),
        ("0.5B LoRA six runs", small_base, six),
        ("1.5B LoRA subset 1 seed 1", large_base, [large]),
    ):
        interval = relative_loss(base, runs, index)
        rows.append(
            {
                "comparison": label,
                "base_accuracy": base.mean(),
                "accuracy": np.mean(runs, axis=0).mean(),
                "relative_change": interval.mean,
                "relative_low": interval.low,
                "relative_high": interval.high,
            }
        )
    gap = (
        relative_loss(large_base, [large], index).mean
        - relative_loss(small_base, [small], index).mean
    )
    draws = (large[index].mean(axis=1) / large_base[index].mean(axis=1)) - (
        small[index].mean(axis=1) / small_base[index].mean(axis=1)
    )
    interval = stats.percentile_interval(float(gap), draws)
    rows.append(
        {
            "comparison": "1.5B minus 0.5B, LoRA subset 1 seed 1",
            "relative_change": interval.mean,
            "relative_low": interval.low,
            "relative_high": interval.high,
        }
    )
    return rows


def write(study: Study, out: Path) -> None:
    out = Path(out)
    write_csv(out / "finished.csv", finished_rows(study))
    write_csv(out / "noise_models.csv", noise_model_rows(study))
    write_csv(out / "noise_sensitivity.csv", noise_sensitivity_rows(study))
    write_csv(out / "relative_loss.csv", relative_rows(study))
    boxed.write(study.root, out)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("results/runs"))
    parser.add_argument("--out", type=Path, default=Path("results/analysis"))
    args = parser.parse_args(argv)
    write(Study(args.runs), args.out)


if __name__ == "__main__":
    main()
