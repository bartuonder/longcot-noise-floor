"""Apply the preregistered analysis to run outputs and write tidy CSV files.

By default the whole preregistered run set must be present. `--partial` analyses
what is there and skips the rules that need missing runs.
"""

import argparse
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from eval import decisions, stats
from eval.metrics import BUDGETS, CATEGORIES, summarize
from scripts.make_jobs import Run, run_matrix
from scripts.report import runs as loading
from scripts.report.runs import Key, Loaded
from scripts.tables import read_csv, write_csv

PRIMARY = "math500"
CELLS = [(subset, seed) for subset in (1, 2, 3) for seed in (1, 2)]


def interval(name: str, value: stats.Interval) -> dict[str, float]:
    return {name: value.mean, f"{name}_low": value.low, f"{name}_high": value.high}


class Study:
    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.found = loading.find_evaluations(root)
        self._loaded: dict[Key, Loaded] = {}
        self.matrix = {run.run_id: run for run in run_matrix()}

    def get(self, model_id: str, benchmark: str = PRIMARY, seed: int = 0) -> Loaded | None:
        key = Key(model_id, seed, benchmark)
        if key not in self.found:
            return None
        if key not in self._loaded:
            self._loaded[key] = loading.load(self.found[key], benchmark)
        return self._loaded[key]

    def grid(self, method: str) -> dict[tuple[int, int], Any]:
        """The six crossed 0.5B runs of one method (the repeat is excluded)."""
        cells = {}
        for subset, seed in CELLS:
            loaded = self.get(f"{method}-d{subset}-t{seed}")
            if loaded:
                cells[(subset, seed)] = loaded.evaluation
        return cells

    def replicates(self, model_id: str) -> list[float]:
        seeds = sorted(
            k.eval_seed for k in self.found if k.model_id == model_id and k.benchmark == PRIMARY
        )
        return [float(self.get(model_id, seed=s).evaluation.accuracy.mean()) for s in seeds]


def base_of(run: Run | None, model_id: str) -> str:
    return run.base if run else model_id


def summary_rows(study: Study) -> list[dict[str, Any]]:
    rows = []
    for key in sorted(study.found):
        loaded = study.get(key.model_id, key.benchmark, key.eval_seed)
        run = study.matrix.get(key.model_id)
        row: dict[str, Any] = {
            "model_id": key.model_id,
            "method": run.method if run else "none",
            "subset": run.subset if run else "",
            "train_seed": run.seed if run else "",
            "base": base_of(run, key.model_id),
            "benchmark": key.benchmark,
            "eval_seed": key.eval_seed,
            **summarize(loaded.rows, loaded.evaluation.samples),
        }
        base = study.get(run.base, key.benchmark) if run else None
        if base and key.eval_seed == 0:
            stats.check_same_questions(base.evaluation, loaded.evaluation)
            delta = stats.paired_difference(loaded.evaluation.accuracy, base.evaluation.accuracy)
            row |= interval("delta", delta)
        rows.append(row)
    return rows


def validation_rows(root: Path, run_ids: Sequence[str]) -> list[dict[str, Any]]:
    """Validation loss of every training run at every evaluation step."""
    rows = []
    for run_id in run_ids:
        path = Path(root) / run_id / "train" / "validation.csv"
        if path.exists():
            rows += [{"run_id": run_id, **r} for r in read_csv(path)]
    return rows


def learning_rows(study: Study, training: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """How much each run learned, reported with RQ3: final losses and length shift.

    The length shift is the change in mean generated tokens on MATH-500 against
    the base model of the same size, paired over questions.
    """
    rows = []
    for log in training:
        run = study.matrix[log["run_id"]]
        trained, base = study.get(run.run_id), study.get(run.base)
        if not trained or not base:
            continue
        stats.check_same_questions(base.evaluation, trained.evaluation)
        rows.append(
            {
                "run_id": run.run_id,
                "method": run.method,
                "base": run.base,
                "final_train_loss": log["final_train_loss"],
                "final_validation_loss": log["final_validation_loss"],
                "base_mean_tokens": float(base.lengths.mean()),
                "mean_tokens": float(trained.lengths.mean()),
                **interval("length_shift", stats.paired_difference(trained.lengths, base.lengths)),
            }
        )
    return rows


def tercile_accuracy(reference: Loaded) -> dict[str, float]:
    """bf16 accuracy of the shortest and longest terciles: how much there is to lose."""
    order = np.argsort(reference.lengths, kind="stable")
    third = len(order) // 3
    accuracy = reference.evaluation.accuracy
    return {
        "bf16_short": float(accuracy[order[:third]].mean()),
        "bf16_long": float(accuracy[order[-third:]].mean()),
    }


def tercile_rows(
    model_id: str, scheme: str, reference: Loaded, quantized: Loaded
) -> list[dict[str, Any]]:
    """Accuracy of the three length terciles before and after quantization (post-hoc).

    Terciles are fixed by bf16 response length. The relative change is the change in
    accuracy divided by the bf16 accuracy of the tercile, with a paired bootstrap over its
    questions.
    """
    order = np.argsort(reference.lengths, kind="stable")
    third = len(order) // 3
    parts = {"short": order[:third], "middle": order[third:-third], "long": order[-third:]}
    rows = []
    for name, index in parts.items():
        before = reference.evaluation.accuracy[index]
        after = quantized.evaluation.accuracy[index]
        resampled = stats.resample_indices(len(index))
        with np.errstate(divide="ignore", invalid="ignore"):
            draws = after[resampled].mean(axis=1) / before[resampled].mean(axis=1) - 1
        draws = draws[np.isfinite(draws)]
        low, high = np.percentile(draws, [2.5, 97.5])
        rows.append(
            {
                "model_id": model_id,
                "scheme": scheme,
                "tercile": name,
                "questions": len(index),
                "bf16": float(before.mean()),
                "quantized": float(after.mean()),
                "relative_change": float(after.mean() / before.mean() - 1),
                "relative_low": float(low),
                "relative_high": float(high),
            }
        )
    return rows


def nll_rows(study: Study) -> list[dict[str, Any]]:
    """Teacher-forced NLL by response position of every serving variant."""
    rows = []
    for key in sorted(study.found):
        path = study.found[key].parent / "nll.csv"
        if loading.is_variant(key.model_id) and key.benchmark == PRIMARY and path.exists():
            rows += read_csv(path)
    return rows


def noise_rows(noises: Mapping[str, stats.Noise]) -> list[dict[str, Any]]:
    return [
        {
            "method": method,
            "analytic_sd": noise.analytic**0.5,
            "measured_sd": "" if noise.measured is None else noise.measured**0.5,
            "used_sd": noise.variance**0.5,
            "measured_df": "" if noise.df is None else noise.df,
        }
        for method, noise in noises.items()
    ]


def variance_rows(
    method: str, cells: Mapping, noise: float, repeat: float | None
) -> list[dict[str, Any]]:
    table = np.array([[cells[(s, t)].accuracy.mean() for t in (1, 2)] for s in (1, 2, 3)])
    rows = []
    for name, estimator in (("moments", stats.moment_components), ("reml", stats.reml_components)):
        resamples = 2000 if name == "moments" else 400
        for component, value in stats.bootstrap_components(
            table, noise, estimator, resamples=resamples
        ).items():
            rows.append(
                {"method": method, "estimator": name, "component": component}
                | interval("variance", value)
            )
    if repeat is not None:
        first = float(cells[(1, 1)].accuracy.mean())
        rows.append(
            {
                "method": method,
                "estimator": "repeat_pair",
                "component": "nondeterminism",
                "variance": stats.nondeterminism_variance(first, repeat, noise),
            }
        )
    return rows


def analyze(root: Path, out: Path, *, partial: bool = False) -> list[dict[str, Any]]:
    """Write every analysis table into `out`; return the verdicts."""
    study = Study(root)
    missing = [r for r in study.matrix if not study.get(r)]
    missing += [m for m in ("base-0.5b", "base-1.5b") if not study.get(m)]
    if missing and not partial:
        raise SystemExit(f"missing evaluations: {', '.join(sorted(missing))}")
    out = Path(out)
    write_csv(out / "summary.csv", summary_rows(study))
    training = [loading.training_summary(root / r) for r in study.matrix if (root / r).is_dir()]
    training = [t for t in training if t]
    write_csv(out / "training.csv", training)
    if validation := validation_rows(root, list(study.matrix)):
        write_csv(out / "validation.csv", validation)
    if learning := learning_rows(study, training):
        write_csv(out / "learning.csv", learning)

    verdicts: list[dict[str, Any]] = []
    values: dict[str, float] = {}

    def record(rq: str, result: Mapping[str, Any]) -> None:
        verdicts.append({"rq": rq, "verdict": result["verdict"]})

    base = study.get("base-0.5b")
    full, lora = study.grid("full"), study.grid("lora")
    replicates = [study.replicates("base-0.5b"), study.replicates("full-d1-t1")]

    for method, cells in (("full", full), ("lora", lora)):
        if base and len(cells) == len(CELLS):
            deltas = [c.accuracy.mean() - base.evaluation.accuracy.mean() for c in cells.values()]
            across = stats.t_interval(deltas)
            values |= interval(f"delta_{method}", across)

    if base and len(full) == len(CELLS):
        result = decisions.rq1(base.evaluation, full)
        record("rq1", result)
        values["rq1_runs_counted"] = result["runs_counted"]
        share = decisions.rq4(base.evaluation, full)
        record("rq4", share)
        values["rq4_runs_entering"] = len(share["per_run"])
        if share["share"]:
            values |= interval("truncation_share", share["share"])
    if base and len(lora) == len(CELLS):
        # Post-hoc: the preregistered rule names the full runs only.
        share = decisions.rq4(base.evaluation, lora)
        values["rq4_lora_runs_entering"] = len(share["per_run"])
        if share["share"]:
            values |= interval("truncation_share_lora", share["share"])

    if base and len(full) == len(lora) == len(CELLS):
        result = decisions.rq2(base.evaluation, full, lora, replicates)
        record("rq2", result)
        write_csv(out / "noise.csv", noise_rows(result["noise"]))
        write_csv(
            out / "sigma_ratio.csv",
            [{"method": m} | interval("ratio", r) for m, r in result["sigma_ratio"].items()],
        )
        write_csv(
            out / "reversal.csv",
            [{"comparison": c, "rate": r} for c, r in result["reversal_rates"].items()],
        )
        components = []
        for method, cells in (("full", full), ("lora", lora)):
            repeat = study.get(f"{method}-d1-t1-repeat")
            components += variance_rows(
                method,
                cells,
                result["noise"][method].variance,
                float(repeat.evaluation.accuracy.mean()) if repeat else None,
            )
        write_csv(out / "variance.csv", components)
        result = decisions.rq3(full, lora)
        record("rq3", result)
        values |= interval("lora_minus_full", result["difference"])

    trained = {r: study.get(r) for r in study.matrix if study.get(r)}
    if base and trained and study.get("base-1.5b"):
        costs = {}
        bases = {}
        for run_id, loaded in trained.items():
            reference = study.get(study.matrix[run_id].base)
            costs[run_id] = summarize(loaded.rows, loaded.evaluation.samples)["tokens_per_correct"]
            bases[run_id] = summarize(reference.rows, reference.evaluation.samples)[
                "tokens_per_correct"
            ]
        higher = [costs[r] > bases[r] for r in costs]
        # The preregistration states the direction only, so this is a count, not a verdict.
        record("rq5a", {"verdict": f"{sum(higher)} of {len(higher)} runs costlier than base"})
        values["rq5a_runs_costlier"] = sum(higher)
        values["rq5a_runs"] = len(higher)

    large, large_base = study.get("lora-1.5b-d1-t1"), study.get("base-1.5b")
    if base and large and large_base and len(lora) == len(CELLS):
        result = decisions.rq6(
            large_base.evaluation, large.evaluation, base.evaluation, lora[(1, 1)], lora
        )
        verdict = "appears" if result["appears"] else "does not appear"
        verdict += ", smaller" if result["smaller"] else ", not smaller"
        record("rq6", {"verdict": verdict})
        values |= interval("delta_large", result["delta_large"])

    quantization = []
    terciles = []
    for model_id in ("base-0.5b", "lora-d1-t1", "full-d1-t1"):
        reference = study.get(f"{model_id}.bf16")
        for key in sorted(study.found):
            name, _, scheme = key.model_id.rpartition(".")
            if name != model_id or scheme == "bf16" or key.benchmark != PRIMARY or not reference:
                continue
            quantized = study.get(key.model_id)
            result = decisions.rq5_terciles(
                reference.evaluation, quantized.evaluation, reference.lengths
            )
            quantization.append(
                {"model_id": model_id, "scheme": scheme, "verdict": result["verdict"]}
                | interval("delta", result["delta"])
                | interval("long_minus_short", result["long_minus_short"])
                | tercile_accuracy(reference)
            )
            terciles += tercile_rows(model_id, scheme, reference, quantized)
    if quantization:
        write_csv(out / "quantization_accuracy.csv", quantization)
        write_csv(out / "quantization_terciles.csv", terciles)
    if nll := nll_rows(study):
        write_csv(out / "quantization_nll.csv", nll)

    if base:
        values["base_accuracy"] = float(base.evaluation.accuracy.mean())
        values["base_replicate_count"] = len(replicates[0])
    if base and len(full) == len(lora) == len(CELLS):
        from scripts.report import extra  # after this module is loaded: extra imports it

        extra.write(study, out)
    write_csv(out / "budget.csv", budget_rows(study, trained))
    write_csv(out / "outcomes.csv", outcome_rows(study, trained))
    write_csv(out / "values.csv", [{"name": n, "value": v} for n, v in values.items()])
    write_csv(out / "verdicts.csv", verdicts or [{"rq": "", "verdict": ""}])
    return verdicts


def groups(study: Study, trained: Mapping[str, Loaded]) -> dict[str, list[Loaded]]:
    """Base, the six Full runs and the six LoRA runs of the 0.5B model."""
    result = {"base": [study.get("base-0.5b")] if study.get("base-0.5b") else []}
    for method in ("full", "lora"):
        result[method] = [
            trained[f"{method}-d{s}-t{t}"] for s, t in CELLS if f"{method}-d{s}-t{t}" in trained
        ]
    return {name: members for name, members in result.items() if members}


def budget_rows(study: Study, trained: Mapping[str, Loaded]) -> list[dict[str, Any]]:
    rows = []
    for group, members in groups(study, trained).items():
        summaries = [summarize(m.rows, m.evaluation.samples) for m in members]
        for budget in BUDGETS:
            accuracy = float(np.mean([s[f"accuracy_at_{budget}"] for s in summaries]))
            rows.append({"group": group, "budget": budget, "accuracy": accuracy})
    return rows or [{"group": "", "budget": "", "accuracy": ""}]


def outcome_rows(study: Study, trained: Mapping[str, Loaded]) -> list[dict[str, Any]]:
    rows = []
    for group, members in groups(study, trained).items():
        summaries = [summarize(m.rows, m.evaluation.samples) for m in members]
        for category in CATEGORIES:
            share = float(np.mean([s[category] for s in summaries]))
            rows.append({"group": group, "category": category, "share": share})
    return rows or [{"group": "", "category": "", "share": ""}]


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("results/runs"))
    parser.add_argument("--out", type=Path, default=Path("results/analysis"))
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args(argv)
    for row in analyze(args.runs, args.out, partial=args.partial):
        print(f"{row['rq']}: {row['verdict']}")


if __name__ == "__main__":
    main()
