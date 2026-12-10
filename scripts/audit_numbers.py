"""Independent check of the numbers in the paper.

Every number the paper quotes is recomputed here from the raw files of `results/runs`
(generations, training logs) and from `results/system`, with code that shares nothing with
`eval/` or `scripts/report/`: only json, csv, numpy and scipy. The values are then compared
with `paper/generated` (the macros and the tables). Bootstrap intervals use another seed and
more resamples, so they agree within resampling noise, not exactly.

    python -m scripts.audit_numbers [--runs results/runs] [--paper paper/generated]

Not recomputed: grading itself (the stored `grade` of each response is used), the REML
variance components, and teacher-forced NLL (copied from the GPU measurement).

The post-hoc controls read `results/extra` (raw outputs that are not released): the
short-solution control is recomputed from the generations, training logs and data files, and
the counts of the 32k continuation from the continuation files; both are skipped, with a
note, when that folder is missing. The accuracy of the 32k continuation needs grading and is
not recomputed.
"""

import argparse
import csv
import json
import re
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import stats as sps

SEED, RESAMPLES = 20261209, 20_000
ABSTRACT_WORDS = 200
BENCHMARKS = ("math500", "amc23", "aime24")
# Layers, key-value heads and head size of the two models, from their published configs.
KV_BYTES = {"0.5B": 2 * 24 * 2 * 64 * 2, "1.5B": 2 * 28 * 2 * 128 * 2}


@dataclass
class Result:
    name: str
    paper: float
    mine: float
    tolerance: float

    @property
    def ok(self) -> bool:
        return abs(self.paper - self.mine) <= self.tolerance + 1e-9


RESULTS: list[Result] = []
SKIPPED: list[str] = []


def skip(what: str, why: str) -> None:
    """Record a check that cannot run here, and say so; a missing raw file is not a failure."""
    SKIPPED.append(what)
    print(f"audit: SKIPPED {what}: {why}")


def check(name: str, paper: float, mine: float, tolerance: float = 0.051) -> None:
    RESULTS.append(Result(name, float(paper), float(mine), tolerance))


def number(text: str) -> float:
    """The first number of a table cell or macro: '-16.9 [..]', '1,345', '\\ensuremath{5...}'."""
    found = re.search(r"[-+]?\d[\d,]*\.?\d*", text.replace("$", ""))
    if found is None:
        raise ValueError(f"no number in {text!r}")
    return float(found.group().replace(",", ""))


def numbers(text: str) -> list[float]:
    return [
        float(x.replace(",", "")) for x in re.findall(r"[-+]?\d[\d,]*\.?\d*", text.replace("$", ""))
    ]


# ---------------------------------------------------------------------------- loading


@dataclass
class Evaluation:
    correct: np.ndarray  # per question: share of samples graded correct
    unfinished: np.ndarray  # share without an end token
    unfinished_wrong: np.ndarray  # share without an end token and not correct
    tokens: np.ndarray  # mean generated tokens per question
    loop: float
    tokens_per_correct: float
    outcomes: dict[str, float]  # shares of the four ways a response can end
    budget: dict[int, float]  # accuracy counting only responses finished within a budget
    finished_n: np.ndarray  # per question: finished samples
    finished_c: np.ndarray  # per question: finished samples graded correct

    @property
    def accuracy(self) -> float:
        return float(self.correct.mean())


def has_loop(ids: Sequence[int]) -> bool:
    """A block of 8 to 200 tokens repeated four times in a row inside the last 1,024 tokens."""
    tail = np.asarray(ids[-1024:])
    for block in range(8, min(200, len(tail) // 4) + 1):
        same = np.flatnonzero(tail[block:] != tail[:-block])
        edges = np.concatenate(([-1], same, [len(tail) - block]))
        if np.diff(edges).max() - 1 >= 3 * block:
            return True
    return False


def load_evaluation(path: Path, loops: bool = True) -> Evaluation:
    per_question: dict[str, list[dict]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        per_question.setdefault(row["question_id"], []).append(row)
    names = sorted(per_question)

    def column(value) -> np.ndarray:
        return np.array([np.mean([value(r) for r in per_question[n]]) for n in names])

    rows = [r for n in names for r in per_question[n]]
    correct = lambda r: r["grade"] == "correct"  # noqa: E731
    stopped = lambda r: r["finish_reason"] == "stop"  # noqa: E731
    total_correct = sum(correct(r) for r in rows)
    looping = [not stopped(r) and has_loop(r["token_ids"]) for r in rows]
    outcomes = {
        "finished_correct": np.mean([stopped(r) and correct(r) for r in rows]),
        "finished_wrong": np.mean([stopped(r) and not correct(r) for r in rows]),
        "unfinished_looping": np.mean(looping),
        "unfinished_not_looping": np.mean([not stopped(r) for r in rows]) - np.mean(looping),
    }
    budget = {
        b: float(np.mean([correct(r) and stopped(r) and r["num_tokens"] <= b for r in rows]))
        for b in (1024, 2048, 4096, 8192, 16384)
    }
    return Evaluation(
        column(correct),
        column(lambda r: not stopped(r)),
        column(lambda r: not stopped(r) and not correct(r)),
        column(lambda r: r["num_tokens"]),
        float(np.mean([has_loop(r["token_ids"]) for r in rows])) if loops else float("nan"),
        sum(r["num_tokens"] for r in rows) / total_correct if total_correct else float("inf"),
        outcomes,
        budget,
        column(stopped) * len(per_question[names[0]]),
        column(lambda r: stopped(r) and correct(r)) * len(per_question[names[0]]),
    )


def find(root: Path) -> dict[tuple[str, int, str], Path]:
    """(model id, evaluation seed, benchmark) -> generations file."""
    found = {}
    for meta in sorted(root.glob("*/*/*/meta.json")):
        seed = json.loads(meta.read_text(encoding="utf-8"))["seeds"].get("eval_base")
        if seed is None:
            continue
        for bench in BENCHMARKS:
            if (meta.parent / f"{bench}.jsonl").exists():
                found[(meta.parent.name, seed, bench)] = meta.parent / f"{bench}.jsonl"
    return found


class Study:
    def __init__(self, root: Path):
        self.root, self.paths, self.cache = root, find(root), {}

    def get(self, model: str, seed: int = 0, bench: str = "math500", loops: bool = False):
        key = (model, seed, bench)
        if key not in self.cache or (loops and np.isnan(self.cache[key].loop)):
            self.cache[key] = load_evaluation(self.paths[key], loops)
        return self.cache[key]


# ---------------------------------------------------------------------------- statistics


def draws(size: int, seed: int = SEED) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, size, (RESAMPLES, size))


def interval(values: np.ndarray, resampled: np.ndarray) -> tuple[float, float]:
    low, high = np.percentile(resampled, [2.5, 97.5])
    return float(low), float(high)


def paired(first: np.ndarray, second: np.ndarray, seed: int = SEED) -> tuple[float, float, float]:
    diff = first - second
    idx = draws(len(diff), seed)
    low, high = interval(diff, diff[idx].mean(axis=1))
    return float(diff.mean()), low, high


def t_interval(values: Sequence[float]) -> tuple[float, float, float]:
    values = np.asarray(values, dtype=float)
    half = sps.t.ppf(0.975, len(values) - 1) * values.std(ddof=1) / np.sqrt(len(values))
    return float(values.mean()), float(values.mean() - half), float(values.mean() + half)


def reversal(first: Sequence[float], second: Sequence[float], matched: bool) -> float:
    sign = np.sign(np.mean(first) - np.mean(second))
    pairs = (
        list(zip(first, second, strict=True))
        if matched
        else [(a, b) for a in first for b in second]
    )
    return float(np.mean([np.sign(a - b) * sign < 0 for a, b in pairs]))


# ---------------------------------------------------------------------------- the paper


def macros(paper: Path) -> dict[str, str]:
    text = (paper / "numbers.tex").read_text(encoding="utf-8")
    return dict(re.findall(r"\\newcommand\{\\(\w+)\}\{(.*)\}$", text, flags=re.M))


def table_rows(path: Path) -> list[list[str]]:
    body = path.read_text(encoding="utf-8").split(r"\midrule")[1].split(r"\bottomrule")[0]
    return [[c.strip() for c in line.rstrip("\\ ").split("&")] for line in body.strip().split("\n")]


def csv_rows(path: Path) -> list[dict[str, str]]:
    return list(csv.DictReader(path.open(encoding="utf-8")))


def audit_serving(study: Study, paper: Path) -> None:
    for row in table_rows(paper / "system_quantization.tex"):
        model = row[0].replace(" (post-hoc)", "")
        mine = study.get(f"{model}.{row[1]}")
        check(
            f"system_quantization {row[0]} {row[1]} accuracy", number(row[2]), 100 * mine.accuracy
        )


def noise(study: Study, models: dict[str, Evaluation]) -> tuple[dict[str, float], float]:
    """Analytic sampling sd per run type, and the sd measured over repeated evaluations."""
    analytic = {}
    for method in ("full", "lora"):
        variances = []
        for e in runs_of(models, method).values():
            k = 4  # samples per MATH-500 question; p(1-p)/(k-1) per question
            variances.append((e.correct * (1 - e.correct) / (k - 1)).sum() / len(e.correct) ** 2)
        analytic[method] = float(np.sqrt(np.mean(variances)))
    groups = [
        [study.get(m, s).accuracy for s in range(4) if (m, s, "math500") in study.paths]
        for m in ("base-0.5b", "full-d1-t1")
    ]
    squares = sum(((np.array(g) - np.mean(g)) ** 2).sum() for g in groups)
    return analytic, float(np.sqrt(squares / sum(len(g) - 1 for g in groups)))


def audit_models(study: Study, paper: Path) -> dict[str, Evaluation]:
    """Tables of MATH-500 results and of all benchmarks, one row per model."""
    models = {}
    for row in table_rows(paper / "table_runs.tex"):
        model = row[0]
        mine = study.get(model, 0, "math500", loops=True)
        models[model] = mine
        check(f"table_runs {model} accuracy", number(row[1]), 100 * mine.accuracy)
        if "[" in row[3]:
            reference = study.get("base-1.5b" if "1.5b" in model else "base-0.5b")
            for k, (cell, value) in enumerate(
                zip(
                    numbers(row[2] + " " + row[3]),
                    paired(mine.correct, reference.correct),
                    strict=True,
                )
            ):
                check(
                    f"table_runs {model} change #{k}", cell, 100 * value, 0.051 if k == 0 else 0.25
                )
        check(f"table_runs {model} tokens", number(row[4]), mine.tokens.mean(), 0.51)
        check(f"table_runs {model} unfinished", number(row[5]), 100 * mine.unfinished.mean())
        check(f"table_runs {model} loop", number(row[6]), 100 * mine.loop)
    # The seed-0 evaluation of the base model is also in the control table: same printed rate.
    control = paper / "table_control.tex"
    if control.exists():
        arm = {row[0]: row for row in table_rows(control)}
        check(
            "cut off share of the base model, control table against runs table",
            number(arm["Base model, seed-0 evaluation"][4]),
            number(next(r for r in table_rows(paper / "table_runs.tex") if r[0] == "base-0.5b")[5]),
            0,
        )
    for row in table_rows(paper / "table_benchmarks.tex"):
        scores = [100 * study.get(row[0], 0, b).accuracy for b in BENCHMARKS]
        for cell, value, bench in zip(row[1:4], scores, BENCHMARKS, strict=True):
            check(f"table_benchmarks {row[0]} {bench}", number(cell), value)
        check(f"table_benchmarks {row[0]} mean", number(row[4]), float(np.mean(scores)))
    return models


def runs_of(models: dict[str, Evaluation], method: str) -> dict[str, Evaluation]:
    return {
        m: e
        for m, e in models.items()
        if m.startswith(f"{method}-d") and not m.endswith("repeat") and "1.5b" not in m
    }


def audit_effects(study: Study, models: dict[str, Evaluation], values: dict, paper: Path) -> None:
    base = models["base-0.5b"]
    check("BaseAccuracy", number(values["BaseAccuracy"]), 100 * base.accuracy)
    deltas = {}
    for method, title in (("full", "Full"), ("lora", "Lora")):
        runs = runs_of(models, method)
        assert len(runs) == 6, runs.keys()
        deltas[method] = {m: 100 * (e.accuracy - base.accuracy) for m, e in runs.items()}
        mean, low, high = t_interval(list(deltas[method].values()))
        for suffix, value in (("", mean), ("Low", low), ("High", high)):
            check(f"Delta{title}{suffix}", number(values[f"Delta{title}{suffix}"]), value)
    full, lora = deltas["full"], deltas["lora"]
    matched = [lora[m.replace("full", "lora")] - d for m, d in full.items()]
    for suffix, value in zip(("", "Low", "High"), t_interval(matched), strict=True):
        check(f"LoraMinusFull{suffix}", number(values[f"LoraMinusFull{suffix}"]), value)
    # RQ3: the interval stays inside minus and plus the smallest effect of interest (2 points).
    _, low_matched, high_matched = t_interval(matched)
    check("LoraMinusFull upper limit below the smallest effect", 1, float(high_matched < 2), 0)
    check(
        "LoraMinusFull lower limit above minus the smallest effect", 1, float(low_matched > -2), 0
    )
    check(
        "AdapterExclusion names an excluded advantage",
        1,
        float("advantage" in values["AdapterExclusion"]),
        0,
    )
    mean, low, high = paired(models["lora-1.5b-d1-t1"].correct, study.get("base-1.5b").correct)
    for suffix, value in zip(("", "Low", "High"), (mean, low, high), strict=True):
        check(f"DeltaLarge{suffix}", number(values[f"DeltaLarge{suffix}"]), 100 * value, 0.15)

    # RQ1: how many full runs meet all three conditions.
    counted = 0
    for run in runs_of(models, "full").values():
        _, _, delta_high = paired(run.correct, base.correct)
        _, unfinished_low, _ = paired(run.unfinished, base.unfinished)
        counted += delta_high < 0 and run.tokens.mean() > base.tokens.mean() and unfinished_low > 0
    check("RunsCounted", number(values["RunsCounted"]), counted, 0)

    # RQ4: the truncation share of the loss over the full runs that lose two points or more.
    entering = [e for m, e in runs_of(models, "full").items() if full[m] <= -2]
    check("RunsEntering", number(values["RunsEntering"]), len(entering), 0)
    loss = base.correct - np.mean([e.correct for e in entering], axis=0)
    extra = np.mean([e.unfinished_wrong for e in entering], axis=0) - base.unfinished_wrong
    idx = draws(len(loss))
    share = extra.mean() / loss.mean()
    low, high = np.percentile(extra[idx].mean(axis=1) / loss[idx].mean(axis=1), [2.5, 97.5])
    for suffix, value in (("", share), ("Low", low), ("High", high)):
        check(f"TruncationShare{suffix}", number(values[f"TruncationShare{suffix}"]), value, 0.03)

    # RQ5a: tokens per correct answer, against the base model of the same size.
    cost = {m: e.tokens_per_correct for m, e in models.items()}
    check("BaseTokensPerCorrect", number(values["BaseTokensPerCorrect"]), cost["base-0.5b"], 0.51)
    small = [c for m, c in cost.items() if m.startswith(("full", "lora-d")) and "1.5b" not in m]
    check(
        "TrainedTokensPerCorrectLow", number(values["TrainedTokensPerCorrectLow"]), min(small), 0.51
    )
    check(
        "TrainedTokensPerCorrectHigh",
        number(values["TrainedTokensPerCorrectHigh"]),
        max(small),
        0.51,
    )
    ratios = [
        c / cost["base-1.5b" if "1.5b" in m else "base-0.5b"]
        for m, c in cost.items()
        if not m.startswith("base")
    ]
    check("CostRatioLow", number(values["CostRatioLow"]), min(ratios))
    check("CostRatioHigh", number(values["CostRatioHigh"]), max(ratios))
    check("CostRuns", number(values["CostRuns"]), len(ratios), 0)

    # RQ2: noise, the ratio of run-to-run spread to noise, and reversals.
    analytic, measured = noise(study, models)
    df = (5, 6)  # runs of one type, and re-evaluations
    for method, title in (("full", "Full"), ("lora", "Lora")):
        a = analytic[method]
        check(f"AnalyticNoise{title}", number(values[f"AnalyticNoise{title}"]), 100 * a)
        check(f"MeasuredNoise{title}", number(values[f"MeasuredNoise{title}"]), 100 * measured)
        spread = np.std([e.accuracy for e in runs_of(models, method).values()], ddof=1)
        ratio = spread / max(a, measured)
        low = np.sqrt(ratio**2 / sps.f.ppf(0.975, *df))
        high = np.sqrt(ratio**2 / sps.f.ppf(0.025, *df))
        for suffix, value in (("", ratio), ("Low", low), ("High", high)):
            check(
                f"SigmaRatio{title}{suffix}",
                number(values[f"SigmaRatio{title}{suffix}"]),
                value,
                0.0051,
            )

    acc = {m: e.accuracy for m, e in models.items()}
    f_runs = [m for m in runs_of(models, "full")]
    l_runs = [m for m in runs_of(models, "lora")]
    rates = {
        "lora_vs_full_matched": reversal([acc[m] for m in l_runs], [acc[m] for m in f_runs], True),
        "full_vs_base": reversal([acc[m] for m in f_runs], [acc["base-0.5b"]] * 6, False),
        "lora_vs_base": reversal([acc[m] for m in l_runs], [acc["base-0.5b"]] * 6, False),
    }
    for method, runs in (("full", f_runs), ("lora", l_runs)):
        for first, second in ((1, 2), (1, 3), (2, 3)):
            a = [acc[m] for m in runs if m.split("-")[1] == f"d{first}"]
            b = [acc[m] for m in runs if m.split("-")[1] == f"d{second}"]
            rates[f"{method}_subset{first}_vs_subset{second}"] = reversal(a, b, False)
    for row in table_rows(paper / "table_reversal.tex"):
        name = row[0].replace(r"\_", "_")
        if name in rates:
            check(f"table_reversal {name}", number(row[1]), rates[name], 0.0051)
    span = lambda method: [v for k, v in rates.items() if k.startswith(f"{method}_subset")]  # noqa: E731
    check(
        "ReversalLoraFull",
        number(values["ReversalLoraFull"]),
        rates["lora_vs_full_matched"],
        0.0051,
    )
    check(
        "ReversalSubsetsLow",
        number(values["ReversalSubsetsLow"]),
        min(span("full") + span("lora")),
        0.0051,
    )
    check(
        "ReversalSubsetsHigh",
        number(values["ReversalSubsetsHigh"]),
        max(span("full") + span("lora")),
        0.0051,
    )
    check(
        "ReversalLoraSubsetsLow",
        number(values["ReversalLoraSubsetsLow"]),
        min(span("lora")),
        0.0051,
    )
    check(
        "ReversalFullSubsetsHigh",
        number(values["ReversalFullSubsetsHigh"]),
        max(span("full")),
        0.0051,
    )

    # RQ6: the 1.5B run loses less than the 0.5B LoRA run of the same subset and seed.
    check("RQ6 smaller", 1, float(abs(lora["lora-d1-t1"]) > abs(100 * mean)), 0)


def audit_figures(models: dict[str, Evaluation], repo: Path) -> None:
    """The data behind the outcome and budget figures, from the raw generations."""
    groups = {
        "base": ["base-0.5b"],
        "full": list(runs_of(models, "full")),
        "lora": list(runs_of(models, "lora")),
    }
    analysis = repo / "results/analysis"
    for row in csv_rows(analysis / "outcomes.csv"):
        mine = np.mean([models[m].outcomes[row["category"]] for m in groups[row["group"]]])
        check(f"outcomes {row['group']} {row['category']}", 100 * float(row["share"]), 100 * mine)
    for row in csv_rows(analysis / "budget.csv"):
        if row["group"] in groups:
            mine = np.mean([models[m].budget[int(row["budget"])] for m in groups[row["group"]]])
            check(
                f"budget {row['group']} {row['budget']}", 100 * float(row["accuracy"]), 100 * mine
            )


def audit_validation(runs: Path, values: dict) -> None:
    """Validation loss around the rise after the third epoch, from the raw training logs."""
    curves = {"full": {}, "lora": {}}
    for method in curves:
        for d in (1, 2, 3):
            for t in (1, 2):
                path = runs / f"{method}-d{d}-t{t}" / "train" / "validation.csv"
                for row in csv.DictReader(path.open(encoding="utf-8")):
                    curves[method].setdefault(int(row["step"]), []).append(float(row["loss"]))
    mean = {m: {s: float(np.mean(v)) for s, v in c.items()} for m, c in curves.items()}
    steps = sorted(mean["full"])
    rises = {a: mean["full"][b] - mean["full"][a] for a, b in zip(steps, steps[1:], strict=False)}
    before = max(rises, key=rises.get)
    check("ValidationRiseStep", number(values["ValidationRiseStep"]), before, 0)
    check(
        "ValidationRiseEpoch", number(values["ValidationRiseEpoch"]), before * 4 // steps[-1] + 1, 0
    )
    for method, title in (("full", "Full"), ("lora", "Lora")):
        for when, step in (("Before", before), ("End", steps[-1])):
            key = f"Validation{title}{when}"
            check(key, number(values[key]), mean[method][step], 0.0006)


def audit_learning(study: Study, models: dict[str, Evaluation], runs: Path, paper: Path) -> None:
    for row in table_rows(paper / "table_learning.tex"):
        run = row[0]
        train = runs / run / "train"
        steps = list(csv.DictReader((train / "metrics.csv").open(encoding="utf-8")))
        valid = list(csv.DictReader((train / "validation.csv").open(encoding="utf-8")))
        check(
            f"learning {run} train loss",
            number(row[1]),
            np.mean([float(s["loss"]) for s in steps[-100:]]),
            0.0005,
        )
        check(f"learning {run} validation loss", number(row[2]), float(valid[-1]["loss"]), 0.0005)
        base = "base-1.5b" if "1.5b" in run else "base-0.5b"
        mean, low, high = paired(models[run].tokens, study.get(base).tokens)
        check(f"learning {run} tokens", number(row[3]), models[run].tokens.mean(), 0.51)
        for cell, value, what in zip(
            numbers(row[4]), (mean, low, high), ("shift", "low", "high"), strict=True
        ):
            check(f"learning {run} {what}", cell, value, 25.5 if what != "shift" else 0.51)


def audit_variance(study: Study, models: dict[str, Evaluation], paper: Path) -> None:
    """Method-of-moments components, from the 3 x 2 table of run accuracies."""
    analytic, measured = noise(study, models)
    for method in ("full", "lora"):
        runs = runs_of(models, method)
        table = np.array(
            [[100 * runs[f"{method}-d{d}-t{t}"].accuracy for t in (1, 2)] for d in (1, 2, 3)]
        )
        sd_sampling = 100 * max(analytic[method], measured)
        n_rows, n_cols = table.shape
        row_means, col_means, grand = table.mean(1), table.mean(0), table.mean()
        residual = table - row_means[:, None] - col_means[None, :] + grand
        ms_rows = n_cols * np.sum((row_means - grand) ** 2) / (n_rows - 1)
        ms_cols = n_rows * np.sum((col_means - grand) ** 2) / (n_cols - 1)
        ms_err = np.sum(residual**2) / ((n_rows - 1) * (n_cols - 1))
        mine = {
            "subset": max(0.0, (ms_rows - ms_err) / n_cols),
            "seed": max(0.0, (ms_cols - ms_err) / n_rows),
            "residual": max(0.0, ms_err - sd_sampling**2),
        }
        for row in table_rows(paper / "table_variance.tex"):
            if row[0] == method and row[1] == "moments":
                check(f"variance {method} moments {row[2]}", number(row[3]), mine[row[2]], 0.0051)


def audit_quantization(study: Study, paper: Path, values: dict) -> None:
    sources = {
        "base-0.5b": "base-0.5b",
        "lora-d1-t1": "lora-d1-t1",
        "full-d1-t1": "full-d1-t1",
    }
    macros_by_scheme = {"fp8": "Weights", "fp8kv": "Kv", "fp8kvcal": "KvCal", "awq": "Awq"}
    title = {"base-0.5b": "Base", "lora-d1-t1": "Lora", "full-d1-t1": "Full"}
    counts = {
        group: {"long": 0, "short": 0, "undetermined": 0, "variants": 0}
        for group in ("Pre", "Post")
    }
    rows = table_rows(paper / "table_quantization_accuracy.tex")
    for row in rows:
        model, scheme = row[0], row[1].replace(" (post-hoc)", "")
        reference = study.get(f"{sources[model]}.bf16")
        quantized = study.get(f"{sources[model]}.{scheme}")
        delta = paired(quantized.correct, reference.correct)
        order = np.argsort(reference.tokens, kind="stable")
        third = len(order) // 3
        gap = quantized.correct - reference.correct
        short, long = gap[order[:third]], gap[order[-third:]]
        resampled = long[draws(third)].mean(axis=1) - short[draws(third, SEED + 1)].mean(axis=1)
        low, high = interval(gap, resampled)
        difference = long.mean() - short.mean()
        cells = (
            numbers(row[2] + " " + row[3])
            + numbers(row[4] + " " + row[5])
            + [number(row[6]), number(row[7])]
        )
        mine = [100 * v for v in delta] + [100 * v for v in (difference, low, high)]
        mine += [
            100 * reference.correct[order[:third]].mean(),
            100 * reference.correct[order[-third:]].mean(),
        ]
        for k, (cell, value) in enumerate(zip(cells, mine, strict=True)):
            check(
                f"quantization {model} {scheme} #{k}",
                cell,
                value,
                0.051 if k in (0, 3, 6, 7) else 0.25,
            )
        group = "Post" if scheme == "fp8kvcal" else "Pre"
        counts[group]["variants"] += 1
        counts[group]["long" if high < 0 else "short" if low > 0 else "undetermined"] += 1
        if macros_by_scheme[scheme]:
            key = f"Quant{title[model]}{macros_by_scheme[scheme]}"
            check(key, number(values[key]), 100 * delta[0], 0.051)
    for group, found in counts.items():
        for name, key in (
            ("Variants", "variants"),
            ("LongWorse", "long"),
            ("ShortWorse", "short"),
            ("Undetermined", "undetermined"),
        ):
            check(f"Quant{group}{name}", number(values[f"Quant{group}{name}"]), found[key], 0)
    # The note below the table states the same counts.
    note = (paper / "table_quantization_accuracy-note.tex").read_text(encoding="utf-8")
    stated = re.findall(
        r"\((\d+)\): interval below zero in (\d+), includes zero in (\d+), above zero in (\d+)",
        note,
    )
    for (variants, long, undetermined, short), group in zip(stated, ("Pre", "Post"), strict=True):
        found = counts[group]
        mine = (found["variants"], found["long"], found["undetermined"], found["short"])
        for k, (cell, value) in enumerate(
            zip(map(float, (variants, long, undetermined, short)), mine, strict=True)
        ):
            check(f"quantization note {group} #{k}", cell, value, 0)


def tercile_parts(reference: Evaluation) -> dict[str, np.ndarray]:
    order = np.argsort(reference.tokens, kind="stable")
    third = len(order) // 3
    return {"short": order[:third], "middle": order[third:-third], "long": order[-third:]}


def audit_detail(study: Study, models: dict[str, Evaluation], repo: Path, values: dict) -> None:
    """Numbers of the detailed statements: reference scores, outcomes, spread, terciles, NLL."""
    paper = repo / "paper/generated"
    base = models["base-0.5b"]
    runs = {m: runs_of(models, m) for m in ("full", "lora")}

    # Reference scores and the sanity band.
    reported = {"ReportedMathSmall": 34.4, "ReportedMathLarge": 55.2}  # Qwen2.5 report, Table 10
    for name, value in reported.items():
        check(name, number(values[name]), value, 0.0)
    prereg = (repo / "docs/prereg.md").read_text(encoding="utf-8")
    low, high = map(float, re.search(r"between (\d+) and (\d+) points", prereg).groups())
    check("SanityLow", number(values["SanityLow"]), low, 0)
    check("SanityHigh", number(values["SanityHigh"]), high, 0)
    seeds = [study.get("base-0.5b", s).accuracy for s in range(4)]
    check("BaseSeedMean", number(values["BaseSeedMean"]), 100 * np.mean(seeds))
    check("BaseSeedGap", number(values["BaseSeedGap"]), 100 * (np.mean(seeds) - seeds[0]))
    # The reference evaluation (seed 0) is the only one that every trained model has.
    only_seed_zero = all(
        (m, 1, "math500") not in study.paths
        for m in {k[0] for k in study.paths}
        if m not in ("base-0.5b", "full-d1-t1")
    )
    check(
        "evaluations with a second seed exist only for the two noise models",
        1,
        float(only_seed_zero),
        0,
    )
    check(
        "BaseRecheckAccuracy",
        number(values["BaseRecheckAccuracy"]),
        100 * study.get("base-0.5b-recheck.bf16").accuracy,
    )
    check(
        "BaseRecheckAccuracy is not one of the base evaluations",
        float(
            all(
                abs(
                    study.get("base-0.5b", k).accuracy
                    - study.get("base-0.5b-recheck.bf16").accuracy
                )
                > 1e-9
                for k in range(4)
            )
        ),
        1,
        0,
    )
    check(
        "BaseLargeAccuracy",
        number(values["BaseLargeAccuracy"]),
        100 * study.get("base-1.5b").accuracy,
    )
    equal = abs(100 * study.get("base-1.5b").accuracy - reported["ReportedMathLarge"]) < 0.05
    check(
        "ReportLargeRelation (same value as the report)",
        float(values["ReportLargeRelation"] == "the same as"),
        float(equal),
        0,
    )

    log = (repo / "docs/verification.md").read_text(encoding="utf-8")
    version, day, month, year = re.search(
        r"2506\.07712>? \((v\d+), (\d+) ([A-Z][a-z]+) (\d{4})\)", log
    ).groups()
    check("LuoVersion", float(values["LuoVersion"] == version), 1, 0)
    check("LuoDate", float(values["LuoDate"].startswith(f"{day} {month}")), 1, 0)
    check("LuoDate year", number(values["LuoDate"].split()[-1]), float(year), 0)

    # Contamination filter: thresholds from the code, counts from the data summary.
    code = (repo / "src/data/contamination.py").read_text(encoding="utf-8")
    for name, constant in (
        ("NgramSize", "NGRAM"),
        ("JaccardThreshold", "JACCARD_THRESHOLD"),
        ("RatioThreshold", "RATIO_THRESHOLD"),
    ):
        mine = float(re.search(rf"^{constant} = ([\d.]+)", code, flags=re.M).group(1))
        check(name, number(values[name]), mine, 0)
    found = json.loads((repo / "results/data/summary.json").read_text(encoding="utf-8"))
    for rule in ("exact", "ngram", "ratio"):
        check(
            f"Contam{rule.title()}",
            number(values[f"Contam{rule.title()}"]),
            found["contaminated"].get(rule, 0),
            0,
        )

    # Where responses fall, and accuracy within a budget (8k and 16k).
    groups = {
        "Base": [base],
        "Full": list(runs["full"].values()),
        "Lora": list(runs["lora"].values()),
    }
    wrong = {
        g: 100 * np.mean([e.outcomes["finished_wrong"] for e in es]) for g, es in groups.items()
    }
    for g, value in wrong.items():
        check(f"FinishedWrong{g}", number(values[f"FinishedWrong{g}"]), value)
        if g != "Base":
            check(
                f"FinishedWrongChange{g}",
                number(values[f"FinishedWrongChange{g}"]),
                value - wrong["Base"],
            )
    for g, es in groups.items():
        eight = 100 * np.mean([e.budget[8192] for e in es])
        sixteen = 100 * np.mean([e.budget[16384] for e in es])
        check(f"Budget{g}AtEight", number(values[f"Budget{g}AtEight"]), eight)
        check(f"Budget{g}AtSixteen", number(values[f"Budget{g}AtSixteen"]), sixteen)
        if g != "Base":
            check(f"BudgetGain{g}", number(values[f"BudgetGain{g}"]), sixteen - eight)

    # Truncation share of the loss for the LoRA runs (post-hoc), as for the full runs.
    entering = [e for e in runs["lora"].values() if 100 * (e.accuracy - base.accuracy) <= -2]
    loss = base.correct - np.mean([e.correct for e in entering], axis=0)
    extra = np.mean([e.unfinished_wrong for e in entering], axis=0) - base.unfinished_wrong
    idx = draws(len(loss))
    resampled = extra[idx].mean(axis=1) / loss[idx].mean(axis=1)
    mine = (extra.mean() / loss.mean(), *np.percentile(resampled, [2.5, 97.5]))
    for suffix, value in zip(("", "Low", "High"), mine, strict=True):
        check(
            f"TruncationShareLora{suffix}",
            number(values[f"TruncationShareLora{suffix}"]),
            value,
            0.05,
        )

    # One run: question-level bootstrap interval (as in the table of runs).
    for method, title in (("full", "Full"), ("lora", "Lora")):
        mean, lo, hi = paired(models[f"{method}-d1-t1"].correct, base.correct)
        for suffix, value, tolerance in (("", mean, 0.051), ("Low", lo, 0.25), ("High", hi, 0.25)):
            check(
                f"Single{title}{suffix}",
                number(values[f"Single{title}{suffix}"]),
                100 * value,
                tolerance,
            )

    # Spread between runs against the two kinds of noise.
    analytic, measured = noise(study, models)
    for method, title in (("full", "Full"), ("lora", "Lora")):
        spread = 100 * np.std([e.accuracy for e in runs[method].values()], ddof=1)
        check(f"SigmaRun{title}", number(values[f"SigmaRun{title}"]), spread)
        check(f"SigmaRun{title} below measured noise", 1, float(spread < 100 * measured), 0)
        check(f"SigmaRun{title} above analytic noise", 1, float(spread > 100 * analytic[method]), 0)
        first, repeat = (
            models[f"{method}-d1-t1"].accuracy,
            models[f"{method}-d1-t1-repeat"].accuracy,
        )
        difference = 100 * abs(first - repeat)
        unclipped = difference**2 / 2 - (100 * max(analytic[method], measured)) ** 2
        check(f"NondetDiff{title}", number(values[f"NondetDiff{title}"]), difference)
        shown = [
            number(r[1])
            for r in table_rows(paper / "table_runs.tex")
            if r[0] in (f"{method}-d1-t1", f"{method}-d1-t1-repeat")
        ]
        check(
            f"NondetRounded{title}",
            number(values[f"NondetRounded{title}"]),
            abs(np.diff(shown)[0]),
            0.0005,
        )
        check(
            f"NondetRounded{title} within a rounding of the difference",
            number(values[f"NondetRounded{title}"]),
            difference,
            0.1005,
        )
        check(f"NondetRaw{title}", number(values[f"NondetRaw{title}"]), unclipped, 0.02)
        row = next(
            r
            for r in table_rows(paper / "table_variance.tex")
            if r[:2] == [method, r"repeat\_pair"]
        )
        check(f"table_variance {method} repeat pair unclipped", numbers(row[3])[1], unclipped, 0.02)
        check(f"table_variance {method} repeat pair is clipped", 1, float(unclipped < 0), 0)

    # Quantization: floor, relative loss by tercile, calibrated cache, pods, NLL.
    schemes = {"Awq": "awq", "Kv": "fp8kv"}
    titles = {"base-0.5b": "Base", "lora-d1-t1": "Lora", "full-d1-t1": "Full"}
    deltas, floor = {}, []
    for model, title in titles.items():
        reference = study.get(f"{model}.bf16")
        parts = tercile_parts(reference)
        floor.append(100 * reference.correct[parts["long"]].mean())
        for scheme in ("awq", "fp8kv", "fp8kvcal"):
            quantized = study.get(f"{model}.{scheme}")
            deltas[model, scheme] = 100 * (quantized.accuracy - reference.accuracy)
            for part, index in parts.items():
                before, after = reference.correct[index], quantized.correct[index]
                relative = 100 * (after.mean() / before.mean() - 1)
                macro = next((m for m, sc in schemes.items() if sc == scheme), None)
                if macro:
                    key = f"QuantRel{title}{macro}{part.title()}"
                    check(key, number(values[key]), relative, 0.51)
                if scheme in ("awq", "fp8kv", "fp8kvcal"):
                    rows = [
                        r
                        for r in table_rows(paper / "table_quantization_terciles.tex")
                        if r[0] == model and r[1].replace(" (post-hoc)", "") == scheme
                    ]
                    cells = numbers(rows[0][2 + list(parts).index(part)])
                    drawn = after[draws(len(index))].mean(axis=1) / before[draws(len(index))].mean(
                        axis=1
                    )
                    low_high = np.percentile(100 * (drawn - 1), [2.5, 97.5])
                    check(f"table_terciles {model} {scheme} {part}", cells[0], relative, 0.51)
                    for k, value in enumerate(low_high):
                        check(
                            f"table_terciles {model} {scheme} {part} CI{k}",
                            cells[1 + k],
                            value,
                            6.0,
                        )
    check("QuantLongFloorLow", number(values["QuantLongFloorLow"]), min(floor))
    check("QuantLongFloorHigh", number(values["QuantLongFloorHigh"]), max(floor))
    # The text calls the longest tercile a floor ("few points to lose"); the data must agree.
    check("longest tercile of every bf16 model is below 15%", 1, float(max(floor) < 15), 0)
    for model, title in titles.items():
        gap = deltas[model, "fp8kvcal"] - deltas[model, "fp8kv"]
        check(f"KvCalMinusKv{title}", number(values[f"KvCalMinusKv{title}"]), gap)
    pods = 100 * abs(
        study.get("base-0.5b.bf16").accuracy - study.get("base-0.5b-recheck.bf16").accuracy
    )
    check("PodDiff", number(values["PodDiff"]), pods)

    def curve(model: str, scheme: str) -> dict[int, float]:
        path = study.paths[(f"{model}.{scheme}", 0, "math500")].parent / "nll.csv"
        return {int(r["position_from"]): float(r["mean_nll"]) for r in csv_rows(path)}

    for model, title in titles.items():
        reference = curve(model, "bf16")
        for macro, scheme in schemes.items():
            variant = curve(model, scheme)
            positions = sorted(reference)
            gap = [variant[p] - reference[p] for p in positions]
            slope = np.polyfit(np.array(positions) / 1024, gap, 1)[0]
            check(
                f"NllSlope{macro}{title}", number(values[f"NllSlope{macro}{title}"]), slope, 0.00006
            )
            if scheme == "awq":
                check(f"NllAwq{title}First", number(values[f"NllAwq{title}First"]), gap[0], 0.0006)
                check(f"NllAwq{title}Last", number(values[f"NllAwq{title}Last"]), gap[-1], 0.0006)

    # Versions pinned for the serving stack and for the Liger library.
    for name, file, package in (
        ("VllmVersion", "requirements-vllm.lock", "vllm"),
        ("LigerVersion", "requirements-gpu.lock", "liger-kernel"),
    ):
        pinned = re.search(
            rf"^{package}==([\w.]+)", (repo / file).read_text(encoding="utf-8"), flags=re.M
        )
        check(f"{name} pinned", 1, float(values[name] == pinned.group(1)), 0)

    audit_kernel_and_cost(study, repo, values)


def audit_extra(study: Study, models: dict[str, Evaluation], repo: Path, values: dict) -> None:
    """Post-hoc analyses added in v1.1: finished-only accuracy."""
    base = models["base-0.5b"]
    samples = 4
    shares, accuracies = {}, {}
    differences = {}
    for method in ("full", "lora"):
        per_run, shares[method], accuracies[method] = [], [], []
        for run in runs_of(models, method).values():
            both = (run.finished_n > 0) & (base.finished_n > 0)
            gap = np.zeros(len(both))
            gap[both] = (
                run.finished_c[both] / run.finished_n[both]
                - base.finished_c[both] / base.finished_n[both]
            )
            per_run.append((gap, both.astype(float)))
            shares[method].append(run.finished_n.sum() / (len(both) * samples))
            accuracies[method].append(run.finished_c.sum() / run.finished_n.sum())
        idx = draws(len(base.finished_n), SEED + 3)
        resampled = np.mean([g[idx].sum(axis=1) / v[idx].sum(axis=1) for g, v in per_run], axis=0)
        point = float(np.mean([g.sum() / v.sum() for g, v in per_run]))
        low, high = interval(point, resampled)
        differences[method] = (point, low, high, float(np.mean([v.sum() for _, v in per_run])))
    check(
        "FinAccBase",
        number(values["FinAccBase"]),
        100 * base.finished_c.sum() / base.finished_n.sum(),
    )
    check(
        "FinShareBase",
        number(values["FinShareBase"]),
        100 * base.finished_n.sum() / (len(base.finished_n) * samples),
    )
    for method, title in (("full", "Full"), ("lora", "Lora")):
        check(f"FinAcc{title}", number(values[f"FinAcc{title}"]), 100 * np.mean(accuracies[method]))
        check(f"FinShare{title}", number(values[f"FinShare{title}"]), 100 * np.mean(shares[method]))
        point, low, high, questions = differences[method]
        check(f"FinDiff{title}", number(values[f"FinDiff{title}"]), 100 * point)
        check(f"FinDiff{title}Low", number(values[f"FinDiff{title}Low"]), 100 * low, 0.25)
        check(f"FinDiff{title}High", number(values[f"FinDiff{title}High"]), 100 * high, 0.25)
        check(f"FinQuestions{title}", number(values[f"FinQuestions{title}"]), questions, 0.51)
        # The text says that accuracy also fell among finished responses.
        check(f"FinDiff{title} is below zero (interval)", 1, float(high < 0), 0)


def audit_noise_sources(study: Study, models: dict[str, Evaluation], values: dict) -> None:
    """Provenance of the measured noise, and the RQ2 ratio with the trained model's noise."""
    analytic, _ = noise(study, models)
    for title, model in (("Base", "base-0.5b"), ("Trained", "full-d1-t1")):
        seeds = [s for s in range(4) if (model, s, "math500") in study.paths]
        accuracies = np.array([study.get(model, s).accuracy for s in seeds])
        pods = set()
        for seed in seeds:
            meta = study.paths[(model, seed, "math500")].parent / "meta.json"
            pods.add(json.loads(meta.read_text(encoding="utf-8"))["hardware"]["pod_id"])
        check(f"Noise{title}Evals", number(values[f"Noise{title}Evals"]), len(seeds), 0)
        check(f"Noise{title}Df", number(values[f"Noise{title}Df"]), len(seeds) - 1, 0)
        check(f"Noise{title}Pods", number(values[f"Noise{title}Pods"]), len(pods), 0)
        check(f"Noise{title}Sd", number(values[f"Noise{title}Sd"]), 100 * accuracies.std(ddof=1))
        # Every evaluation of a model used another sampling seed.
        check(f"{title} evaluations use distinct seeds", len(seeds), len(set(seeds)), 0)
    check("NoisePooledDf", number(values["NoisePooledDf"]), 6, 0)
    for method, title in (("full", "Full"), ("lora", "Lora")):
        accuracies = [e.accuracy for e in runs_of(models, method).values()]
        # The trained model's own noise (0.3 points) is below the analytic one, which is then used.
        ratio = np.std(accuracies, ddof=1) / analytic[method]
        check(
            f"NoiseTrainedRatio{title}", number(values[f"NoiseTrainedRatio{title}"]), ratio, 0.006
        )
        df = len(accuracies) - 1
        low = ratio / np.sqrt(sps.chi2.ppf(0.975, df) / df)
        high = ratio / np.sqrt(sps.chi2.ppf(0.025, df) / df)
        check(
            f"NoiseTrainedRatio{title}Low",
            number(values[f"NoiseTrainedRatio{title}Low"]),
            low,
            0.006,
        )
        check(
            f"NoiseTrainedRatio{title}High",
            number(values[f"NoiseTrainedRatio{title}High"]),
            high,
            0.006,
        )
    check(
        "NoiseLeastPooled",
        number(values["NoiseLeastPooled"]),
        np.sqrt(sps.f.ppf(0.975, 5, 6)),
        0.051,
    )
    check(
        "NoiseLeastTrained",
        number(values["NoiseLeastTrained"]),
        np.sqrt(sps.chi2.ppf(0.975, 5) / 5),
        0.051,
    )


def audit_relative_loss(study: Study, models: dict[str, Evaluation], values: dict) -> None:
    """RQ6: relative loss of the LoRA runs of subset 1 / seed 1, and the paired gap."""
    small_base, large_base = models["base-0.5b"].correct, study.get("base-1.5b").correct
    small, large = models["lora-d1-t1"].correct, models["lora-1.5b-d1-t1"].correct
    six = np.mean([e.correct for e in runs_of(models, "lora").values()], axis=0)
    idx = draws(len(small), SEED + 5)

    def ratio(trained: np.ndarray, base: np.ndarray) -> np.ndarray:
        return trained[idx].mean(axis=1) / base[idx].mean(axis=1) - 1

    for name, trained, base in (
        ("RelLossSmall", small, small_base),
        ("RelLossSix", six, small_base),
        ("RelLossLarge", large, large_base),
    ):
        low, high = np.percentile(100 * ratio(trained, base), [2.5, 97.5])
        check(name, number(values[name]), 100 * (trained.mean() / base.mean() - 1), 0.051)
        check(f"{name}Low", number(values[f"{name}Low"]), low, 0.6)
        check(f"{name}High", number(values[f"{name}High"]), high, 0.6)
    gap = 100 * (ratio(large, large_base) - ratio(small, small_base))
    point = 100 * ((large.mean() / large_base.mean()) - (small.mean() / small_base.mean()))
    low, high = np.percentile(gap, [2.5, 97.5])
    check("RelLossGap", number(values["RelLossGap"]), point, 0.051)
    check("RelLossGapLow", number(values["RelLossGapLow"]), low, 0.8)
    check("RelLossGapHigh", number(values["RelLossGapHigh"]), high, 0.8)
    # The text says that the 1.5B model loses less in relative terms: the interval must agree.
    check("RelLossGap interval above zero", 1, float(low > 0), 0)


def audit_luo(study: Study, models: dict[str, Evaluation], values: dict, repo: Path) -> None:
    """Numbers of Luo et al. as quoted, and our mean over the three benchmarks."""
    text = (repo / "docs/verification.md").read_text(encoding="utf-8")
    # The verification log quotes the sentence that states the two accuracies.
    check("LuoBaseMean is quoted in the verification log", 1, float("from 14% to 11%" in text), 0)
    check("LuoBaseMean", number(values["LuoBaseMean"]), 14, 0)
    check("LuoMeanAtFull", number(values["LuoMeanAtFull"]), 11, 0)
    check("LuoRelAtFull", number(values["LuoRelAtFull"]), 100 * (14 - 11) / 14, 0.5)
    check("LuoUpTo", number(values["LuoUpTo"]), 75, 0)
    check("LuoGemmaLeft", number(values["LuoGemmaLeft"]), 25, 0)
    check(
        "the abstract and Section 2.3 are quoted in the verification log",
        1,
        float("lose up to 75%" in text and "approximately 25% of its baseline" in text),
        0,
    )
    for macro, ours in (
        ("LuoEpochs", "Epochs"),
        ("LuoBatchSize", "BatchSize"),
        ("LuoRate", "FullRate"),
    ):
        # The text says that these settings are the same as ours.
        check(f"{macro} equals our setting", 1, float(values[macro] == values[ours]), 0)

    def three(model: str) -> float:
        return float(np.mean([study.get(model, 0, bench).accuracy for bench in BENCHMARKS]))

    check("ThreeBase", number(values["ThreeBase"]), 100 * three("base-0.5b"))
    for method in ("full", "lora"):
        runs = list(runs_of(models, method))
        mean = np.mean([three(m) for m in runs])
        check(f"Three{method.title()}", number(values[f"Three{method.title()}"]), 100 * mean)
        check(f"Three{method.title()} runs", len(runs), 6, 0)
        math = 100 * np.mean([study.get(m, 0, "math500").accuracy for m in runs])
        check(f"MathMean{method.title()}", number(values[f"MathMean{method.title()}"]), math)
        name = method.title()
        base_math = study.get("base-0.5b", 0, "math500").accuracy
        rel_math = 100 * (1 - math / 100 / base_math)
        check(f"LuoRelMath{name}", number(values[f"LuoRelMath{name}"]), rel_math, 0.5)
        rel_three = 100 * (1 - mean / three("base-0.5b"))
        check(f"LuoRelThree{name}", number(values[f"LuoRelThree{name}"]), rel_three, 0.5)


def audit_kernel_and_cost(study: Study, repo: Path, values: dict) -> None:
    """Liger timings and chunks, loss agreement, and the price behind the serving cost."""
    kernel = csv_rows(repo / "results/system/kernel.csv")
    lengths = sorted({int(r["length"]) for r in kernel})
    short, long = lengths[0], lengths[-1]

    def ms(method: str, length: int) -> float:
        row = next(
            r
            for r in kernel
            if (r["method"], int(r["length"]), r["head_gradient"]) == (method, length, "True")
        )
        return 1000 * float(row["median_seconds"])

    check("KernelShortLen", number(values["KernelShortLen"]), short, 0)
    check("KernelNaiveShortMs", number(values["KernelNaiveShortMs"]), ms("naive", short), 0.051)
    check("KernelLigerShortMs", number(values["KernelLigerShortMs"]), ms("liger", short), 0.051)
    # Liger 0.6.2: chunks = ceil(tokens / next_pow2(ceil(tokens / ceil(vocab / hidden)))).
    vocab, hidden = 151_936, 896
    for tokens, name in ((short, "Short"), (long, "Long")):
        per = -(-vocab // hidden)
        size = 1 << (-(-tokens // per) - 1).bit_length()
        check(f"LigerChunks{name}", number(values[f"LigerChunks{name}"]), -(-tokens // size), 0)
        if name == "Short":
            check("LigerChunkShort", number(values["LigerChunkShort"]), size, 0)

    # The sentence that compares Liger with the naive loss, rebuilt from the raw rows.
    def at(method: str, length: int, head: str, column: str) -> float:
        return next(
            float(r[column])
            for r in kernel
            if (r["method"], int(r["length"]), r["head_gradient"]) == (method, length, head)
        )

    for head, label in (("True", "trainable"), ("False", "frozen")):
        faster = [
            n
            for n in lengths
            if at("liger", n, head, "median_seconds") < at("naive", n, head, "median_seconds")
        ]
        lighter = [
            n
            for n in lengths
            if at("liger", n, head, "extra_memory_gib") < at("naive", n, head, "extra_memory_gib")
        ]
        sentence = values["LigerVersusNaive"]
        part = sentence.split("; ")[0 if head == "True" else 1]
        check(
            f"LigerVersusNaive {label} head names the faster lengths",
            1,
            float(
                ("never faster than the naive loss" in part) == (not faster)
                and all(
                    (f"{n:,}" in part) == (n in faster)
                    for n in lengths
                    if 0 < len(faster) < len(lengths)
                )
            ),
            0,
        )
        check(
            f"LigerVersusNaive {label} head memory",
            1,
            float(("less extra memory at every length" in part) == (len(lighter) == len(lengths))),
            0,
        )
    for length in lengths:
        for head in ("True", "False"):
            losses = [
                float(r["loss"])
                for r in kernel
                if int(r["length"]) == length and r["head_gradient"] == head
            ]
            check(
                f"kernel losses agree {length} {head}",
                1,
                float(max(losses) - min(losses) < 1e-4),
                0,
            )

    # The price per hour behind the cost column, implied by each row, against the ledger.
    ledger = {
        r["pod_id"]: float(r["price_per_hour"]) for r in csv_rows(repo / "results/cost_ledger.csv")
    }
    for row in csv_rows(repo / "results/system/quantization.csv"):
        if row["model_id"].endswith("recheck") or not row["usd_per_1000_correct"]:
            continue
        evaluation = study.get(f"{row['model_id']}.{row['scheme']}")
        k = int(row["samples_per_question"])
        tokens, correct = evaluation.tokens.sum() * k, evaluation.correct.sum() * k
        seconds = tokens / float(row["output_tokens_per_second"])
        implied = float(row["usd_per_1000_correct"]) / 1000 * correct / seconds * 3600
        check(
            f"price {row['model_id']} {row['scheme']}",
            ledger[row["pod_id"]],
            implied,
            0.03 * ledger[row["pod_id"]],
        )


def audit_system(results: Path, values: dict) -> None:
    sysdir = results / "system"
    tput = csv_rows(sysdir / "throughput.csv")
    for row in tput:
        check(
            f"throughput tokens/s {row['model']} {row['micro_batch_tokens']}",
            float(row["tokens_per_second"]),
            float(row["tokens"]) / float(row["seconds"]),
            0.005 * float(row["tokens_per_second"]),
        )
    pick = lambda rows, **kw: next(r for r in rows if all(r[k] == v for k, v in kw.items()))  # noqa: E731
    packed = float(
        pick(tput, model="full-0.5b", packing="True", micro_batch_tokens="16384")[
            "tokens_per_second"
        ]
    )
    plain = float(
        pick(tput, model="full-0.5b", packing="False", micro_batch_tokens="16384")[
            "tokens_per_second"
        ]
    )
    check("TputPacked", number(values["TputPacked"]), packed, 0.51)
    check("TputUnpacked", number(values["TputUnpacked"]), plain, 0.51)
    check("TputPackGain", number(values["TputPackGain"]), 100 * (packed / plain - 1))
    check(
        "TputLora",
        number(values["TputLora"]),
        float(pick(tput, model="lora-0.5b", micro_batch_tokens="16384")["tokens_per_second"]),
        0.51,
    )
    check(
        "TputLarge",
        number(values["TputLarge"]),
        float(pick(tput, model="lora-1.5b", micro_batch_tokens="16384")["tokens_per_second"]),
        0.51,
    )

    attention = csv_rows(sysdir / "attention.csv")
    for row in attention:
        if row["status"] == "ok":
            tokens = int(row["length"])
            check(
                f"attention {row['attention']} {tokens}",
                float(row["tokens_per_second"]),
                tokens / float(row["median_seconds"]),
                0.02 * tokens / float(row["median_seconds"]),
            )
    lengths = sorted({int(r["length"]) for r in attention})
    eager = pick(attention, attention="eager", length=str(lengths[-2]))
    sdpa = pick(attention, attention="sdpa", length=str(lengths[-2]))
    check(
        "AttnSpeedup",
        number(values["AttnSpeedup"]),
        float(sdpa["tokens_per_second"]) / float(eager["tokens_per_second"]),
    )
    check("AttnEagerTps", number(values["AttnEagerTps"]), float(eager["tokens_per_second"]), 0.51)
    check("AttnEagerMem", number(values["AttnEagerMem"]), float(eager["peak_memory_gib"]))
    check("AttnSdpaMem", number(values["AttnSdpaMem"]), float(sdpa["peak_memory_gib"]))

    compiled = csv_rows(sysdir / "compile.csv")
    off, on = pick(compiled, compile="off"), pick(compiled, compile="on")
    change = 100 * (float(on["tokens_per_second"]) / float(off["tokens_per_second"]) - 1)
    check("CompileChange", number(values["CompileChange"]), change)
    check("CompileFirstOn", number(values["CompileFirstOn"]), float(on["first_step_seconds"]))

    kernel = csv_rows(sysdir / "kernel.csv")
    top = str(max(int(r["length"]) for r in kernel))
    for method, title in (
        ("naive", "Naive"),
        ("chunked_pytorch", "Chunked"),
        ("triton", "Triton"),
        ("liger", "Liger"),
    ):
        row = pick(kernel, method=method, length=top, head_gradient="True")
        check(
            f"Kernel{title}Ms",
            number(values[f"Kernel{title}Ms"]),
            1000 * float(row["median_seconds"]),
        )
        check(
            f"Kernel{title}Mem", number(values[f"Kernel{title}Mem"]), float(row["extra_memory_gib"])
        )

    for stem, prefix in (("distributed", "NoPeer"), ("distributed_p2p", "Peer")):
        rows = csv_rows(sysdir / f"{stem}.csv")
        single = float(pick(rows, world_size="1")["tokens_per_second"])
        for method, sync, size, name in (
            ("ddp", "once", "2", "DdpTwo"),
            ("ddp", "once", "4", "DdpFour"),
            ("ddp", "every_micro_batch", "4", "DdpEveryFour"),
            ("fsdp", "once", "4", "FsdpFour"),
            ("fsdp", "every_micro_batch", "4", "FsdpEveryFour"),
        ):
            row = pick(rows, method=method, gradient_sync=sync, world_size=size)
            check(
                f"{prefix}{name}",
                number(values[f"{prefix}{name}"]),
                100 * float(row["tokens_per_second"]) / (int(size) * single),
            )
        nccl = pick(rows, method="fsdp", gradient_sync="once", world_size="4")["nccl_share"]
        check(f"{prefix}FsdpNccl", number(values[f"{prefix}FsdpNccl"]), 100 * float(nccl))

    inference = csv_rows(sysdir / "inference.csv")
    for row in inference:
        check(
            f"inference {row['backend']} {row['concurrency']}",
            float(row["output_tokens_per_second"]),
            float(row["output_tokens"]) / float(row["seconds"]),
            1.0,
        )
    top = max(int(r["concurrency"]) for r in inference)
    ratio = float(
        pick(inference, backend="vllm", concurrency=str(top))["output_tokens_per_second"]
    ) / float(pick(inference, backend="hf", concurrency=str(top))["output_tokens_per_second"])
    check("InfRatioTop", number(values["InfRatioTop"]), ratio)

    profile = csv_rows(sysdir / "profile_ops.csv")
    for rank, title in enumerate(("One", "Two", "Three")):
        check(
            f"ProfShare{title}",
            number(values[f"ProfShare{title}"]),
            100 * float(profile[rank]["share"]),
        )
    kv = csv_rows(sysdir / "kv_cache.csv")
    check("KvSmallBytes", number(values["KvSmallBytes"]), KV_BYTES["0.5B"], 0)
    check("KvLargeBytes", number(values["KvLargeBytes"]), KV_BYTES["1.5B"], 0)
    for row, size in zip(kv, ("0.5B", "1.5B"), strict=True):
        check(f"kv measured {size}", float(row["measured_bytes_per_token"]), KV_BYTES[size], 5.0)
        check(
            f"kv sequences {size}",
            float(row["sequences_of_16384_tokens"]),
            int(row["pool_tokens"]) // 16384,
            1,
        )


def audit_data(root: Path, values: dict) -> None:
    summary = json.loads((root / "results/data/summary.json").read_text(encoding="utf-8"))
    check("EligibleProblems", number(values["EligibleProblems"]), summary["eligible_problems"], 0)
    check("ExaminedExamples", number(values["ExaminedExamples"]), summary["examined"], 0)
    check("TooLongExamples", number(values["TooLongExamples"]), summary["too_long"], 0)
    check(
        "ContaminatedProblems",
        number(values["ContaminatedProblems"]),
        sum(summary["contaminated"].values()),
        0,
    )
    for name, macro in (("subset1", "SubsetSize"), ("validation", "ValidationSize")):
        ids = (root / "results/data" / f"{name}.ids.csv").read_text(encoding="utf-8").splitlines()
        check(macro, number(values[macro]), len(ids) - 1, 0)


# ---------------------------------------------------------------------------- post-hoc controls

RUN_SD = 0.008  # run-to-run standard deviation fixed in the deviations, in accuracy
SMALLEST_EFFECT = 0.02


def jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def difference_interval(
    first: np.ndarray, second: np.ndarray, runs: Sequence[int], base_se: float = 0.0
) -> tuple[float, float, float]:
    """Mean difference and the interval of the rule fixed beforehand."""
    diff = first - second
    resampled = diff[draws(len(diff), SEED + 5)].mean(axis=1)
    se = float(
        np.sqrt(resampled.std(ddof=1) ** 2 + RUN_SD**2 * sum(1 / n for n in runs) + base_se**2)
    )
    return float(diff.mean()), float(diff.mean() - 1.96 * se), float(diff.mean() + 1.96 * se)


def curve_numbers(folder: Path) -> tuple[float, float, int, float]:
    """Mean training loss of the last 100 steps, the lowest validation loss, its step, the last."""
    losses = [float(r["loss"]) for r in csv_rows(folder / "metrics.csv")]
    validation = {int(r["step"]): float(r["loss"]) for r in csv_rows(folder / "validation.csv")}
    best = min(validation, key=lambda step: validation[step])
    return float(np.mean(losses[-100:])), validation[best], best, validation[max(validation)]


def audit_control(study: Study, repo: Path, values: dict) -> None:
    """The short-solution control: arms, differences, decision rule, losses and data shares.

    Needs the raw outputs under `results/extra`, which are not released; without them the
    committed values stay unchecked.
    """
    extra, paper = repo / "results/extra", repo / "paper/generated"
    short_job = extra / "short/short-full-d1/generations"
    long_file = extra / "longmatch/generations/full-longmatch-d1-t1/math500.jsonl"
    lora_job = extra / "short/short-lora-d1/generations"
    if not (short_job.exists() and long_file.exists() and lora_job.exists()):
        skip("short-solution control", "raw data not in repo (results/extra/short, longmatch)")
        return
    short = [
        load_evaluation(short_job / f"full-short-d1-t{k}/math500.jsonl", False) for k in (1, 2)
    ]
    lora_short = [
        load_evaluation(lora_job / f"lora-short-d1-t{k}/math500.jsonl", False) for k in (1, 2)
    ]
    longmatch = load_evaluation(long_file, False)
    original = study.get("full-d1-t1")
    lora_long = [study.get(f"lora-d1-t{k}") for k in (1, 2)]
    base = [study.get("base-0.5b", seed) for seed in (0, 1, 2, 3)]
    mean = lambda evaluations: np.mean([e.correct for e in evaluations], axis=0)  # noqa: E731
    base_four = mean(base)
    base_se = float(np.std([e.accuracy for e in base], ddof=1) / np.sqrt(len(base)))
    comparisons = {
        "CtlBaseDiff": difference_interval(mean(short), base_four, [2], base_se),
        "CtlBaseSeedDiff": difference_interval(mean(short), base[0].correct, [2]),
        "CtlLongDiff": difference_interval(mean(short), longmatch.correct, [2, 1]),
        "CtlMixDiff": difference_interval(longmatch.correct, original.correct, [1, 1]),
        "CtlLoraDiff": difference_interval(mean(lora_short), mean(lora_long), [2, 2]),
    }
    for name, (point, low, high) in comparisons.items():
        check(name, number(values[name]), 100 * point)
        check(f"{name}Low", number(values[f"{name}Low"]), 100 * low, 0.2)
        check(f"{name}High", number(values[f"{name}High"]), 100 * high, 0.2)
    (_, _, base_high), (_, long_low, long_high), (_, mix_low, mix_high) = (
        comparisons["CtlBaseDiff"],
        comparisons["CtlLongDiff"],
        comparisons["CtlMixDiff"],
    )
    base_low = comparisons["CtlBaseDiff"][1]
    outcome = (
        "mixed"
        if base_high < -SMALLEST_EFFECT and long_low > SMALLEST_EFFECT
        else "traces_and_style"
        if long_low > SMALLEST_EFFECT and base_low > -SMALLEST_EFFECT
        else "general_sft"
        if base_high < -SMALLEST_EFFECT and long_high < SMALLEST_EFFECT
        else "undecided"
    )
    check(
        "CtlDecision (the rule applied again)",
        1,
        float(values["CtlDecision"] == outcome.replace("_", r"\_")),
        0,
    )
    influential = mix_low < -SMALLEST_EFFECT or mix_high > SMALLEST_EFFECT
    check(
        "CtlMixVerdict",
        1,
        float(values["CtlMixVerdict"] == ("influential" if influential else "not influential")),
        0,
    )

    for macro, found in (
        ("CtlAccShort", np.mean([e.accuracy for e in short])),
        ("CtlAccLongmatch", longmatch.accuracy),
        ("CtlAccOriginal", original.accuracy),
        ("CtlAccBaseSeed", base[0].accuracy),
        ("CtlAccBaseFour", np.mean([e.accuracy for e in base])),
        ("CtlLoraShortAcc", np.mean([e.accuracy for e in lora_short])),
        ("CtlLoraLongAcc", np.mean([e.accuracy for e in lora_long])),
    ):
        check(macro, number(values[macro]), 100 * found)
    for macro, found in (
        ("CtlTokensShort", np.mean([e.tokens.mean() for e in short])),
        ("CtlTokensLongmatch", longmatch.tokens.mean()),
        ("CtlTokensOriginal", original.tokens.mean()),
    ):
        check(macro, number(values[macro]), found, 0.51)

    arms = {
        "Base model, seed-0 evaluation": [base[0]],
        "Base model, four evaluations": base,
        "Full, short solutions (seeds 1, 2)": short,
        "Full, long traces, same problems (seed 1)": [longmatch],
        "Full, long traces, subset 1 (seed 1)": [original],
        "LoRA, short solutions (seeds 1, 2)": lora_short,
        "LoRA, long traces, subset 1 (seeds 1, 2)": lora_long,
    }
    for row in table_rows(paper / "table_control.tex"):
        group = arms[row[0]]
        label = row[0]
        finished = sum(e.finished_n.sum() for e in group)
        total = sum(len(e.finished_n) * 4 for e in group)
        check(f"control table runs {label}", float(row[1]), len(group), 0)
        check(
            f"control table accuracy {label}",
            float(row[2]),
            100 * np.mean([e.accuracy for e in group]),
        )
        check(
            f"control table finished {label}",
            float(row[3]),
            100 * sum(e.finished_c.sum() for e in group) / finished,
        )
        check(f"control table cut off {label}", float(row[4]), 100 * (1 - finished / total))
        check(
            f"control table tokens {label}",
            number(row[5]),
            float(np.mean([e.tokens.mean() for e in group])),
            0.51,
        )

    short_curves = [curve_numbers(extra / "short/short-full-d1" / f"train-t{k}") for k in (1, 2)]
    long_curve = curve_numbers(extra / "longmatch/train")
    original_curves = [curve_numbers(repo / f"results/runs/full-d1-t{k}/train") for k in (1, 2)]
    check(
        "CtlTrainShort",
        number(values["CtlTrainShort"]),
        np.mean([c[0] for c in short_curves]),
        0.0051,
    )
    check("CtlTrainLongmatch", number(values["CtlTrainLongmatch"]), long_curve[0], 0.00051)
    check(
        "CtlTrainOriginal",
        number(values["CtlTrainOriginal"]),
        np.mean([c[0] for c in original_curves]),
        0.00051,
    )
    check(
        "CtlValMinShort",
        number(values["CtlValMinShort"]),
        np.mean([c[1] for c in short_curves]),
        0.0051,
    )
    check(
        "CtlValMinStepShort",
        number(values["CtlValMinStepShort"]),
        np.mean([c[2] for c in short_curves]),
        0,
    )
    check(
        "CtlValEndShort",
        number(values["CtlValEndShort"]),
        np.mean([c[3] for c in short_curves]),
        0.0051,
    )
    check("CtlValMinLongmatch", number(values["CtlValMinLongmatch"]), long_curve[1], 0.0051)
    check("CtlValEndLongmatch", number(values["CtlValEndLongmatch"]), long_curve[3], 0.0051)

    ids = csv_rows(extra / "short-data.ids.csv")
    check("CtlKept", number(values["CtlKept"]), sum(r["origin"] == "d1" for r in ids), 0)
    check("CtlAdded", number(values["CtlAdded"]), sum(r["origin"] == "added" for r in ids), 0)
    audit_source_shares(repo, values)


def audit_source_shares(repo: Path, values: dict) -> None:
    """The share of one source in the training sets, which are built locally and not committed."""
    sets = {
        "CtlShareCnkShort": repo / "data/processed/short_subset1.parquet",
        "CtlShareCnkOriginal": repo / "data/processed/subset1.parquet",
    }
    if not all(path.exists() for path in sets.values()):
        skip("source shares of the short set", "training data not in repo (data/processed)")
        return
    try:
        import pyarrow.parquet as pq
    except ImportError:
        skip("source shares of the short set", "pyarrow missing")
        return
    for macro, path in sets.items():
        sources = pq.read_table(path, columns=["source"]).column("source").to_pylist()
        check(macro, number(values[macro]), 100 * sources.count("cn_k12") / len(sources), 0.51)


MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
MODEL_REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"  # as in `eval.extended`
EXTENSION_RUNS = (
    "base-0.5b",
    *(f"{m}-d{d}-t{t}" for m in ("full", "lora") for d in (1, 2, 3) for t in (1, 2)),
)


def question_mean(grades: dict) -> float:
    """Accuracy of one evaluation: the mean over questions of the mean over their samples."""
    per_question: dict[str, list[bool]] = {}
    for (question, _), grade in grades.items():
        per_question.setdefault(question, []).append(grade == "correct")
    return float(np.mean([np.mean(v) for v in per_question.values()]))


def audit_extension(repo: Path, values: dict) -> dict:
    """The 32k continuation, from the raw files: counts, accuracy at both lengths and the responses.

    The continuation is joined with the stored response, decoded and graded again here with
    the grader of the study (the grader itself is not independent). Returns the finished
    responses by (run, question, sample) for the hand check; empty when the raw outputs are
    missing.
    """
    folder = repo / "results/extra/extend/all"
    if not folder.exists():
        skip("32k continuation", "raw data not in repo (results/extra/extend/all)")
        return {}
    try:
        from transformers import AutoTokenizer

        from eval import extend
        from eval.benchmarks import load_questions
        from eval.metrics import has_loop
        from eval.runner import grade_rows
        from eval.verifier import extract_answer
    except ImportError:
        skip("32k continuation", "transformers missing")
        return {}
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=MODEL_REVISION)
    gold = {q.id: q.answer for q in load_questions("math500")}
    check("ExtLimit", number(values["ExtLimit"]), extend.TOTAL_LIMIT, 0)
    finished_responses: dict[tuple[str, str, int], dict] = {}
    per_run: dict[str, dict] = {}
    for run in EXTENSION_RUNS:
        base = repo / "results/runs" / ("base-eval" if run == "base-0.5b" else run)
        raw = {
            (r["question_id"], r["sample_index"]): r
            for r in jsonl(base / f"generations/{run}/math500.raw.jsonl")
        }
        graded_before = {
            (r["question_id"], r["sample_index"]): r["grade"]
            for r in jsonl(base / f"generations/{run}/math500.jsonl")
        }
        extension = {
            (e["question_id"], e["sample_index"]): e
            for e in jsonl(folder / run / "math500.extend.jsonl")
        }
        expected = {
            key
            for key, r in raw.items()
            if r["finish_reason"] == "length" and not has_loop(r["token_ids"])
        }
        check(
            f"32k {run}: continued responses are those cut off and not looping",
            len(extension),
            len(expected),
            0,
        )
        assert set(extension) == expected, (
            f"{run}: the continued responses differ from those cut off"
        )
        rows = []
        for key, e in extension.items():
            ids = [*raw[key]["token_ids"], *e["new_token_ids"]]
            rows.append(
                {
                    "question_id": key[0],
                    "sample_index": key[1],
                    "text": tokenizer.decode(ids, skip_special_tokens=True),
                    "ids": ids,
                    "finish_reason": e["finish_reason"],
                    "join": len(tokenizer.decode(raw[key]["token_ids"], skip_special_tokens=True)),
                }
            )
        after = {
            (r["question_id"], r["sample_index"]): r for r in grade_rows(rows, gold, workers=3)
        }
        found = dict.fromkeys(
            ("continued", "finished", "looping", "unfinished", "correct", "gained", "lost"), 0
        )
        correct32 = dict(graded_before)
        for key, r in after.items():
            found["continued"] += 1
            if r["finish_reason"] == "stop":
                found["finished"] += 1
                found["correct"] += r["grade"] == "correct"
                finished_responses[(run, *key)] = {
                    "text": r["text"],
                    "join": r["join"],
                    "grade": r["grade"],
                    "before": graded_before[key],
                    "answer": extract_answer(r["text"]),
                }
            elif has_loop(r["ids"]):
                found["looping"] += 1
            else:
                found["unfinished"] += 1
            was, now = graded_before[key] == "correct", r["grade"] == "correct"
            found["gained"] += now and not was
            found["lost"] += was and not now
            correct32[key] = r["grade"]
        found["diff"] = 100 * (question_mean(correct32) - question_mean(graded_before))
        per_run[run] = found
    totals = {
        "Base": [per_run["base-0.5b"]],
        "Full": [v for k, v in per_run.items() if k.startswith("full-")],
        "Lora": [v for k, v in per_run.items() if k.startswith("lora-")],
    }
    for method, group in totals.items():
        for name, key in (
            ("Runs", None),
            ("Continued", "continued"),
            ("Finished", "finished"),
            ("Looping", "looping"),
            ("Unfinished", "unfinished"),
        ):
            mine = len(group) if key is None else sum(g[key] for g in group)
            check(f"Ext{method}{name}", number(values[f"Ext{method}{name}"]), mine, 0)
        diffs = [g["diff"] for g in group]
        check(f"Ext{method}Diff", number(values[f"Ext{method}Diff"]), np.mean(diffs), 0.0051)
        check(f"Ext{method}DiffMin", number(values[f"Ext{method}DiffMin"]), min(diffs), 0.0051)
        check(f"Ext{method}DiffMax", number(values[f"Ext{method}DiffMax"]), max(diffs), 0.0051)
    for name, key in (
        ("Continued", "continued"),
        ("Finished", "finished"),
        ("Correct", "correct"),
        ("Gained", "gained"),
        ("Lost", "lost"),
    ):
        check(
            f"ExtAll{name}",
            number(values[f"ExtAll{name}"]),
            sum(g[key] for g in per_run.values()),
            0,
        )
    check("ExtRunsDone", number(values["ExtRunsDone"]), len(per_run), 0)
    # The text says that a further doubling of the budget adds less than the step from 8k to 16k.
    for method, gain in (("Full", "BudgetGainFull"), ("Lora", "BudgetGainLora")):
        check(
            f"32k gain of {method} is below the gain from 8k to 16k",
            1,
            float(number(values[f"Ext{method}Diff"]) < number(values[gain])),
            0,
        )
    return finished_responses


def audit_hand_check(repo: Path, values: dict, finished: dict) -> None:
    """The mechanical columns of the hand check, recomputed from the responses, and its counts."""
    path = repo / "results/analysis/audit_continuation.csv"
    if not finished or not path.exists():
        skip(
            "hand check of the 32k grading",
            "needs the 32k continuation files (raw data not in repo)",
        )
        return
    from eval.benchmarks import load_questions
    from eval.verifier import grade

    gold = {q.id: q.answer for q in load_questions("math500")}
    rows = csv_rows(path)
    flipped = 0
    for row in rows:
        key = (row["run_id"], row["question_id"], int(row["sample_index"]))
        found = finished[key]
        name = f"hand check {key[0]} {key[1]} {key[2]}"
        check(f"{name}: graded", 1, float(found["grade"] == row["graded"]), 0)
        check(f"{name}: gold", 1, float(gold[key[1]] == row["gold"]), 0)
        check(f"{name}: extracted", 1, float((found["answer"] or "") == row["extracted"]), 0)
        in_continuation = (
            found["answer"] is not None and found["text"].rfind("\\boxed") >= found["join"]
        )
        expected = "yes" if in_continuation else ("none" if found["answer"] is None else "no")
        check(
            f"{name}: answer in the continuation",
            1,
            float(expected == row["answer_in_continuation"]),
            0,
        )
        if row["set"] == "correct":
            swapped = (
                grade(row["gold"], "-7919") == "wrong"
                and grade(row["gold"], found["answer"]) == "correct"
            )
        else:
            own = found["answer"] is None or grade(row["gold"], found["answer"]) == "wrong"
            swapped = grade(row["gold"], row["gold"]) == "correct" and own
        flipped += swapped
        check(
            f"{name}: swap flips the grade",
            1,
            float(swapped == (row["swap_flips_grade"] == "yes")),
            0,
        )
    check("AuditSwapN", number(values["AuditSwapN"]), len(rows), 0)
    check("AuditSwapFlipped", number(values["AuditSwapFlipped"]), flipped, 0)
    right = [r for r in rows if r["set"] == "correct"]
    seen = [r for r in rows if r["set"] == "finished"]
    check("AuditCorrectN", number(values["AuditCorrectN"]), len(right), 0)
    check("AuditFinishedN", number(values["AuditFinishedN"]), len(seen), 0)
    check(
        "AuditFromContinuation",
        number(values["AuditFromContinuation"]),
        sum(r["answer_in_continuation"] == "yes" for r in seen),
        0,
    )
    check(
        "AuditNoAnswer", number(values["AuditNoAnswer"]), sum(r["extracted"] == "" for r in seen), 0
    )
    check(
        "AuditCorrectMatch",
        number(values["AuditCorrectMatch"]),
        sum(r["answer_equals_gold"] == "yes" for r in right),
        0,
    )
    check(
        "AuditCorrectConsistent",
        number(values["AuditCorrectConsistent"]),
        sum(r["derivation_consistent"] == "yes" for r in right),
        0,
    )
    check(
        "AuditCorrectFalsePositive",
        number(values["AuditCorrectFalsePositive"]),
        sum(r["answer_equals_gold"] == "no" for r in right),
        0,
    )


def boxed_values(text: str) -> list[str]:
    """Every complete `\\boxed{...}` of a text, without spaces (own brace matching)."""
    found, at = [], 0
    while (at := text.find("\\boxed{", at)) != -1:
        start, depth, i = at + 7, 1, at + 7
        while i < len(text) and depth:
            if text[i] == "\\":
                i += 2
                continue
            depth += {"{": 1, "}": -1}.get(text[i], 0)
            i += 1
        if depth == 0:
            found.append("".join(text[start : i - 1].split()))
        at = start
    return found


def audit_boxed(study: Study, values: dict) -> None:
    """Correct responses of the main evaluation with several different boxed values at the end."""
    runs = ["base-0.5b"] + [
        f"{m}-d{d}-t{t}" for m in ("full", "lora") for d in (1, 2, 3) for t in (1, 2)
    ]
    correct, multi = [], []
    for run in runs:
        rows = [r for r in jsonl(study.paths[(run, 0, "math500")]) if r["grade"] == "correct"]
        tails = [r["text"].rsplit("</think>", 1)[-1] for r in rows]
        correct.append(len(rows))
        multi.append(sum(len(set(boxed_values(t))) > 1 for t in tails))
    check("AuditBoxedRuns", number(values["AuditBoxedRuns"]), len(runs), 0)
    check("AuditBoxedCorrect", number(values["AuditBoxedCorrect"]), sum(correct), 0)
    check("AuditBoxedMulti", number(values["AuditBoxedMulti"]), sum(multi), 0)
    check(
        "AuditBoxedShare", number(values["AuditBoxedShare"]), 100 * sum(multi) / sum(correct), 0.05
    )
    check("AuditBoxedMultiLow", number(values["AuditBoxedMultiLow"]), min(multi), 0)
    check("AuditBoxedMultiHigh", number(values["AuditBoxedMultiHigh"]), max(multi), 0)


def audit_paper_text(repo: Path, values: dict) -> None:
    """The abstract has at most 200 words once its macros are filled in."""
    source = (repo / "paper/main.tex").read_text(encoding="utf-8")
    abstract = source.split(r"\begin{abstract}")[1].split(r"\end{abstract}")[0]
    text = re.sub(r"\\([A-Za-z]+)\{\}", lambda m: values.get(m.group(1), m.group(0)), abstract)
    text = re.sub(r"\\ref\{[^}]*\}", "5", text)
    text = text.replace("~", " ").replace("$-$", "-").replace("\\%", "%").replace("\\_", "_")
    text = text.replace("``", '"').replace("''", '"')
    words = text.split()
    check("abstract has at most 200 words", 1, float(len(words) <= ABSTRACT_WORDS), 0)
    print(f"audit: abstract has {len(words)} words")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path("."))
    args = parser.parse_args(argv)
    repo = args.repo
    paper, runs = repo / "paper/generated", repo / "results/runs"
    if not runs.exists():
        print(
            "audit: raw data not in repo: results/runs is missing. Fetch the generations "
            "first (make reproduce-analysis); nothing was checked."
        )
        return 2
    values = macros(paper)
    study = Study(runs)
    audit_data(repo, values)
    models = audit_models(study, paper)
    audit_effects(study, models, values, paper)
    audit_figures(models, repo)
    audit_validation(runs, values)
    audit_learning(study, models, runs, paper)
    audit_variance(study, models, paper)
    audit_quantization(study, paper, values)
    audit_detail(study, models, repo, values)
    audit_extra(study, models, repo, values)
    audit_noise_sources(study, models, values)
    audit_relative_loss(study, models, values)
    audit_luo(study, models, values, repo)
    audit_control(study, repo, values)
    finished = audit_extension(repo, values)
    audit_hand_check(repo, values, finished)
    audit_boxed(study, values)
    audit_paper_text(repo, values)
    audit_serving(study, paper)
    audit_system(repo / "results", values)
    bad = [r for r in RESULTS if not r.ok]
    print(f"{len(RESULTS)} numbers recomputed, {len(bad)} differ")
    if SKIPPED:
        print(
            f"{len(SKIPPED)} checks skipped, their inputs are not in the repo: "
            + "; ".join(SKIPPED)
        )
    for r in bad:
        print(
            f"  DIFFERS {r.name}: paper {r.paper:g}, recomputed {r.mine:.4g} "
            f"(tolerance {r.tolerance:g})"
        )
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
