"""Preregistered statistics (docs/prereg.md, section 7). Accuracies are fractions."""

import itertools
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy import optimize
from scipy import stats as distributions

from eval.metrics import Row, is_finished, per_question

RESAMPLES = 10_000
SEED = 0
LEVEL = 0.95


@dataclass(frozen=True)
class Interval:
    mean: float
    low: float
    high: float


@dataclass(frozen=True)
class Evaluation:
    """Per-question rates of one model on one benchmark, ordered by question id."""

    questions: tuple[str, ...]
    samples: int
    accuracy: np.ndarray
    unfinished: np.ndarray
    unfinished_wrong: np.ndarray
    mean_tokens: float

    @classmethod
    def from_rows(cls, rows: Sequence[Row], samples: int) -> "Evaluation":
        def column(value) -> tuple[tuple[str, ...], np.ndarray]:
            scores = per_question(rows, samples, value)
            names = tuple(sorted(scores))
            return names, np.array([scores[name] for name in names])

        names, accuracy = column(lambda r: r["grade"] == "correct")
        return cls(
            names,
            samples,
            accuracy,
            column(lambda r: not is_finished(r))[1],
            column(lambda r: not is_finished(r) and r["grade"] != "correct")[1],
            float(np.mean([r["num_tokens"] for r in rows])),
        )


def resample_indices(size: int, resamples: int = RESAMPLES, seed: int = SEED) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, size, (resamples, size))


def percentile_interval(mean: float, draws: np.ndarray) -> Interval:
    tail = (1 - LEVEL) / 2 * 100
    low, high = np.percentile(draws, [tail, 100 - tail])
    return Interval(float(mean), float(low), float(high))


def paired_difference(first: np.ndarray, second: np.ndarray) -> Interval:
    """Question-level paired bootstrap of mean(first - second)."""
    if first.shape != second.shape:
        raise ValueError("paired bootstrap needs the same questions in both models")
    difference = first - second
    draws = difference[resample_indices(len(difference))].mean(axis=1)
    return percentile_interval(difference.mean(), draws)


def check_same_questions(*evaluations: Evaluation) -> None:
    if len({e.questions for e in evaluations}) != 1:
        raise ValueError("models were not evaluated on the same questions")


def t_interval(values: Sequence[float]) -> Interval:
    values = np.asarray(values, dtype=float)
    mean = values.mean()
    half = distributions.t.ppf((1 + LEVEL) / 2, len(values) - 1) * distributions.sem(values)
    return Interval(float(mean), float(mean - half), float(mean + half))


def sampling_variance(evaluation: Evaluation) -> float:
    """Variance of the benchmark accuracy due to sampling k answers per question."""
    p, k = evaluation.accuracy, evaluation.samples
    return float(np.sum(p * (1 - p) / (k - 1)) / len(p) ** 2)


def sigma_ratio(accuracies: Sequence[float], noise: float) -> Interval:
    """sigma_run / sigma_samp with a chi-square interval (sigma_samp taken as known)."""
    values = np.asarray(accuracies, dtype=float)
    ratio = values.std(ddof=1) / np.sqrt(noise)
    df = len(values) - 1
    upper_tail, lower_tail = distributions.chi2.ppf([(1 + LEVEL) / 2, (1 - LEVEL) / 2], df)
    return Interval(
        float(ratio),
        float(ratio * np.sqrt(df / upper_tail)),
        float(ratio * np.sqrt(df / lower_tail)),
    )


def reversal_rate(first: Sequence[float], second: Sequence[float], *, matched: bool) -> float:
    """Share of run pairs whose difference opposes the difference of the group means."""
    direction = np.sign(np.mean(first) - np.mean(second))
    pairs = zip(first, second, strict=True) if matched else itertools.product(first, second)
    return float(np.mean([np.sign(a - b) * direction < 0 for a, b in pairs]))


def moment_components(table: np.ndarray, noise: float) -> dict[str, float]:
    """Crossed random effects (rows: subset, columns: seed), one run per cell."""
    rows, columns = table.shape
    row_means, column_means, grand = table.mean(axis=1), table.mean(axis=0), table.mean()
    residual = table - row_means[:, None] - column_means[None, :] + grand
    ms_rows = columns * np.sum((row_means - grand) ** 2) / (rows - 1)
    ms_columns = rows * np.sum((column_means - grand) ** 2) / (columns - 1)
    ms_error = np.sum(residual**2) / ((rows - 1) * (columns - 1))
    return {
        "subset": float(max(0.0, (ms_rows - ms_error) / columns)),
        "seed": float(max(0.0, (ms_columns - ms_error) / rows)),
        "residual": float(max(0.0, ms_error - noise)),
    }


def reml_components(table: np.ndarray, noise: float) -> dict[str, float]:
    """REML for the same model, with the sampling variance as a known extra term."""
    rows, columns = table.shape
    y = table.ravel()
    n = y.size
    same_row = np.kron(np.eye(rows), np.ones((columns, columns)))
    same_column = np.kron(np.ones((rows, rows)), np.eye(columns))
    ones = np.ones(n)
    # Work in units of the observed variance so the optimizer sees values near one.
    scale = max(float(y.var()), noise, 1e-12)
    centred = (y - y.mean()) / np.sqrt(scale)
    floor = max(noise / scale, 1e-8)

    def negative_log_likelihood(parameters: np.ndarray) -> float:
        subset, seed, residual = parameters
        covariance = subset * same_row + seed * same_column + (residual + floor) * np.eye(n)
        inverse = np.linalg.inv(covariance)
        information = ones @ inverse @ ones
        projection = inverse - np.outer(inverse @ ones, ones @ inverse) / information
        _, log_determinant = np.linalg.slogdet(covariance)
        return 0.5 * (log_determinant + np.log(information) + centred @ projection @ centred)

    best = min(
        (
            optimize.minimize(
                negative_log_likelihood,
                start,
                method="L-BFGS-B",
                bounds=[(0, None)] * 3,
                options={"ftol": 1e-12, "gtol": 1e-8},
            )
            for start in (np.full(3, 0.3), np.array([1.0, 0.05, 0.05]))
        ),
        key=lambda result: result.fun,
    )
    return dict(zip(("subset", "seed", "residual"), map(float, best.x * scale), strict=True))


def bootstrap_components(
    table: np.ndarray,
    noise: float,
    estimator=moment_components,
    *,
    resamples: int = 2000,
    seed: int = SEED,
) -> dict[str, Interval]:
    """Parametric bootstrap intervals around the estimates from `table`."""
    estimate = estimator(table, noise)
    rows, columns = table.shape
    rng = np.random.default_rng(seed)
    draws = {name: np.empty(resamples) for name in estimate}
    for index in range(resamples):
        simulated = (
            table.mean()
            + rng.normal(0, np.sqrt(estimate["subset"]), (rows, 1))
            + rng.normal(0, np.sqrt(estimate["seed"]), (1, columns))
            + rng.normal(0, np.sqrt(estimate["residual"] + noise), (rows, columns))
        )
        for name, value in estimator(simulated, noise).items():
            draws[name][index] = value
    return {name: percentile_interval(estimate[name], values) for name, values in draws.items()}


def nondeterminism_variance(first: float, repeat: float, noise: float) -> float:
    """From one repeated run (df = 1); includes differences between hosts."""
    return max(0.0, (first - repeat) ** 2 / 2 - noise)
