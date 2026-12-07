"""Preregistered decision rules (docs/prereg.md, section 8)."""

import itertools
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from eval import stats
from eval.stats import Evaluation, Interval

SMALLEST_EFFECT = 0.02
Runs = Mapping[tuple[int, int], Evaluation]  # (subset, training seed) -> evaluation


def rq1(base: Evaluation, full: Runs) -> dict[str, Any]:
    """Does long-CoT SFT push the model below base?"""
    counted = {}
    for key, run in full.items():
        stats.check_same_questions(base, run)
        delta = stats.paired_difference(run.accuracy, base.accuracy)
        unfinished = stats.paired_difference(run.unfinished, base.unfinished)
        counted[key] = delta.high < 0 and run.mean_tokens > base.mean_tokens and unfinished.low > 0
    total = sum(counted.values())
    verdict = "supported" if total >= 5 else "partly" if total >= 3 else "not supported"
    return {"verdict": verdict, "runs_counted": total, "per_run": counted}


def _accuracies(runs: Runs, keys: Sequence[tuple[int, int]]) -> list[float]:
    return [float(runs[key].accuracy.mean()) for key in keys]


def rq2(
    base: Evaluation, full: Runs, lora: Runs, replicates: Sequence[Sequence[float]]
) -> dict[str, Any]:
    """Is run-to-run variation above sampling noise, and can one run reverse a result?

    `replicates` are the accuracies of repeated evaluations, one list per model.
    """
    keys = sorted(full)
    if sorted(lora) != keys:
        raise ValueError("Full and LoRA runs must cover the same subsets and seeds")
    groups = {"full": full, "lora": lora}
    values = {name: _accuracies(runs, keys) for name, runs in groups.items()}
    ratios: dict[str, Interval] = {}
    noises: dict[str, stats.Noise] = {}
    reversals = {
        "lora_vs_full_matched": stats.reversal_rate(values["lora"], values["full"], matched=True),
        "lora_vs_full_all": stats.reversal_rate(values["lora"], values["full"], matched=False),
    }
    base_accuracy = float(base.accuracy.mean())
    for name, runs in groups.items():
        analytic = float(np.mean([stats.sampling_variance(runs[k]) for k in keys]))
        noise = noises[name] = stats.evaluation_noise(analytic, replicates)
        ratios[name] = stats.sigma_ratio(values[name], noise.variance, noise.df)
        reversals[f"{name}_vs_base"] = stats.reversal_rate(
            values[name], [base_accuracy], matched=False
        )
        for a, b in itertools.combinations(sorted({subset for subset, _ in keys}), 2):
            first = _accuracies(runs, [k for k in keys if k[0] == a])
            second = _accuracies(runs, [k for k in keys if k[0] == b])
            reversals[f"{name}_subset{a}_vs_subset{b}"] = stats.reversal_rate(
                first, second, matched=False
            )
    noisy = any(ratio.low > 1 for ratio in ratios.values())
    reversed_somewhere = any(rate > 0 for rate in reversals.values())
    verdict = (
        "supported"
        if noisy and reversed_somewhere
        else "partly"
        if noisy or reversed_somewhere
        else "not supported"
    )
    return {
        "verdict": verdict,
        "sigma_ratio": ratios,
        "noise": noises,
        "reversal_rates": reversals,
    }


def rq3(full: Runs, lora: Runs) -> dict[str, Any]:
    """Does LoRA degrade less than Full? Pairs matched on subset and seed."""
    keys = sorted(full)
    differences = np.subtract(_accuracies(lora, keys), _accuracies(full, keys))
    interval = stats.t_interval(differences)
    supported = interval.mean >= SMALLEST_EFFECT and interval.low > 0
    return {"verdict": "supported" if supported else "not supported", "difference": interval}


def rq4(base: Evaluation, full: Runs) -> dict[str, Any]:
    """Share of the accuracy loss explained by responses that did not finish."""
    base_accuracy = float(base.accuracy.mean())
    entering = {
        key: run
        for key, run in full.items()
        if float(run.accuracy.mean()) - base_accuracy <= -SMALLEST_EFFECT + 1e-12
    }
    if not entering:
        return {"verdict": "not evaluated", "share": None, "per_run": {}}
    stats.check_same_questions(base, *entering.values())
    # Per question, averaged over the entering runs: loss L and extra unfinished U.
    loss = base.accuracy - np.mean([r.accuracy for r in entering.values()], axis=0)
    extra = np.mean([r.unfinished_wrong for r in entering.values()], axis=0) - base.unfinished_wrong
    indices = stats.resample_indices(len(loss))
    draws = extra[indices].mean(axis=1) / loss[indices].mean(axis=1)
    share = stats.percentile_interval(extra.mean() / loss.mean(), draws)
    verdict = (
        "truncation-dominated"
        if share.low >= 0.5
        else "reasoning-dominated"
        if share.high < 0.5
        else "mixed"
    )
    per_run = {
        key: float(
            (run.unfinished_wrong.mean() - base.unfinished_wrong.mean())
            / (base_accuracy - run.accuracy.mean())
        )
        for key, run in entering.items()
    }
    return {"verdict": verdict, "share": share, "per_run": per_run}


def rq5_terciles(bf16: Evaluation, quantized: Evaluation, lengths: np.ndarray) -> dict[str, Any]:
    """Does quantization hurt long answers more? `lengths` are bf16 tokens per question."""
    stats.check_same_questions(bf16, quantized)
    delta = quantized.accuracy - bf16.accuracy
    order = np.argsort(lengths, kind="stable")
    third = len(order) // 3
    short, long = delta[order[:third]], delta[order[-third:]]
    # The terciles are fixed, so questions are resampled within each of them.
    draws = long[stats.resample_indices(third)].mean(axis=1) - short[
        stats.resample_indices(third, seed=stats.SEED + 1)
    ].mean(axis=1)
    difference = stats.percentile_interval(float(long.mean() - short.mean()), draws)
    return {
        "verdict": "supported" if difference.high < 0 else "not supported",
        "long_minus_short": difference,
        "delta": stats.paired_difference(quantized.accuracy, bf16.accuracy),
    }


def rq6(
    base_large: Evaluation,
    lora_large: Evaluation,
    base_small: Evaluation,
    lora_small: Evaluation,
    lora_runs_small: Runs,
) -> dict[str, Any]:
    """Exploratory, one run: does the effect appear at 1.5B and is it smaller?"""
    stats.check_same_questions(base_large, lora_large)
    stats.check_same_questions(base_small, lora_small)
    large = stats.paired_difference(lora_large.accuracy, base_large.accuracy)
    small = stats.paired_difference(lora_small.accuracy, base_small.accuracy)
    spread = float(np.std([r.accuracy.mean() for r in lora_runs_small.values()], ddof=1))
    return {
        "appears": large.high < 0,
        "smaller": abs(large.mean) < abs(small.mean) and abs(small.mean) - abs(large.mean) > spread,
        "delta_large": large,
        "delta_small": small,
        "sigma_run_lora": spread,
    }
