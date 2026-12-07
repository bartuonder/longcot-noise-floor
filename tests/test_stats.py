"""Statistics and decision rules on synthetic data with known answers."""

import numpy as np
import pytest

from eval import decisions, stats
from eval.stats import Evaluation

TRUE = {"subset": 4e-4, "seed": 2e-4, "residual": 1e-4}
NOISE = 5e-5


def table(rng, rows, columns):
    return (
        0.3
        + rng.normal(0, np.sqrt(TRUE["subset"]), (rows, 1))
        + rng.normal(0, np.sqrt(TRUE["seed"]), (1, columns))
        + rng.normal(0, np.sqrt(TRUE["residual"] + NOISE), (rows, columns))
    )


@pytest.mark.parametrize("estimator", [stats.moment_components, stats.reml_components])
def test_known_variance_components_are_recovered(estimator):
    rng = np.random.default_rng(1)
    estimates = [estimator(table(rng, 12, 10), NOISE) for _ in range(80)]
    for name, value in TRUE.items():
        assert np.mean([e[name] for e in estimates]) == pytest.approx(value, rel=0.15), name


def test_reml_matches_moments_when_all_are_positive():
    rng = np.random.default_rng(2)
    checked = 0
    for _ in range(40):
        data = table(rng, 3, 2)
        moments = stats.moment_components(data, NOISE)
        if min(moments.values()) > 2e-5:
            reml = stats.reml_components(data, NOISE)
            for name in moments:
                assert reml[name] == pytest.approx(moments[name], rel=0.02, abs=2e-6)
            checked += 1
    assert checked >= 3


def test_bootstrap_intervals_cover_the_estimates():
    data = table(np.random.default_rng(3), 3, 2)
    intervals = stats.bootstrap_components(data, NOISE, resamples=300)
    assert set(intervals) == set(TRUE)
    assert all(i.low <= i.high and i.low >= 0 for i in intervals.values())


def test_nondeterminism_is_net_of_sampling_noise():
    assert stats.nondeterminism_variance(0.30, 0.34, 1e-4) == pytest.approx(7e-4)
    assert stats.nondeterminism_variance(0.30, 0.301, 1e-4) == 0


def evaluation(accuracy, unfinished=0.0, tokens=900.0, samples=4):
    accuracy = np.asarray(accuracy, dtype=float)
    unfinished = np.broadcast_to(np.asarray(unfinished, dtype=float), accuracy.shape)
    names = tuple(f"q{i:04d}" for i in range(len(accuracy)))
    return Evaluation(names, samples, accuracy, unfinished, unfinished, tokens)


def model(rate, unfinished=0.0, tokens=900.0, seed=0, size=500):
    """Questions share one difficulty draw, so models are correlated like real ones."""
    difficulty = np.random.default_rng(99).random(size)
    # Each question's success chance is near 0 or 1; four samples are drawn from it.
    chance = 1 / (1 + np.exp((difficulty - rate) / 0.03))
    correct = np.random.default_rng(seed).binomial(4, chance) / 4
    return evaluation(correct, unfinished, tokens)


def test_from_rows_orders_questions_and_counts_truncation():
    rows = [
        {"question_id": q, "sample_index": i, "grade": g, "finish_reason": f, "num_tokens": 10}
        for q, answers in {
            "b": [("correct", "stop"), ("wrong", "length")],
            "a": [("correct", "length"), ("correct", "stop")],
        }.items()
        for i, (g, f) in enumerate(answers)
    ]
    result = Evaluation.from_rows(rows, 2)
    assert result.questions == ("a", "b") and result.accuracy.tolist() == [1.0, 0.5]
    assert result.unfinished.tolist() == [0.5, 0.5]
    assert result.unfinished_wrong.tolist() == [0.0, 0.5]


def test_sampling_variance_and_sigma_ratio():
    assert stats.sampling_variance(evaluation([0.5] * 100)) == pytest.approx(0.25 / 3 / 100)
    ratio = stats.sigma_ratio([0.30, 0.34, 0.32, 0.28, 0.36, 0.32], 1e-4)
    assert ratio.low < ratio.mean < ratio.high and ratio.low > 1


def test_noise_is_the_larger_of_analytic_and_measured():
    groups = [[0.30, 0.32, 0.28, 0.34], [0.20, 0.21, 0.19]]
    noise = stats.evaluation_noise(1e-5, groups)
    pooled = (np.var(groups[0]) * 4 + np.var(groups[1]) * 3) / 5
    assert noise.variance == noise.measured == pytest.approx(pooled) and noise.df == 5
    assert stats.evaluation_noise(1e-2, groups) == stats.Noise(
        1e-2, 1e-2, pytest.approx(pooled), None
    )
    assert stats.evaluation_noise(1e-5, [[0.3]]) == stats.Noise(1e-5, 1e-5, None, None)


def test_an_estimated_noise_widens_the_ratio_interval():
    accuracies = [0.30, 0.34, 0.32, 0.28, 0.36, 0.32]
    known, estimated = stats.sigma_ratio(accuracies, 1e-4), stats.sigma_ratio(accuracies, 1e-4, 6)
    assert estimated.mean == known.mean
    assert estimated.low < known.low and estimated.high > known.high
    # F(0.975; 5, 6) = 5.99 (standard tables).
    assert estimated.low == pytest.approx(known.mean / np.sqrt(5.99), rel=1e-3)


def test_exchange_test_finds_a_shifted_evaluation():
    rng = np.random.default_rng(1)
    correct = (rng.random((300, 4, 4)) < 0.3).astype(float)
    assert stats.exchange_test(correct, resamples=500) > 0.05
    correct[:, 2] = rng.random((300, 4)) < 0.45
    assert stats.exchange_test(correct, resamples=500) < 0.01


def test_reversal_rate():
    assert stats.reversal_rate([3, 3], [2, 4], matched=True) == 0.0
    assert stats.reversal_rate([3, 5], [4, 1], matched=True) == 0.5
    assert stats.reversal_rate([3, 5], [4, 1], matched=False) == 0.25


def runs(rate, unfinished=0.0, tokens=9000.0):
    return {
        (subset, seed): model(rate, unfinished, tokens, seed=10 * subset + seed)
        for subset in (1, 2, 3)
        for seed in (1, 2)
    }


def test_clear_degradation_is_supported_and_truncation_dominated():
    base, full = model(0.32), runs(0.15, unfinished=0.15)
    assert decisions.rq1(base, full)["verdict"] == "supported"
    result = decisions.rq4(base, full)
    assert result["verdict"] == "truncation-dominated" and len(result["per_run"]) == 6
    assert decisions.rq4(base, runs(0.15, unfinished=0.01))["verdict"] == "reasoning-dominated"
    assert decisions.rq4(base, runs(0.32))["verdict"] == "not evaluated"
    assert decisions.rq1(base, runs(0.32))["verdict"] == "not supported"


def test_lora_comparison_and_run_variation():
    base, full, lora = model(0.32), runs(0.15), runs(0.25)
    assert decisions.rq3(full, lora)["verdict"] == "supported"
    assert decisions.rq3(full, full)["verdict"] == "not supported"
    result = decisions.rq2(base, full, lora, [[0.30, 0.32, 0.29, 0.33]])
    assert result["reversal_rates"]["lora_vs_full_all"] == 0
    assert result["verdict"] in ("supported", "partly", "not supported")


def test_scale_check():
    small_runs = runs(0.2)
    result = decisions.rq6(model(0.55), model(0.45), model(0.32), small_runs[(1, 1)], small_runs)
    assert result["appears"] and result["smaller"]
