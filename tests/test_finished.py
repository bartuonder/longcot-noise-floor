"""Accuracy among the responses that finish."""

import numpy as np

from eval import finished


def row(question, finish, grade):
    return {"question_id": question, "finish_reason": finish, "grade": grade}


def test_counts_only_finished_samples():
    rows = [
        row("a", "stop", "correct"),
        row("a", "length", "correct"),
        row("a", "stop", "wrong"),
        row("b", "length", "wrong"),
    ]
    made_finished, made_correct = finished.counts(rows, ["a", "b"])
    assert made_finished.tolist() == [2, 0]
    assert made_correct.tolist() == [1, 0]
    assert finished.pooled_accuracy((made_finished, made_correct)) == 0.5
    assert finished.finished_share((made_finished, made_correct), samples=3) == 2 / 6


def test_paired_difference_uses_questions_finished_in_both():
    base = (np.array([2.0, 2.0, 2.0, 0.0]), np.array([2.0, 2.0, 2.0, 0.0]))
    run = (np.array([2.0, 2.0, 0.0, 2.0]), np.array([1.0, 1.0, 0.0, 2.0]))
    interval, questions = finished.paired_difference(base, [run])
    # Only the first two questions enter: 0.5 against 1.0 on each.
    assert questions == 2
    assert abs(interval.mean + 0.5) < 1e-12
    assert interval.low <= interval.mean <= interval.high


def test_paired_difference_averages_the_runs():
    base = (np.full(50, 2.0), np.full(50, 2.0))
    first = (np.full(50, 2.0), np.full(50, 1.0))
    second = (np.full(50, 2.0), np.full(50, 0.0))
    interval, _ = finished.paired_difference(base, [first, second])
    assert abs(interval.mean + 0.75) < 1e-12
