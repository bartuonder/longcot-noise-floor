"""Accuracy among the responses that finish (post-hoc, descriptive).

A response finishes if it ends with its end token. The accuracy among finished responses
is a conditional rate: trained models finish fewer responses, so the finished ones are a
different subset of the questions and answers. The paired comparison therefore uses, for
every question, the accuracy over its finished samples, and only the questions for which
both models have at least one finished sample.
"""

from collections.abc import Sequence

import numpy as np

from eval import stats
from eval.metrics import Row, is_finished

Counts = tuple[np.ndarray, np.ndarray]  # finished samples and correct finished samples


def counts(rows: Sequence[Row], questions: Sequence[str]) -> Counts:
    """Per question, in the order of `questions`."""
    position = {question: i for i, question in enumerate(questions)}
    finished = np.zeros(len(questions))
    correct = np.zeros(len(questions))
    for row in rows:
        if is_finished(row):
            i = position[row["question_id"]]
            finished[i] += 1
            correct[i] += row["grade"] == "correct"
    return finished, correct


def pooled_accuracy(model: Counts) -> float:
    """Correct finished samples over finished samples, all questions pooled."""
    return float(model[1].sum() / model[0].sum())


def finished_share(model: Counts, samples: int) -> float:
    return float(model[0].sum() / (len(model[0]) * samples))


def paired_difference(base: Counts, runs: Sequence[Counts]) -> tuple[stats.Interval, float]:
    """Mean over `runs` of the per-question difference in finished accuracy, and its interval.

    For each run the mean is taken over the questions with a finished sample in both the base
    and the run. The bootstrap resamples questions, the same ones for every run; a resample
    takes the mean over the valid questions among the drawn ones. The second value is the mean
    number of questions that enter.
    """
    base_finished, base_correct = base
    differences, valid = [], []
    for finished, correct in runs:
        both = (finished > 0) & (base_finished > 0)
        difference = np.zeros(len(finished))
        difference[both] = correct[both] / finished[both] - base_correct[both] / base_finished[both]
        differences.append(difference)
        valid.append(both.astype(float))
    index = stats.resample_indices(len(base_finished))
    with np.errstate(divide="ignore", invalid="ignore"):
        draws = np.mean(
            [
                d[index].sum(axis=1) / v[index].sum(axis=1)
                for d, v in zip(differences, valid, strict=True)
            ],
            axis=0,
        )
    point = float(np.mean([d.sum() / v.sum() for d, v in zip(differences, valid, strict=True)]))
    draws = draws[np.isfinite(draws)]  # a resample without a valid question has no mean
    return stats.percentile_interval(point, draws), float(np.mean([v.sum() for v in valid]))
