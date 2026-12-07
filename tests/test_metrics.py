import pytest

from eval.metrics import category, has_loop, per_question, summarize


def unique(count, start=10_000):
    return list(range(start, start + count))


@pytest.mark.parametrize("block", [8, 37, 200])
def test_four_repeats_are_a_loop(block):
    assert has_loop(unique(500) + unique(block, 0) * 4)


@pytest.mark.parametrize("block", [8, 37, 200])
def test_just_under_four_repeats_is_not_a_loop(block):
    tokens = unique(block, 0) * 4
    assert not has_loop(unique(500) + tokens[:-1])


def test_loop_inside_the_window_counts_even_if_not_at_the_end():
    assert has_loop(unique(8, 0) * 4 + unique(100))


def test_loop_before_the_window_is_ignored():
    assert not has_loop(unique(8, 0) * 4 + unique(1024))


def test_too_long_a_block_is_not_a_loop():
    assert not has_loop(unique(201, 0) * 4)


def test_short_and_varied_sequences():
    assert not has_loop([])
    assert not has_loop(unique(2000))


def row(question, index, *, grade="correct", finish="stop", tokens=100, lenient=None):
    return {
        "question_id": question,
        "sample_index": index,
        "grade": grade,
        "lenient_grade": lenient or grade,
        "finish_reason": finish,
        "num_tokens": tokens,
        "token_ids": unique(min(tokens, 50)),
    }


ROWS = [
    row("a", 0, tokens=500),
    row("a", 1, tokens=3000),
    row("b", 0, grade="wrong", tokens=2000),
    row("b", 1, grade="no_answer", finish="length", tokens=16384, lenient="correct"),
]


def test_summary_values():
    summary = summarize(ROWS, samples=2)
    assert summary["accuracy"] == 0.5
    assert summary["accuracy_lenient"] == 0.75
    assert summary["unfinished_rate"] == 0.25
    assert summary["unfinished_wrong_rate"] == 0.25
    assert summary["accuracy_at_1024"] == 0.25
    assert summary["accuracy_at_4096"] == 0.5
    assert summary["tokens_per_correct"] == (500 + 3000 + 2000 + 16384) / 2
    assert summary["unfinished_not_looping"] == 0.25
    assert summary["grade_no_answer"] == 1


def test_unfinished_category_does_not_depend_on_the_grade():
    assert category(row("a", 0, finish="length")) == "unfinished_not_looping"
    assert category(row("a", 0, grade="no_answer")) == "finished_wrong"


def test_missing_or_duplicate_samples_are_errors():
    with pytest.raises(ValueError):
        per_question(ROWS[:3], 2, lambda r: 1)
    with pytest.raises(ValueError):
        per_question(ROWS + ROWS[:1], 2, lambda r: 1)
