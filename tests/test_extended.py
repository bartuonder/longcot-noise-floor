"""Accuracy at 16k and 32k tokens from continued responses."""

from eval.extended import merge, summarize, unchanged_rows_keep_their_grade


class Decoder:
    def decode(self, ids, skip_special_tokens=True):
        return " ".join(str(i) for i in ids)


def raw(question: str, grade: str, finish: str, tokens: list[int]) -> dict:
    return {
        "question_id": question,
        "sample_index": 0,
        "finish_reason": finish,
        "token_ids": tokens,
        "num_tokens": len(tokens),
        "text": "old",
        "grade": grade,
    }


def test_merge_extends_only_the_continued_responses():
    rows = [raw("a", "wrong", "length", [1, 2]), raw("b", "correct", "stop", [3])]
    extension = [
        {
            "question_id": "a",
            "sample_index": 0,
            "finish_reason": "stop",
            "new_token_ids": [9, 8],
        }
    ]
    merged = merge(rows, extension, Decoder())
    assert merged[0]["token_ids"] == [1, 2, 9, 8] and merged[0]["finish_reason"] == "stop"
    assert merged[0]["num_tokens"] == 4 and merged[0]["extended"]
    assert merged[1] == rows[1] | {"extended": False}


def test_summary_counts_the_outcomes_of_the_continuation():
    loop = [7, 5, 6, 1, 2, 3, 4, 9] * 200
    before = [
        raw("a", "wrong", "length", [1] * 3),
        raw("b", "wrong", "length", [2] * 3),
        raw("c", "wrong", "length", [3] * 3),
        raw("d", "correct", "stop", [4]),
    ]
    after = [
        raw("a", "correct", "stop", [1] * 5) | {"extended": True},
        raw("b", "wrong", "length", loop) | {"extended": True},
        raw("c", "wrong", "length", list(range(2000))) | {"extended": True},
        raw("d", "correct", "stop", [4]) | {"extended": False},
    ]
    assert unchanged_rows_keep_their_grade(before, after)
    result = summarize(before, after, "x")
    assert result["continued"] == 3 and result["continued_finished"] == 1
    assert result["continued_looping"] == 1 and result["continued_unfinished"] == 1
    assert result["accuracy_16k"] == 0.25 and result["accuracy_32k"] == 0.5
    assert result["finished_16k"] == 1 and result["finished_32k"] == 2
    assert result["continued_correct"] == 1  # finished and correct after the continuation
    assert result["continued_gained"] == 1 and result["continued_lost"] == 0


def test_the_cut_off_share_prints_as_the_unfinished_rate_does():
    from eval.short_control import arm_summary
    from scripts.report import tex

    stop = {"finish_reason": "stop", "grade": "correct", "num_tokens": 1}
    length = {"finish_reason": "length", "grade": "wrong", "num_tokens": 1}
    made = arm_summary([[stop] * 1905 + [length] * 95])
    assert tex.points(str(made["cut_off_share"])) == tex.points(str(95 / 2000)) == "4.8"


def test_decision_rule_of_the_short_control():
    from eval.short_control import RUN_SD, decide, difference

    def interval(low, high):
        return {"low": low, "high": high}

    assert decide(interval(-0.01, 0.02), interval(0.03, 0.06)) == "traces_and_style"
    assert decide(interval(-0.08, -0.03), interval(-0.02, 0.01)) == "general_sft"
    assert decide(interval(-0.08, -0.03), interval(0.03, 0.06)) == "mixed"
    assert decide(interval(-0.03, 0.01), interval(-0.01, 0.05)) == "undecided"
    assert decide(interval(-0.08, -0.03), interval(0.00, 0.05)) == "undecided"
    import numpy as np

    first = np.full(500, 0.5)
    result = difference(first, first, [2, 1])
    assert result["mean"] == 0.0
    assert abs(result["se"] - RUN_SD * 1.5**0.5) < 1e-9
