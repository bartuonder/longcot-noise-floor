import pytest

from src.data.contamination import find_matches
from src.data.encode import encode_example
from src.data.prepare import build_splits, write_split
from src.data.select import draw, eligible_traces, group_problems, normalize
from src.train.data import load_examples, shifted_labels

GOOD = "<think>a</think> done"


def row(problem="p", uuid="u", traces=(GOOD,), correct=None, complete=None, finish=None):
    return {
        "uuid": uuid,
        "source": "s",
        "problem": problem,
        "generations": list(traces),
        "correctness_math_verify": correct or [True] * len(traces),
        "is_reasoning_complete": complete or [True] * len(traces),
        "finish_reasons": finish,
    }


@pytest.mark.parametrize(
    ("changes", "kept"),
    [
        ({}, True),
        ({"finish": ["stop"]}, True),
        ({"finish": ["length"]}, False),
        ({"correct": [False]}, False),
        ({"complete": [False]}, False),
        ({"traces": ["<think>never closed"]}, False),
        ({"traces": ["<think></think></think>"]}, False),
    ],
)
def test_eligibility_rule(changes, kept):
    assert bool(eligible_traces(row(**changes))) == kept


def test_rows_with_the_same_problem_are_merged_independently_of_order():
    rows = [
        row("Find  $x$.", uuid="b", traces=["<think>2</think>"]),
        row("find x .", uuid="a", traces=["<think>1</think>"]),
        row("other", uuid="c", correct=[False]),
    ]
    assert normalize(rows[0]["problem"]) == normalize(rows[1]["problem"])
    (problem,) = group_problems(rows)
    assert (problem.uuid, len(problem.traces)) == ("a", 2)
    assert group_problems(rows[::-1]) == [problem]


def test_trace_draw_is_deterministic():
    assert {draw("k", 1, 4) for _ in range(5)} == {draw("k", 1, 4)}
    assert {draw(str(i), 1, 4) for i in range(200)} == {0, 1, 2, 3}


BENCH = [
    "A farmer has twelve cows and buys seven more cows at the market. How many now?",
    "Compute 17 times 23.",
]


@pytest.mark.parametrize(
    ("problem", "rule"),
    [
        (BENCH[0].upper(), "exact"),
        (BENCH[0] + " Explain.", "ngram"),
        ("Compute 17 times 24.", "ratio"),
        ("What is the area of a circle of radius three?", None),
    ],
)
def test_contamination_rules(problem, rule):
    assert find_matches([problem], BENCH).get(0) == rule


class Tokenizer:
    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        return [1, 2, 3]

    def encode(self, text, add_special_tokens):
        assert not add_special_tokens
        return [ord(c) for c in text]

    def convert_tokens_to_ids(self, token):
        assert token == "<|im_end|>"
        return 999


def test_targets_are_the_trace_and_the_end_of_turn():
    input_ids, prompt_length = encode_example(Tokenizer(), "p", "ab")
    assert (input_ids, prompt_length) == ([1, 2, 3, 97, 98, 999], 3)


def encode(problem, trace):
    return encode_example(Tokenizer(), problem, trace)


def problems(count):
    rows = [row(f"problem {i}", uuid=f"{i:03d}") for i in range(count)]
    rows[0]["generations"] = ["<think>" + "x" * 500 + "</think>"]
    return group_problems(rows)


def test_splits_are_disjoint_deterministic_and_length_filtered():
    sizes = {"validation": 3, "subset1": 5, "subset2": 5}
    splits, counts = build_splits(problems(20), encode, sizes=sizes, max_length=100)
    assert {name: len(rows) for name, rows in splits.items()} == sizes
    keys = [r["key"] for rows in splits.values() for r in rows]
    assert len(set(keys)) == 13
    assert build_splits(problems(20), encode, sizes=sizes, max_length=100) == (splits, counts)
    assert all(len(r["input_ids"]) <= 100 for rows in splits.values() for r in rows)
    everything, counts = build_splits(problems(20), encode, sizes={"all": 19}, max_length=100)
    assert counts["too_long"] == 1


def test_too_few_problems_is_an_error():
    with pytest.raises(ValueError):
        build_splits(problems(4), encode, sizes={"a": 10}, max_length=100)


def test_written_split_loads_for_training(tmp_path):
    splits, _ = build_splits(problems(8), encode, sizes={"a": 4}, max_length=100)
    info = write_split("a", splits["a"], tmp_path / "data", tmp_path / "manifest")
    examples = load_examples(tmp_path / "data" / "a.parquet")
    assert len(examples) == 4 == info["examples"]
    assert shifted_labels(examples[0]).max() == 999
    assert len((tmp_path / "manifest" / "a.ids.csv").read_text().splitlines()) == 5
