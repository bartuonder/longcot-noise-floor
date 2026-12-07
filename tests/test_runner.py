import pytest

from eval.benchmarks import Question
from eval.generate import Completion, StubGenerator
from eval.runner import build_requests, derive_seed, generate_to_jsonl, read_rows, write_graded
from src.data.template import USER_SUFFIX, encode_prompt, user_messages

QUESTIONS = [Question("a", "1+1?", "2"), Question("b", "half?", r"\frac{1}{2}")]


def requests():
    return build_requests(
        QUESTIONS,
        lambda problem: [ord(c) for c in problem],
        model_id="m",
        benchmark="toy",
        samples=3,
        base_seed=0,
    )


def reply(request):
    texts = {
        0: r"<think>...</think> \boxed{2}",
        1: r"<think>...</think> \boxed{0.5}",
        2: r"<think> still thinking \boxed{2}",
    }
    finish = "length" if request.sample_index == 2 else "stop"
    return Completion([1, 2, 3], texts[request.sample_index], finish)


class FailingAfter(StubGenerator):
    def __init__(self, count):
        super().__init__(reply)
        self.count = count

    def generate(self, items):
        yield from super().generate(items[: self.count])
        raise KeyboardInterrupt


def test_seeds_are_deterministic_and_distinct():
    seeds = {r.seed for r in requests()}
    assert len(seeds) == 6 and all(0 <= s < 2**31 for s in seeds)
    assert [r.seed for r in requests()] == [r.seed for r in requests()]
    assert derive_seed("m", "toy", "a", 0, 0) != derive_seed("m", "toy", "a", 0, 1)


def test_interrupted_generation_resumes_without_repeats(tmp_path):
    path = tmp_path / "toy.raw.jsonl"
    with pytest.raises(KeyboardInterrupt):
        generate_to_jsonl(FailingAfter(4), requests(), path)
    with path.open("ab") as handle:
        handle.write(b'{"question_id": "b", "sample')
    assert generate_to_jsonl(StubGenerator(reply), requests(), path) == 2
    keys = [(r["question_id"], r["sample_index"]) for r in read_rows(path)]
    assert sorted(keys) == [(q, i) for q in "ab" for i in range(3)]
    assert generate_to_jsonl(StubGenerator(reply), requests(), path) == 0


def test_graded_file_applies_the_extraction_rule(tmp_path):
    raw, out = tmp_path / "toy.raw.jsonl", tmp_path / "toy.jsonl"
    generate_to_jsonl(StubGenerator(reply), requests(), raw)
    graded = write_graded(raw, out, QUESTIONS)
    assert read_rows(out) == graded
    grades = {(r["question_id"], r["sample_index"]): r["grade"] for r in graded}
    assert grades[("a", 0)] == "correct" and grades[("b", 0)] == "wrong"
    assert grades[("a", 1)] == "wrong" and grades[("b", 1)] == "correct"
    assert grades[("a", 2)] == "no_answer"
    assert next(r for r in graded if r["sample_index"] == 2)["lenient_grade"] == "correct"


def test_prompt_uses_the_preregistered_suffix():
    class Tokenizer:
        def apply_chat_template(self, messages, tokenize, add_generation_prompt):
            assert tokenize and add_generation_prompt
            return messages

    assert encode_prompt(Tokenizer(), "p") == user_messages("p")
    assert user_messages("p")[0]["content"] == "p" + USER_SUFFIX
    assert USER_SUFFIX.endswith(r"within \boxed{}.")
