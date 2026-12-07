"""End to end evaluation with the stub generator."""

import csv

from eval.benchmarks import Question
from eval.generate import Completion, StubGenerator
from eval.main import evaluate


class Tokenizer:
    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        return [len(messages[0]["content"])]


def reply(request):
    answer = "7" if request.sample_index % 2 == 0 else "8"
    return Completion([1, 2, 151645], rf"\boxed{{{answer}}}", "stop")


def test_pipeline_writes_graded_rows_and_a_summary(tmp_path):
    questions = {"amc23": [Question(f"q{i}", "p", "7") for i in range(3)]}
    run = {"model_id": "stub", "out_dir": tmp_path}
    (summary,) = evaluate(StubGenerator(reply), Tokenizer(), questions, **run)
    assert summary["accuracy"] == 0.5 and summary["questions"] == 3
    folder = tmp_path / "stub"
    assert len((folder / "amc23.jsonl").read_text().splitlines()) == 24

    evaluate(StubGenerator(reply), Tokenizer(), questions, **run)
    with (folder / "summary.csv").open() as handle:
        assert [row["accuracy"] for row in csv.DictReader(handle)] == ["0.5"]
    with (folder / "timing.csv").open() as handle:
        assert [row["new_samples"] for row in csv.DictReader(handle)] == ["24", "0"]
