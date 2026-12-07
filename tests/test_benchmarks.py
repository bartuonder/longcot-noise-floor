import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from eval.benchmarks import BENCHMARKS, load_questions


def write_parquet(path, rows):
    pq.write_table(pa.Table.from_pylist(rows), path)
    return path


def test_sample_counts_match_the_preregistration():
    assert {n: b.samples for n, b in BENCHMARKS.items()} == {"math500": 4, "amc23": 8, "aime24": 8}


def test_math500_rows(tmp_path):
    path = tmp_path / "test.jsonl"
    rows = [{"unique_id": f"q{i}", "problem": "p", "answer": r"\frac12"} for i in range(500)]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    assert load_questions("math500", path)[0].answer == r"\frac12"


def test_amc23_float_answers_become_integers(tmp_path):
    rows = [{"id": i, "question": "p", "answer": 27.0} for i in range(40)]
    question = load_questions("amc23", write_parquet(tmp_path / "a.parquet", rows))[0]
    assert (question.id, question.answer) == ("amc23-0", "27")


def test_aime24_answers_are_unboxed(tmp_path):
    rows = [{"id": i, "problem": "p", "solution": r"\boxed{204}"} for i in range(30)]
    question = load_questions("aime24", write_parquet(tmp_path / "a.parquet", rows))[0]
    assert question.answer == "204"


def test_wrong_size_is_rejected(tmp_path):
    rows = [{"id": i, "question": "p", "answer": 1.0} for i in range(39)]
    with pytest.raises(ValueError):
        load_questions("amc23", write_parquet(tmp_path / "a.parquet", rows))
