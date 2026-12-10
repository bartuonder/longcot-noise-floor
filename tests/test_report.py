"""The analysis and report pipeline on synthetic run outputs."""

import json
import re
import shutil
from pathlib import Path

import numpy as np
import pytest

from eval import decisions
from eval.benchmarks import BENCHMARKS
from eval.stats import Evaluation
from scripts.make_jobs import run_matrix
from scripts.report import analyze, figures, tex
from scripts.report.runs import find_evaluations
from scripts.tables import read_csv

REPO = Path(__file__).resolve().parents[1]


def write_evaluation(folder, model_id, accuracy, unfinished, *, seed=0, benchmarks=BENCHMARKS):
    target = folder / model_id
    target.mkdir(parents=True)
    (target / "meta.json").write_text(json.dumps({"seeds": {"eval_base": seed}}))
    rng = np.random.default_rng(abs(hash((model_id, seed))) % 2**32)
    difficulty = np.random.default_rng(5).random(500)
    for name in benchmarks:
        rows = []
        for question in range(BENCHMARKS[name].size):
            chance = 1 / (1 + np.exp((difficulty[question] - accuracy) / 0.05))
            for sample in range(BENCHMARKS[name].samples):
                done = rng.random() >= unfinished
                correct = done and rng.random() < chance
                length = int(200 + 3000 * difficulty[question] + (0 if done else 12000))
                rows.append(
                    {
                        "question_id": f"{name}-{question:03d}",
                        "sample_index": sample,
                        "finish_reason": "stop" if done else "length",
                        "num_tokens": length,
                        "token_ids": list(range(16)),
                        "grade": "correct" if correct else "wrong",
                        "lenient_grade": "correct" if correct else "wrong",
                    }
                )
        lines = "".join(json.dumps(row) + "\n" for row in rows)
        (target / f"{name}.jsonl").write_text(lines)


def write_training(run_dir, loss):
    train = run_dir / "train"
    train.mkdir(parents=True)
    steps = "".join(f"{s},0,{loss},1e-05,1.0,1000,900,0.5,4.0,16384\n" for s in range(20))
    header = "step,epoch,loss,learning_rate,grad_norm,tokens,target_tokens,seconds,"
    (train / "metrics.csv").write_text(header + "peak_memory_gib,micro_batch_tokens\n" + steps)
    (train / "validation.csv").write_text(f"step,loss\n10,{loss + 0.1}\n20,{loss}\n")
    meta = {"git": {"commit": "abc"}, "hardware": {"gpus": ["Test GPU"], "pod_id": "p"}}
    (train / "meta.json").write_text(json.dumps(meta))


@pytest.fixture(scope="module")
def study(tmp_path_factory):
    root = tmp_path_factory.mktemp("runs")
    main = root / "base-eval" / "generations"
    write_evaluation(main, "base-0.5b", 0.32, 0.04)
    write_evaluation(main, "base-1.5b", 0.55, 0.02)
    for seed in (1, 2, 3):
        folder = root / "base-eval" / f"replicate-{seed}"
        write_evaluation(folder, "base-0.5b", 0.32, 0.04, seed=seed, benchmarks=["math500"])
    for run in run_matrix():
        accuracy = {"full": 0.16, "lora": 0.26}[run.method] + 0.01 * run.subset
        if run.base == "base-1.5b":
            accuracy = 0.45
        folder = root / run.run_id / "generations"
        write_evaluation(folder, run.run_id, accuracy, 0.3 if run.method == "full" else 0.1)
        write_training(root / run.run_id, 0.7)
        for seed in run.replicates:
            replicate = root / run.run_id / f"replicate-{seed}"
            write_evaluation(
                replicate, run.run_id, accuracy, 0.3, seed=seed, benchmarks=["math500"]
            )
    return root


@pytest.fixture(scope="module")
def report(study, tmp_path_factory):
    out = tmp_path_factory.mktemp("report")
    analyze.analyze(study, out / "analysis")
    figures.draw(out / "analysis", study, out / "generated")
    values = tex.build(out / "analysis", REPO / "results", REPO / "docs", out / "generated")
    return out, values


def test_every_preregistered_question_gets_a_verdict(report):
    out, _ = report
    verdicts = {r["rq"]: r["verdict"] for r in read_csv(out / "analysis" / "verdicts.csv")}
    assert verdicts["rq1"] == "supported"
    assert verdicts["rq3"] == "supported"
    assert verdicts["rq4"] in ("truncation-dominated", "reasoning-dominated", "mixed")
    assert set(verdicts) == {"rq1", "rq2", "rq3", "rq4", "rq5a", "rq6"}
    components = {r["component"] for r in read_csv(out / "analysis" / "variance.csv")}
    assert components == {"subset", "seed", "residual", "nondeterminism"}
    noise = read_csv(out / "analysis" / "noise.csv")
    assert all(float(r["used_sd"]) >= float(r["analytic_sd"]) for r in noise)


def test_figures_tables_and_every_macro_are_produced(report):
    out, values = report
    made = {p.name for p in (out / "generated").iterdir()}
    assert {"delta.pdf", "budget.pdf", "outcomes.pdf", "training.pdf"} <= made
    assert {"numbers.tex", "table_runs.tex", "deviations.tex", "system_throughput.tex"} <= made
    # The synthetic study has no quantization runs and none of the post-hoc controls, so only
    # their macros stay open.
    open_names = [name for name, value in values.items() if value == tex.MISSING]
    post_hoc = ("Quant", "Nll", "KvCal", "GpuQuant", "Ctl", "Ext", "Audit")
    assert not [name for name in open_names if not name.startswith(post_hoc)]
    assert all(re.fullmatch(r"[A-Za-z]+", name) for name in values)


def test_the_paper_only_uses_generated_numbers(report):
    _, values = report
    source = (REPO / "paper" / "main.tex").read_text(encoding="utf-8")
    body = source.split(r"\begin{document}")[1]
    macros = set(re.findall(r"\\([A-Z][A-Za-z]+)", body)) - {"IfFileExists"}
    assert macros <= set(values), macros - set(values)
    assert tex.used_macros(body) == macros
    for name in ("0.5B", "1.5B", "Qwen2.5", "OpenR1-Math-220k", "MATH-500", "AMC23", "AIME24"):
        body = body.replace(name, "")
    # Citation keys carry a year; fp32 and bf16 are type names.
    body = re.sub(r"\\cite\{[^}]*\}|fp32|bf16", "", body)
    body = re.sub(r"\\url\{[^}]*\}", "", body)
    assert not re.findall(r"\d+\.\d+|\d{2,}", body)


def test_incomplete_outputs_are_refused_unless_partial(study, tmp_path):
    only_base = tmp_path / "runs"
    write_evaluation(only_base / "base-eval" / "generations", "base-0.5b", 0.3, 0.0)
    with pytest.raises(SystemExit, match="missing evaluations"):
        analyze.analyze(only_base, tmp_path / "a")
    assert analyze.analyze(only_base, tmp_path / "a", partial=True) == []
    values = tex.build(tmp_path / "a", REPO / "results", REPO / "docs", tmp_path / "g")
    assert values["VerdictOne"] == tex.MISSING and values["BaseAccuracy"] != tex.MISSING
    assert len(find_evaluations(only_base)) == 3


def test_quantization_that_hurts_long_answers_is_detected():
    lengths = np.arange(300, dtype=float)
    names = tuple(f"q{i:03d}" for i in range(300))
    ones, zeros = np.ones(300), np.zeros(300)
    reference = Evaluation(names, 8, ones, zeros, zeros, 100.0)
    worse = Evaluation(names, 8, np.where(lengths >= 200, 0.8, 1.0), zeros, zeros, 100.0)
    result = decisions.rq5_terciles(reference, worse, lengths)
    assert result["verdict"] == "supported"
    assert result["long_minus_short"].mean == pytest.approx(-0.2)
    assert decisions.rq5_terciles(reference, reference, lengths)["verdict"] == "not supported"


def test_training_metadata_at_evaluation_depth_is_not_an_evaluation(tmp_path):
    sweep = tmp_path / "bench" / "sweep" / "full-40k"
    sweep.mkdir(parents=True)
    (sweep / "meta.json").write_text('{"seeds": {"train": 1}}', encoding="utf-8")
    assert find_evaluations(tmp_path) == {}


def test_every_run_is_reported_with_how_much_it_learned(report):
    out, _ = report
    rows = read_csv(out / "analysis" / "learning.csv")
    assert {r["run_id"] for r in rows} == {run.run_id for run in run_matrix()}
    for row in rows:
        shift = float(row["mean_tokens"]) - float(row["base_mean_tokens"])
        assert float(row["length_shift"]) == pytest.approx(shift)
        assert row["base"] == ("base-1.5b" if "1.5b" in row["run_id"] else "base-0.5b")
    table = (out / "generated" / "table_learning.tex").read_text(encoding="utf-8")
    assert table.count(" \\\\\n") == len(rows) + 1


def test_quantization_variants_are_tabulated_with_their_nll(study, tmp_path):
    root = tmp_path / "runs"
    shutil.copytree(study, root)
    folder = root / "quant-base" / "generations"
    for model_id, accuracy in (("base-0.5b.bf16", 0.32), ("base-0.5b.fp8", 0.30)):
        write_evaluation(folder, model_id, accuracy, 0.04, benchmarks=["math500"])
        (folder / model_id / "nll.csv").write_text(
            f"model_id,position_from,tokens,mean_nll\n{model_id},0,10,0.5\n{model_id},1024,5,0.4\n"
        )
    analyze.analyze(root, tmp_path / "analysis")
    row = read_csv(tmp_path / "analysis" / "quantization_accuracy.csv")[0]
    assert (row["model_id"], row["scheme"]) == ("base-0.5b", "fp8")
    assert 0 <= float(row["bf16_long"]) <= 1 and 0 <= float(row["bf16_short"]) <= 1
    tex.build(tmp_path / "analysis", REPO / "results", REPO / "docs", tmp_path / "generated")
    nll = (tmp_path / "generated" / "table_nll.tex").read_text(encoding="utf-8")
    assert r"Variant & 0 & 1k \\" in nll
    assert nll.count("0.500 & 0.400") == 2
    table = tmp_path / "generated" / "table_quantization_accuracy.tex"
    assert "fp8" in table.read_text(encoding="utf-8")


def test_the_rules_table_has_a_real_minus_sign(report):
    out, _ = report
    body = (out / "generated" / "table_rules.tex").read_text(encoding="utf-8")
    assert "$-$2 points" in body and " -2 points" not in body
