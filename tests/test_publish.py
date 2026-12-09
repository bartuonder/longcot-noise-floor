"""Staging, cards and the guarded upload, on synthetic runs."""

import json
import shutil
from pathlib import Path

import pytest

from scripts import publish
from scripts.make_jobs import run_matrix
from scripts.report import analyze
from tests.test_report import write_evaluation

REPO = Path(__file__).resolve().parents[1]


def write_run(root: Path, run) -> None:
    train = root / run.run_id / "train"
    (train / "final").mkdir(parents=True)
    (train / "metrics.csv").write_text(
        "step,loss,seconds,tokens,peak_memory_gib\n0,1.0,1.0,100,4.0\n"
    )
    (train / "validation.csv").write_text("step,loss\n1,0.9\n")
    config = {
        "model_revision": "rev",
        "optim": {"learning_rate": 5e-5},
        "lora": {"rank": 64, "alpha": 128},
        "epochs": 4,
        "batch_size": 8,
        "max_length": 16384,
        "seed": run.seed,
    }
    meta = {
        "git": {"commit": "abc"},
        "config": config,
        "argv": ["/workspace/secret-path"],
        "hardware": {"gpus": ["Test GPU"], "pod_id": "p", "host": "machine-name"},
    }
    (train / "meta.json").write_text(json.dumps(meta))
    weights = train / "final" if run.method == "lora" else root / run.run_id / "model"
    weights.mkdir(exist_ok=True)
    (weights / "model.safetensors").write_bytes(b"\x00" * 16)
    (weights / "config.json").write_text("{}")
    write_evaluation(
        root / run.run_id / "generations", run.run_id, 0.2, 0.1, benchmarks=["math500"]
    )


@pytest.fixture(scope="module")
def project(tmp_path_factory):
    root = tmp_path_factory.mktemp("publish")
    runs, results = root / "runs", root / "results"
    for name in ("base-0.5b", "base-1.5b"):
        write_evaluation(runs / "base-eval" / "generations", name, 0.3, 0.0, benchmarks=["math500"])
    for run in run_matrix():
        write_run(runs, run)
    analyze.analyze(runs, results / "analysis")
    shutil.copytree(REPO / "results" / "data", results / "data")
    return root


def arguments(project, *extra):
    return [
        "--runs",
        str(project / "runs"),
        "--results",
        str(project / "results"),
        "--staging",
        str(project / "staging"),
        *extra,
    ]


class Api:
    def __init__(self):
        self.calls = []

    def __getattr__(self, name):
        return lambda *args, **kwargs: self.calls.append((name, args, kwargs))


def test_dry_run_stages_every_model_and_the_dataset(project, capsys):
    api = Api()
    publish.main(arguments(project), api=api)
    assert not api.calls
    assert "dry run" in capsys.readouterr().out
    folders = sorted(p.name for p in (project / "staging").iterdir())
    assert len(folders) == 16
    assert "longcot-qwen2.5-1.5b-lora-d1-t1" in folders
    card = (project / "staging" / "longcot-qwen2.5-0.5b-full-d1-t1" / "README.md").read_text(
        encoding="utf-8"
    )
    assert "base_model: Qwen/Qwen2.5-0.5B-Instruct" in card
    assert card.startswith("---") and "| math500 | 4 |" in card
    assert "not intended for use beyond studying it" in card and "lowered this model's" in card
    assert "Learning rate 5e-5," in card and "paper source:" in card and "report" not in card
    assert (
        'AutoModelForCausalLM.from_pretrained("Bartu0nder/longcot-qwen2.5-0.5b-full-d1-t1"' in card
    )
    lora = (project / "staging" / "longcot-qwen2.5-0.5b-lora-d1-t1" / "README.md").read_text(
        encoding="utf-8"
    )
    assert 'revision="rev"' in lora or '"Qwen/Qwen2.5-0.5B-Instruct", "rev"' in lora
    assert "PeftModel.from_pretrained(model" in lora
    assert "at most 16,384 new tokens" in card and "did not finish within that limit" in card
    dataset = project / "staging" / "longcot-noise-floor-generations"
    staged = [p.relative_to(dataset).as_posix() for p in dataset.rglob("*") if p.is_file()]
    assert "runs/full-d1-t1/generations/full-d1-t1/math500.jsonl" in staged
    assert "runs/full-d1-t1/train/validation.csv" in staged
    everything = "".join(p.read_text(encoding="utf-8") for p in dataset.rglob("meta.json"))
    assert "secret-path" not in everything and "machine-name" not in everything


def test_upload_needs_a_phrase_list_and_stays_private(project, tmp_path):
    with pytest.raises(SystemExit, match="--phrases"):
        publish.main(arguments(project, "--confirm"), api=Api())
    phrases = tmp_path / "phrases.txt"
    phrases.write_text("no such phrase anywhere\n")
    api = Api()
    publish.main(arguments(project, "--confirm", "--phrases", str(phrases)), api=api)
    names = [name for name, _, _ in api.calls]
    assert names.count("upload_folder") == 16
    assert "update_repo_settings" not in names
    assert all(kwargs["private"] for name, _, kwargs in api.calls if name == "create_repo")


def test_a_forbidden_phrase_or_credential_blocks_the_upload(project, tmp_path):
    phrases = tmp_path / "phrases.txt"
    phrases.write_text("research output\n")
    api = Api()
    with pytest.raises(SystemExit, match="forbidden phrase"):
        publish.main(arguments(project, "--confirm", "--phrases", str(phrases)), api=api)
    assert not api.calls
    (tmp_path / "leak").mkdir()
    (tmp_path / "leak" / "notes.txt").write_text("token hf_" + "a" * 34)
    assert publish.scan(tmp_path / "leak", []) == ["notes.txt: looks like a credential"]


def test_cards_only_replaces_the_readme_of_every_repository(project, tmp_path):
    phrases = tmp_path / "phrases.txt"
    phrases.write_text("no such phrase anywhere\n")
    api = Api()
    publish.main(
        arguments(project, "--confirm", "--cards-only", "--phrases", str(phrases)), api=api
    )
    assert [name for name, _, _ in api.calls] == ["upload_file"] * 16
    assert all(kwargs["path_in_repo"] == "README.md" for _, _, kwargs in api.calls)


def test_the_opening_claim_is_refused_without_a_measured_loss():
    row = {"model_id": "m", "eval_seed": "0", "benchmark": "math500", "delta_high": "0.01"}
    with pytest.raises(SystemExit, match="not below"):
        publish.intro([row], "m")
    assert publish.intro([row | {"delta_high": "-0.02"}], "m").startswith("Research output")


def test_rates_are_written_as_powers_of_ten():
    assert publish.rate(2e-4) == "2e-4" and publish.rate(5e-5) == "5e-5"
