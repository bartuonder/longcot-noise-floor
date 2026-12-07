"""Training loop on a tiny random model: learning, scheduling and exact resume."""

import csv
import json
import subprocess
import sys
import time
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
import yaml
from peft import PeftModel
from transformers import AutoModelForCausalLM, get_cosine_schedule_with_warmup

from src.train.export import export
from src.train.loop import learning_rate
from tests.tiny import tiny_examples, tiny_model

REPO = Path(__file__).resolve().parents[1]
EPOCHS, BATCH, EXAMPLES = 12, 4, 32
TOTAL_STEPS = EPOCHS * EXAMPLES // BATCH


def write_examples(path, examples):
    columns = {
        "input_ids": [e.input_ids.tolist() for e in examples],
        "prompt_length": [e.prompt_length for e in examples],
    }
    pq.write_table(pa.table(columns), path)
    return str(path)


@pytest.fixture(scope="module")
def workspace(tmp_path_factory):
    root = tmp_path_factory.mktemp("train")
    tiny_model().save_pretrained(root / "model")
    write_examples(root / "train.parquet", tiny_examples(EXAMPLES))
    write_examples(root / "validation.parquet", tiny_examples(6, seed=1))
    return root


def command(workspace, method, out, **overrides):
    config = {
        "run_id": "smoke",
        "model": str(workspace / "model"),
        "method": method,
        "train_data": str(workspace / "train.parquet"),
        "validation_data": str(workspace / "validation.parquet"),
        "seed": 1,
        "optim": {"learning_rate": 0.01},
        "lora": {"rank": 4, "alpha": 8},
        "epochs": EPOCHS,
        "batch_size": BATCH,
        "max_length": 32,
        "micro_batch_tokens": 48,
        "loss_chunk_size": 11,
        "attention": "sdpa",
        "checkpoint_minutes": 0,
        "validate_every": 8,
    } | overrides
    path = out.with_suffix(".yaml")
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return [
        sys.executable,
        "-m",
        "src.train.main",
        "--config",
        str(path),
        "--out",
        str(out),
        "--allow-dirty",
        "--allow-unregistered",
    ]


def column(path, name):
    with path.open(encoding="utf-8") as handle:
        return [row[name] for row in csv.DictReader(handle)]


def count_rows(path):
    return len(path.read_text().splitlines()) - 1 if path.exists() else 0


def kill_and_resume(workspace, tmp_path, method, **overrides):
    """Train once without interruption and once killed after a few steps."""
    straight, killed = tmp_path / "straight", tmp_path / "killed"
    subprocess.run(command(workspace, method, straight, **overrides), cwd=REPO, check=True)

    resume = command(workspace, method, killed, **overrides)
    process = subprocess.Popen(resume, cwd=REPO)
    deadline = time.monotonic() + 120
    while count_rows(killed / "metrics.csv") < 5:
        assert process.poll() is None and time.monotonic() < deadline
        time.sleep(0.005)
    process.kill()
    process.wait()
    assert count_rows(killed / "metrics.csv") < TOTAL_STEPS, "run ended before the kill"
    subprocess.run(resume, cwd=REPO, check=True)
    for name in ("metrics.csv", "validation.csv"):
        assert column(killed / name, "step") == column(straight / name, "step")
    return straight, killed


@pytest.mark.parametrize("method", ["full", "lora"])
def test_killed_run_resumes_to_identical_losses(workspace, tmp_path, method):
    straight, killed = kill_and_resume(workspace, tmp_path, method)
    for name in ("metrics.csv", "validation.csv"):
        assert column(killed / name, "loss") == column(straight / name, "loss")
    losses = [float(x) for x in column(straight / "metrics.csv", "loss")]
    assert len(losses) == TOTAL_STEPS and sum(losses[-8:]) < sum(losses[:8])
    meta = json.loads((straight / "meta.json").read_text())
    assert meta["preregistered"] in (True, False) and meta["finished_at"]


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("method", ["full", "lora"])
def test_killed_gpu_run_resumes_to_close_losses(workspace, tmp_path, method):
    """GPU kernels are not deterministic: 1% tolerance instead of bit equality."""
    straight, killed = kill_and_resume(workspace, tmp_path, method, attention="flash_attention_2")
    for name in ("metrics.csv", "validation.csv"):
        expected = [float(x) for x in column(straight / name, "loss")]
        actual = [float(x) for x in column(killed / name, "loss")]
        worst = max(abs(a - e) / abs(e) for a, e in zip(actual, expected, strict=True))
        print(f"{method} {name}: largest relative difference {worst:.2e}")
        assert worst < 0.01


def test_early_stop_keeps_the_full_schedule(workspace, tmp_path):
    out = tmp_path / "pilot"
    subprocess.run(command(workspace, "lora", out, stop_after_steps=10), cwd=REPO, check=True)
    rates = [float(x) for x in column(out / "metrics.csv", "learning_rate")]
    expected = [
        learning_rate(s, base=0.01, warmup_steps=5, total_steps=TOTAL_STEPS) for s in range(10)
    ]
    assert rates == pytest.approx(expected)


def test_schedule_matches_transformers():
    parameter = torch.nn.Parameter(torch.zeros(1))
    optimizer = torch.optim.SGD([parameter], lr=5e-5)
    scheduler = get_cosine_schedule_with_warmup(optimizer, 20, 400)
    for step in range(400):
        ours = learning_rate(step, base=5e-5, warmup_steps=20, total_steps=400)
        assert ours == pytest.approx(optimizer.param_groups[0]["lr"], abs=1e-12)
        optimizer.step()
        scheduler.step()


@pytest.mark.parametrize("method", ["full", "lora"])
def test_export_serves_the_trained_model(workspace, tmp_path, method):
    run = tmp_path / "run"
    subprocess.run(command(workspace, method, run, stop_after_steps=10), cwd=REPO, check=True)
    export(run, tmp_path / "model", with_tokenizer=False)
    base = AutoModelForCausalLM.from_pretrained(workspace / "model", torch_dtype=torch.float32)
    ids = torch.as_tensor(tiny_examples(1, seed=3)[0].input_ids, dtype=torch.long)[None]
    with torch.no_grad():
        before = base(ids).logits
        if method == "lora":
            trained = PeftModel.from_pretrained(base, run / "final")(ids).logits
        else:
            trained = AutoModelForCausalLM.from_pretrained(run / "final")(ids).logits.float()
        served = AutoModelForCausalLM.from_pretrained(tmp_path / "model", torch_dtype="auto")
        assert next(served.parameters()).dtype == torch.bfloat16
        after = served.float()(ids).logits
    assert torch.allclose(after, trained, atol=0.05)
    assert not torch.allclose(after, before, atol=0.05)
