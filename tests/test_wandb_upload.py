import json
import sys

import pytest

from scripts import wandb_upload


def make_run(root, name, finished="2026-01-01T00:00:00+00:00"):
    folder = root / name / "train"
    folder.mkdir(parents=True)
    (folder / "metrics.csv").write_text("step,loss,tokens\n0,2.0,10\n1,1.5,12\n")
    (folder / "validation.csv").write_text("step,loss\n1,1.7\n2,1.6\n")
    meta = {
        "config": {"run_id": name, "method": "lora"},
        "git": {"commit": "abc", "dirty": False},
        "hardware": {"host": "h", "pod_id": "p", "torch": "2", "gpus": ["G"]},
        "argv": ["x"],
        "packages": ["y"],
        "finished_at": finished,
    }
    (folder / "meta.json").write_text(json.dumps(meta))
    return root / name


def test_history_joins_training_and_validation_by_step(tmp_path):
    points = wandb_upload.history(make_run(tmp_path, "a"))
    assert list(points) == [0, 1, 2]
    assert points[1] == {"train/loss": 1.5, "train/tokens": 12.0, "validation/loss": 1.7}
    assert points[2] == {"validation/loss": 1.6}


def test_only_finished_runs_and_no_machine_details(tmp_path):
    make_run(tmp_path, "done")
    make_run(tmp_path, "running", finished=None)
    folders = wandb_upload.finished_runs(tmp_path)
    assert [f.name for f in folders] == ["done"]
    config = wandb_upload.run_config(wandb_upload.run_meta(folders[0]))
    assert config["commit"] == "abc" and config["pod_id"] == "p"
    assert not {"host", "argv", "packages"} & set(config)


def test_a_missing_project_is_created_private():
    state = {"access": None}
    wandb_upload.ensure_private(lambda: state["access"], lambda: state.update(access="PRIVATE"))
    assert state["access"] == "PRIVATE"


@pytest.mark.parametrize("access", ["USER_READ", "ENTITY_READ", None])
def test_nothing_is_sent_to_a_project_that_is_not_private(access):
    with pytest.raises(SystemExit):
        wandb_upload.ensure_private(lambda: access, lambda: None)


def test_the_default_is_a_dry_run(tmp_path, capsys, monkeypatch):
    make_run(tmp_path, "a")
    monkeypatch.setitem(sys.modules, "wandb", None)  # importing it would fail
    wandb_upload.main(["--root", str(tmp_path)])
    assert "dry run: 1 runs" in capsys.readouterr().out
