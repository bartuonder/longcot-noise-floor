import json
import subprocess

from src.common.meta import finish_meta, git_state, start_meta


def git(repo, *args):
    identity = ["-c", "user.name=t", "-c", "user.email=t@example.com"]
    subprocess.run(["git", *identity, *args], cwd=repo, check=True, capture_output=True)


def test_git_state_reports_commit_and_dirty_flag(tmp_path):
    git(tmp_path, "init", "-q")
    (tmp_path / "a").write_text("1")
    git(tmp_path, "add", "a")
    git(tmp_path, "commit", "-q", "-m", "a")
    clean = git_state(tmp_path)
    assert len(clean["commit"]) == 40 and clean["dirty"] is False
    (tmp_path / "a").write_text("2")
    assert git_state(tmp_path)["dirty"] is True


def test_git_state_outside_a_repository(tmp_path, monkeypatch):
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))
    assert git_state(tmp_path) == {"commit": None, "dirty": None}


def test_meta_records_start_and_finish(tmp_path, monkeypatch):
    monkeypatch.setenv("RUNPOD_API_KEY", "secret-value")
    path = tmp_path / "meta.json"
    start_meta(path, repo=tmp_path, config_hash="c", seeds={"train": 1}, data_hashes={"s1": "d"})
    assert json.loads(path.read_text())["finished_at"] is None
    finish_meta(path)
    record = json.loads(path.read_text())
    assert record["finished_at"] >= record["started_at"]
    assert record["seeds"] == {"train": 1}
    assert any(p.startswith("torch==") for p in record["packages"])
    assert "secret-value" not in path.read_text()
