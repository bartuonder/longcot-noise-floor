"""Supervisor, pod removal, ledger and launch planning, without any paid call."""

import io
import json
import subprocess
import sys
import urllib.error
from datetime import timedelta

import pytest

from scripts.check_data import mismatches
from scripts.checksums import verify_manifest, write_manifest
from scripts.jobs import WATCHDOG_FACTOR, Job, Stage
from scripts.make_jobs import base_eval_job, write_job
from scripts.pod.supervisor import fill, supervise
from scripts.pod.terminate import terminate_self
from scripts.runpod import launch as launcher
from scripts.runpod.api import RunPod, RunPodError
from scripts.runpod.ledger import BUDGET_USD, Entry, Ledger, utc_now
from src.common.config import load_config
from src.common.files import sha256_file


def python(code):
    return [sys.executable, "-c", code]


def job(*stages, **fields):
    values = {"run_id": "r", "purpose": "p", "gpu_type": "G", "estimated_hours": 2.0}
    return Job(stages=list(stages), **(values | fields))


def run(tmp_path, *stages):
    waits = []
    done = supervise(
        job(*stages),
        tmp_path / "out",
        repo=tmp_path,
        values={"out": str(tmp_path / "out")},
        poll_seconds=0.05,
        sleep=waits.append,
    )
    return done, waits, json.loads((tmp_path / "out" / "state.json").read_text())


# Fails the first time, succeeds afterwards.
FLAKY = (
    "import pathlib,sys; p=pathlib.Path(r'{out}')/'seen'; "
    "first=not p.exists(); p.touch(); sys.exit(1 if first else 0)"
)


def test_crash_is_restarted_and_finished_stages_are_not_repeated(tmp_path):
    stages = [Stage(name="a", command=python(FLAKY))]
    done, waits, state = run(tmp_path, *stages)
    assert done and waits == [30] and state["done"] == ["a"]
    assert (tmp_path / "out" / "DONE").exists()


def test_diverged_run_is_not_restarted(tmp_path):
    done, waits, state = run(tmp_path, Stage(name="a", command=python("raise SystemExit(3)")))
    assert not done and waits == [] and state["restarts"] == []
    assert (tmp_path / "out" / "FAILED").read_text() == "a: 3\n"


def test_restarts_are_limited_and_back_off(tmp_path):
    done, waits, _ = run(tmp_path, Stage(name="a", command=python("raise SystemExit(1)")))
    assert not done and waits == [30, 120, 480]


def test_stalled_stage_is_killed(tmp_path):
    stage = Stage(name="a", command=python("import time; time.sleep(60)"), stall_minutes=0.005)
    done, _, state = run(tmp_path, stage)
    assert not done and {r["reason"] for r in state["restarts"]} == {"stalled"}


def test_fill_only_replaces_known_placeholders():
    assert fill(["{out}/x", "\\boxed{}"], {"out": "/o"}) == ["/o/x", "\\boxed{}"]


class Result:
    def __init__(self, returncode):
        self.returncode = returncode


def test_pod_removal_falls_back_to_the_second_command():
    calls = []

    def fake(command, **_):
        calls.append(command[1])
        return Result(0 if command[1] == "remove" else 1)

    assert terminate_self(environment={"RUNPOD_POD_ID": "x"}, run=fake)
    assert calls == ["pod", "remove"]


class Response(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False


def test_api_requests_and_errors():
    seen = []

    def opener(request, timeout):
        seen.append((request.method, request.full_url))
        if request.method == "DELETE":
            raise urllib.error.HTTPError(request.full_url, 404, "gone", {}, io.BytesIO(b"{}"))
        if request.method == "POST":
            body = io.BytesIO(b'{"title": "no capacity", "detail": "got hf_secret_123"}')
            raise urllib.error.HTTPError(request.full_url, 409, "conflict", {}, body)
        return Response(b'{"pods": [{"id": "a"}]}')

    api = RunPod("key", opener=opener)
    assert api.list_pods() == [{"id": "a"}]
    api.terminate_pod("a")
    with pytest.raises(RunPodError, match="no capacity") as error:
        api.create_pod({"env": {"HF_TOKEN": "hf_secret_123"}})
    assert "got <redacted>" in str(error.value)
    assert seen[1] == ("DELETE", "https://api.runpod.io/v2/pods/a")


def entry(pod_id, price, hours_ago, max_hours=2.0):
    started = (utc_now() - timedelta(hours=hours_ago)).isoformat(timespec="seconds")
    return Entry(pod_id, "r: p", "G", price, max_hours, started)


def test_ledger_round_trip_and_budget(tmp_path):
    path = tmp_path / "ledger.csv"
    ledger = Ledger(path)
    ledger.add(entry("a", 1.0, 1.0))
    assert ledger.spent() == pytest.approx(1.0, abs=0.01)
    assert ledger.committed() == pytest.approx(2.0, abs=0.01)
    ledger.check_budget(1.0, BUDGET_USD - 3)
    with pytest.raises(SystemExit):
        ledger.check_budget(1.0, BUDGET_USD - 1)
    ledger.close("a")
    again = Ledger(path)
    assert again.open_entries() == []
    assert again.committed() == pytest.approx(1.0, abs=0.01)


def test_pod_spec_has_the_removal_timer_and_hides_secrets():
    spec = launcher.pod_spec(
        job(),
        public_key="ssh-ed25519 A",
        volume_id="v",
        data_center="D",
        environment={"HF_TOKEN": "hf_secret"},
    )
    assert spec["cmd"][0].startswith(f"( sleep {round(2 * WATCHDOG_FACTOR * 3600)}; ")
    assert "runpodctl pod delete" in spec["cmd"][0] and spec["cmd"][0].endswith("exec /start.sh")
    assert spec["mounts"]["network"][0] == {"volumeId": "v", "path": "/workspace"}
    assert "hf_secret" not in json.dumps(launcher.redacted(spec))


def test_launch_without_confirm_calls_nothing(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(launcher, "LEDGER", tmp_path / "ledger.csv")
    monkeypatch.setattr(RunPod, "from_env", lambda: pytest.fail("dry run used the API"))
    path = write_job(job(Stage(name="a", command=["true"])), tmp_path)
    launcher.main([str(path), "--price", "0.5", "--ssh-key", str(tmp_path / "key")])
    assert "nothing was created" in capsys.readouterr().out


def test_failed_start_removes_the_pod(tmp_path, monkeypatch):
    removed = []

    class Api:
        def create_pod(self, spec):
            return {"id": "p1", "cost": 0.5}

        def terminate_pod(self, pod_id):
            removed.append(pod_id)

    monkeypatch.setattr(launcher, "wait_for_ssh", lambda *a, **k: (_ for _ in ()).throw(OSError()))
    ledger = Ledger(tmp_path / "ledger.csv")
    with pytest.raises(OSError):
        launcher.launch(
            job(),
            tmp_path / "j.yaml",
            api=Api(),
            ledger=ledger,
            spec={},
            key=tmp_path,
            price_per_hour=0.5,
            repo=tmp_path,
        )
    assert removed == ["p1"] and ledger.open_entries() == []


def test_generated_job_file_loads(tmp_path):
    original = base_eval_job("NVIDIA RTX A6000", 0.75)
    loaded = load_config(write_job(original, tmp_path), Job)
    assert loaded == original and loaded.max_hours == pytest.approx(0.75 * WATCHDOG_FACTOR)


def test_manifest_detects_changes(tmp_path):
    (tmp_path / "a.txt").write_text("1")
    (tmp_path / "logs").mkdir()
    (tmp_path / "logs" / "x.log").write_text("1")
    write_manifest(tmp_path)
    (tmp_path / "logs" / "x.log").write_text("2")
    assert verify_manifest(tmp_path) == []
    (tmp_path / "a.txt").write_text("2")
    assert verify_manifest(tmp_path) == ["a.txt"]


def test_data_check(tmp_path):
    (tmp_path / "a.parquet").write_bytes(b"x")
    summary = {"splits": {"a": {"parquet_sha256": sha256_file(tmp_path / "a.parquet")}}}
    summary["splits"]["b"] = {"parquet_sha256": "0"}
    (tmp_path / "s.json").write_text(json.dumps(summary))
    assert mismatches(tmp_path, tmp_path / "s.json") == ["b"]


def test_only_the_ledger_may_differ_at_launch(tmp_path):
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    (tmp_path / "results").mkdir()
    (tmp_path / "results" / "cost_ledger.csv").write_text("x")
    assert launcher.uncommitted(tmp_path) == ""
    (tmp_path / "code.py").write_text("x")
    assert "code.py" in launcher.uncommitted(tmp_path)
