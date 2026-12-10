"""Private upload with verification, and what may happen to a pod without it."""

import json
from dataclasses import dataclass

import pytest

from scripts import storage
from scripts.checksums import write_manifest
from scripts.jobs import Job
from scripts.pod import supervisor
from scripts.pod.leave import VERIFIED_MARKER, snapshot_logs, upload_until_verified
from scripts.pod.terminate import stop_self
from scripts.runpod import orchestrate
from scripts.runpod.launch import start_script
from scripts.runpod.ledger import Ledger, utc_now
from src.common.files import sha256_file


@dataclass
class Lfs:
    sha256: str


@dataclass
class Remote:
    path: str
    size: int
    blob_id: str = ""
    lfs: Lfs | None = None


class Hub:
    """In-memory stand-in for the parts of HfApi we use."""

    def __init__(self, private=True, corrupt=()):
        self.private, self.corrupt, self.files = private, corrupt, {}

    def create_repo(self, repo_id, private, exist_ok):
        assert private and exist_ok

    def repo_info(self, repo_id):
        return self

    def create_commit(self, repo_id, operations, commit_message):
        for operation in operations:
            path = storage.Path(operation.path_or_fileobj)
            large = path.suffix in (".pt", ".safetensors")
            info = Remote(operation.path_in_repo, path.stat().st_size)
            if large:
                info.lfs = Lfs(sha256_file(path))
            else:
                info.blob_id = storage.git_blob_id(path)
            if path.name in self.corrupt:
                info.size += 1
            self.files[operation.path_in_repo] = info

    def get_paths_info(self, repo_id, paths):
        return [self.files[p] for p in paths if p in self.files]


def run_directory(tmp_path):
    run = tmp_path / "volume" / "runs" / "r"
    for name in (
        "DONE",
        "gpu_log.csv",
        "telemetry.csv",
        "full/checkpoints/step-0000010.pt",
        "full/checkpoints/step-0000020.pt",
        "full/checkpoints/step-0000030.pt.tmp",
        "full/final/model.safetensors",
        "full/final/config.json",
        "lora/final/adapter_model.safetensors",
    ):
        (run / name).parent.mkdir(parents=True, exist_ok=True)
        (run / name).write_text(name)
    return run


def test_only_the_newest_checkpoint_and_no_live_files_are_uploaded(tmp_path):
    run = run_directory(tmp_path)
    hub = Hub()
    assert storage.upload_run(hub, run, "r", "u/repo") == 5
    assert sorted(hub.files) == [
        "r/DONE",
        "r/full/checkpoints/step-0000020.pt",
        "r/full/final/config.json",
        "r/lora/final/adapter_model.safetensors",
        "r/telemetry.csv",
    ]
    assert storage.markers(hub, "r", "u/repo") == ["DONE"]


def test_public_repository_is_refused(tmp_path):
    hub = Hub(private=False)
    with pytest.raises(storage.VerificationError, match="not private"):
        storage.upload_run(hub, run_directory(tmp_path), "r", "u/repo")
    assert hub.files == {}


def test_a_corrupted_file_fails_verification(tmp_path):
    hub = Hub(corrupt=("step-0000020.pt",))
    with pytest.raises(storage.VerificationError, match="differ"):
        storage.upload_run(hub, run_directory(tmp_path), "r", "u/repo")


def test_upload_is_retried_until_it_is_verified():
    attempts, waits = [], []

    def upload():
        attempts.append(1)
        if len(attempts) < 3:
            raise storage.VerificationError("no")
        return 7

    assert upload_until_verified(upload, sleep=waits.append) == 7
    assert waits == [30, 60]


class Slot:
    def __init__(self, status, text=""):
        self.status_code, self.text = status, text


def fake_session(status, seen):
    class Session:
        def post(self, url, json, headers, timeout):
            seen.append((url, json["objects"][0]["size"]))
            return Slot(status, "Private storage limit reached")

    return Session()


def test_the_quota_check_asks_for_a_slot_of_the_expected_size(monkeypatch):
    seen = []
    monkeypatch.setattr(storage, "get_session", lambda: fake_session(200, seen))
    storage.check_upload_quota("u/repo", probe_bytes=123)
    assert seen == [("https://huggingface.co/u/repo.git/info/lfs/objects/batch", 123)]


def test_the_quota_check_refuses_when_storage_is_full(monkeypatch):
    monkeypatch.setattr(storage, "get_session", lambda: fake_session(403, []))
    with pytest.raises(storage.VerificationError, match="403"):
        storage.check_upload_quota("u/repo")


class RefusedError(Exception):
    def __init__(self, status):
        super().__init__(f"HTTP {status}")
        self.response = type("Response", (), {"status_code": status})()


def test_a_client_error_is_raised_after_a_few_attempts():
    attempts, waits = [], []

    def upload():
        attempts.append(1)
        raise RefusedError(403)

    with pytest.raises(RefusedError):
        upload_until_verified(upload, sleep=waits.append)
    assert len(attempts) == 3
    assert waits == [30, 60]


def test_rate_limits_and_server_errors_are_still_retried():
    attempts = []

    def upload():
        attempts.append(1)
        if len(attempts) < 6:
            raise RefusedError([429, 500, 429, 503, 408][len(attempts) - 1])
        return 2

    assert upload_until_verified(upload, sleep=lambda _: None) == 2
    assert len(attempts) == 6


def test_an_unreadable_bootstrap_log_does_not_block_the_upload(tmp_path):
    run = run_directory(tmp_path)
    snapshot_logs(run, tmp_path)  # a directory cannot be copied as a file
    assert (run / "telemetry.csv").read_text() == "gpu_log.csv"
    assert not (run / "logs" / "bootstrap.log").exists()


def leave(tmp_path, monkeypatch, hub, after="delete"):
    run = run_directory(tmp_path)
    calls = []
    monkeypatch.setattr(supervisor, "HfApi", lambda: hub)
    monkeypatch.setattr(supervisor, "pod_environment", lambda: {"RUNPOD_POD_ID": "p"})
    marker = tmp_path / "volume" / VERIFIED_MARKER
    monkeypatch.setattr(
        supervisor, "terminate_self", lambda **_: calls.append(("delete", marker.exists()))
    )
    monkeypatch.setattr(
        supervisor, "stop_self", lambda **_: calls.append(("stop", marker.exists()))
    )
    monkeypatch.setenv("HF_TOKEN", "x")
    job = Job(
        run_id="r", purpose="p", gpu_type="G", estimated_hours=1, stages=[], after_upload=after
    )
    supervisor.leave(job, run, tmp_path / "volume")
    return calls


def test_pod_is_removed_only_after_the_marker_exists(tmp_path, monkeypatch):
    assert leave(tmp_path, monkeypatch, Hub()) == [("delete", True)]


def test_stop_job_stops_and_falls_back_to_removal(tmp_path, monkeypatch):
    assert leave(tmp_path, monkeypatch, Hub(), after="stop") == [("stop", True), ("delete", True)]


def test_pod_is_never_removed_without_verification(tmp_path, monkeypatch):
    class Gave(BaseException):
        pass

    def give_up(upload, **_):
        raise Gave  # stands for the pod being stopped while it still retries

    monkeypatch.setattr(supervisor, "upload_until_verified", give_up)
    with pytest.raises(Gave):
        leave(tmp_path, monkeypatch, Hub())
    assert not (tmp_path / "volume" / VERIFIED_MARKER).exists()


def test_timer_stops_unless_the_upload_is_verified():
    script = start_script(2)
    check, rest = script.split("then ", 1)
    deleting, stopping = rest.split("else ", 1)
    assert check.endswith(f"if [ -f /workspace/{VERIFIED_MARKER} ]; ")
    assert "delete" in deleting and "delete" not in stopping.lower() and "stop" in stopping


def test_stop_tries_every_way():
    tried = []
    assert not stop_self(
        environment={"RUNPOD_POD_ID": "p"},
        run=lambda command, **_: tried.append(command[1:3]),
        sleep=lambda _: None,
    )
    # No API key in the environment, so only the two command line forms remain.
    assert tried == [["stop", "pod"], ["pod", "stop"]]


class Pods:
    def __init__(self, statuses):
        self.statuses, self.calls = statuses, []

    def list_pods(self):
        return [{"id": k, "status": v} for k, v in self.statuses.items()]

    def stop_pod(self, pod_id):
        self.calls.append(("stop", pod_id))

    def terminate_pod(self, pod_id):
        self.calls.append(("terminate", pod_id))


def ledger_with(tmp_path, *pods, hours=1.0):
    ledger = Ledger(tmp_path / "ledger.csv")
    for pod_id in pods:
        ledger.add(
            orchestrate.Entry(pod_id, f"{pod_id}: x", "G", 1.0, hours, utc_now().isoformat())
        )
    return ledger


def test_orchestrator_deletes_only_what_is_safely_stored(tmp_path):
    hub = Hub()
    for run in ("done", "gone"):
        hub.files[f"{run}/DONE"] = Remote(f"{run}/DONE", 1)
    pods = Pods({"done": "EXITED", "unsaved": "EXITED", "slow": "RUNNING"})
    ledger = ledger_with(tmp_path, "done", "gone", "unsaved", "slow", hours=0.0)
    fetched = []
    events = orchestrate.poll(
        pods, hub, ledger, download=lambda run, *a: fetched.append(run) or run
    )
    assert fetched == ["done", "gone"]
    assert pods.calls == [("terminate", "done"), ("stop", "slow")]
    assert [e.pod_id for e in ledger.open_entries()] == ["slow"]
    assert len(events) == 4


def test_a_launch_during_a_poll_keeps_its_ledger_row(tmp_path):
    watcher = ledger_with(tmp_path, "old")
    ledger_with(tmp_path, "new")  # written by another process
    watcher.close("old")
    assert [e.pod_id for e in Ledger(watcher.path).open_entries()] == ["new"]


def test_download_is_checked_against_the_manifest(tmp_path, monkeypatch):
    def fake(repo_id, local_dir, allow_patterns, ignore_patterns):
        folder = storage.Path(local_dir) / "r"
        folder.mkdir(parents=True)
        (folder / "a.json").write_text(json.dumps(1))
        write_manifest(folder)
        (folder / "a.json").write_text("2")

    monkeypatch.setattr(storage, "snapshot_download", fake)
    with pytest.raises(storage.VerificationError):
        storage.download_run("r", tmp_path, "u/repo")
