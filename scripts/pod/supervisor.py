"""Run a job's stages on the pod, restarting crashes and stalls, then upload and leave.

Finished stages are recorded on persistent storage, so a replacement pod continues
where the lost one stopped.
"""

import argparse
import json
import logging
import os
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

from huggingface_hub import HfApi

from scripts.jobs import Job, Stage
from scripts.pod.leave import mark_verified, snapshot_logs, upload_until_verified
from scripts.pod.terminate import pod_environment, stop_self, terminate_self
from scripts.storage import repository, upload_run
from src.common.config import load_config
from src.common.files import atomic_write_text
from src.common.logs import setup_logging
from src.train.main import DIVERGED_EXIT_CODE

log = logging.getLogger("supervisor")

RESTARTS_PER_HOUR = 3
STALLED = "stalled"


def fill(command: Sequence[str], values: Mapping[str, str]) -> list[str]:
    filled = []
    for part in command:
        for name, value in values.items():
            part = part.replace("{" + name + "}", value)
        filled.append(part)
    return filled


def _kill(process: subprocess.Popen) -> None:
    if os.name == "posix":
        os.killpg(process.pid, signal.SIGKILL)
    else:
        process.kill()
    process.wait()


def _last_progress(paths: Sequence[Path], started: float) -> float:
    return max([started, *(p.stat().st_mtime for p in paths if p.exists())])


def run_stage(
    stage: Stage,
    command: Sequence[str],
    *,
    cwd: Path,
    out_dir: Path,
    poll_seconds: float,
) -> int | str:
    """Run once; return the exit code, or STALLED if it stopped making progress."""
    log_path = out_dir / "logs" / f"{stage.name}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    watched = [out_dir / name for name in stage.progress] or [log_path]
    started = time.time()
    with log_path.open("ab") as log:
        process = subprocess.Popen(
            command, cwd=cwd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
        )
        while process.poll() is None:
            time.sleep(poll_seconds)
            if time.time() - _last_progress(watched, started) > stage.stall_minutes * 60:
                _kill(process)
                return STALLED
    return process.returncode


def supervise(
    job: Job,
    out_dir: Path,
    *,
    repo: Path,
    values: Mapping[str, str],
    poll_seconds: float = 10.0,
    sleep: Callable[[float], None] = time.sleep,
) -> bool:
    """Run every unfinished stage; leave a DONE or FAILED marker in `out_dir`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "DONE").exists():
        return True
    (out_dir / "FAILED").unlink(missing_ok=True)
    state_path = out_dir / "state.json"
    state = (
        json.loads(state_path.read_text()) if state_path.exists() else {"done": [], "restarts": []}
    )

    def save() -> None:
        atomic_write_text(state_path, json.dumps(state, indent=2) + "\n")

    for stage in job.stages:
        if stage.name in state["done"]:
            continue
        command = fill(stage.command, values)
        attempts = 0
        while True:
            result = run_stage(stage, command, cwd=repo, out_dir=out_dir, poll_seconds=poll_seconds)
            if result == 0:
                break
            now = time.time()
            recent = [r for r in state["restarts"] if now - r["time"] < 3600]
            # A diverged run would diverge again: restarting only burns money.
            if result == DIVERGED_EXIT_CODE or len(recent) >= RESTARTS_PER_HOUR:
                atomic_write_text(out_dir / "FAILED", f"{stage.name}: {result}\n")
                save()
                return False
            state["restarts"].append({"stage": stage.name, "time": now, "reason": str(result)})
            save()
            sleep(30 * 4**attempts)
            attempts += 1
        state["done"].append(stage.name)
        save()
    atomic_write_text(out_dir / "DONE", "done\n")
    return True


def leave(job: Job, out_dir: Path, volume: Path) -> None:
    """Upload, verify, and only then give up the pod."""
    environment = pod_environment()
    os.environ.setdefault("HF_TOKEN", environment.get("HF_TOKEN", ""))
    snapshot_logs(out_dir, Path("/root/bootstrap.log"))
    api, repo_id = HfApi(), repository()
    files = upload_until_verified(lambda: upload_run(api, out_dir, job.run_id, repo_id))
    mark_verified(out_dir, volume, pod_id=environment.get("RUNPOD_POD_ID"), files=files)
    log.info("verified %d files in %s", files, repo_id)
    if job.after_upload == "stop":
        stop_self(environment=environment)
        log.warning("stopping did not work; removing the pod instead")
    terminate_self(environment=environment)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    parser.add_argument("--volume", type=Path, required=True)
    parser.add_argument("--venvs", type=Path, default=Path("/opt/venvs"))
    parser.add_argument("--keep-pod", action="store_true", help="for interactive sessions")
    args = parser.parse_args(argv)
    setup_logging()
    job = load_config(args.job, Job)
    repo = Path.cwd()
    out_dir = args.volume / "runs" / job.run_id
    values = {
        "repo": str(repo),
        "venvs": str(args.venvs),
        "volume": str(args.volume),
        "out": str(out_dir),
    }
    succeeded = False
    try:
        succeeded = supervise(job, out_dir, repo=repo, values=values)
    finally:
        # A failed or crashed run is worth keeping too: upload before leaving.
        if not args.keep_pod:
            leave(job, out_dir, args.volume)
    sys.exit(0 if succeeded else 1)


if __name__ == "__main__":
    main()
