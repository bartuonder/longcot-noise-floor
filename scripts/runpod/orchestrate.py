"""Watch running pods: fetch finished results, enforce time limits, keep the ledger.

Each poll reads the pod list. A pod whose run has a DONE or FAILED marker is
copied to `results/runs/`, verified and removed. Pods that exceed their hours are
removed, and ledger rows of vanished pods are closed and reported.
"""

import argparse
import subprocess
import time
from collections.abc import Sequence
from pathlib import Path

from scripts.checksums import NOT_FETCHED, verify_manifest
from scripts.runpod.api import RunPod
from scripts.runpod.launch import LEDGER, VOLUME_MOUNT, ssh_command, ssh_options
from scripts.runpod.ledger import Entry, Ledger, utc_now

RESULTS = Path("results/runs")


def run_id_of(entry: Entry) -> str:
    return entry.purpose.split(":", 1)[0]


def marker(endpoint: dict, key: Path, run_id: str) -> str:
    """Return "DONE", "FAILED" or "" for the run on this pod."""
    folder = f"{VOLUME_MOUNT}/runs/{run_id}"
    command = f"ls {folder}/DONE {folder}/FAILED 2>/dev/null | head -1"
    found = subprocess.run(
        [*ssh_command(endpoint, key), command], capture_output=True, text=True, timeout=120
    ).stdout.strip()
    return found.rsplit("/", 1)[-1] if found else ""


def fetch(endpoint: dict, key: Path, run_id: str, results: Path = RESULTS) -> Path:
    results.mkdir(parents=True, exist_ok=True)
    archive = results / f"{run_id}.tar"
    excluded = " ".join(f"--exclude={name}" for name in NOT_FETCHED)
    remote = f"tar -C {VOLUME_MOUNT}/runs {excluded} -cf /root/{run_id}.tar {run_id}"
    subprocess.run([*ssh_command(endpoint, key), remote], check=True)
    target = f"{endpoint['username']}@{endpoint['host']}:/root/{run_id}.tar"
    copy = ["scp", *ssh_options(key), "-P", str(endpoint["port"]), target, str(archive)]
    subprocess.run(copy, check=True)
    subprocess.run(["tar", "-C", str(results), "-xf", str(archive)], check=True)
    archive.unlink()
    return results / run_id


def poll(api: RunPod, ledger: Ledger, key: Path) -> None:
    live = {pod["id"] for pod in api.list_pods()}
    for entry in ledger.open_entries():
        if entry.pod_id == "storage":
            continue
        run_id = run_id_of(entry)
        if entry.pod_id not in live:
            ledger.close(entry.pod_id)
            print(f"{run_id}: pod {entry.pod_id} is gone and its results were not fetched here")
            continue
        endpoint = (api.get_pod(entry.pod_id).get("ssh") or {}).get("direct")
        state = marker(endpoint, key, run_id) if endpoint else ""
        if state:
            folder = fetch(endpoint, key, run_id)
            if state == "DONE" and (bad := verify_manifest(folder)):
                print(f"{run_id}: checksum mismatch, pod kept: {bad}")
                continue
            api.terminate_pod(entry.pod_id)
            ledger.close(entry.pod_id)
            print(f"{run_id}: {state}, fetched to {folder} and removed the pod")
        elif entry.hours(utc_now()) > entry.max_hours:
            api.terminate_pod(entry.pod_id)
            ledger.close(entry.pod_id)
            print(f"{run_id}: exceeded {entry.max_hours:.2f} h, removed the pod")
    ledger.save()


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ssh-key", type=Path, default=Path.home() / ".ssh/longcot_ed25519")
    parser.add_argument("--interval", type=float, default=120.0)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args(argv)
    api, ledger = RunPod.from_env(), Ledger(LEDGER)
    while True:
        try:
            poll(api, ledger, args.ssh_key)
        except (OSError, subprocess.SubprocessError, RuntimeError) as error:
            print(f"poll failed, will retry: {error}")
        print(f"open pods: {len(ledger.open_entries())}, spent ${ledger.spent():.2f}", flush=True)
        if args.once or not ledger.open_entries():
            return
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
