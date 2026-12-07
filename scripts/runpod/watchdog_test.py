"""Prove on a short-lived pod that the start-command timer removes the pod.

Prints the plan and does nothing without --confirm. No other pod may be started
until this has passed.
"""

import argparse
import os
import subprocess
import time
from collections.abc import Sequence
from pathlib import Path

from scripts.jobs import Job
from scripts.runpod.api import RunPod
from scripts.runpod.launch import LEDGER, pod_spec, retried, ssh_command, wait_for_ssh
from scripts.runpod.ledger import Entry, Ledger, utc_now

TIMER_SECONDS = 360
SLACK_SECONDS = 240


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu-type", required=True)
    parser.add_argument("--price", type=float, required=True)
    parser.add_argument("--ssh-key", type=Path, default=Path.home() / ".ssh/longcot_ed25519")
    parser.add_argument("--confirm", action="store_true")
    args = parser.parse_args(argv)

    hours = TIMER_SECONDS / 3600
    job = Job(
        run_id="watchdog-test",
        purpose="verify automatic pod removal",
        gpu_type=args.gpu_type,
        estimated_hours=hours / 1.25,
        stages=[],
    )
    worst = args.price * (TIMER_SECONDS + SLACK_SECONDS) / 3600
    print(f"pod removes itself after {TIMER_SECONDS} s; at most ${worst:.2f}")
    if not args.confirm:
        print("dry run: nothing was created (pass --confirm after approval)")
        return

    public = args.ssh_key.with_name(args.ssh_key.name + ".pub").read_text().strip()
    spec = pod_spec(
        job,
        public_key=public,
        volume_id=None,
        data_center=None,
        environment={"HF_TOKEN": os.environ["HF_TOKEN"]} if "HF_TOKEN" in os.environ else {},
    )
    api, ledger = RunPod.from_env(), Ledger(LEDGER)
    ledger.check_budget(args.price, job.max_hours)
    started = time.monotonic()
    pod = api.create_pod(spec)
    pod_id = pod["id"]
    ledger.add(
        Entry(
            pod_id=pod_id,
            purpose=job.run_id,
            gpu=args.gpu_type,
            price_per_hour=float(pod.get("cost") or args.price),
            max_hours=job.max_hours,
            started_at=utc_now().isoformat(timespec="seconds"),
        )
    )
    removed = False
    try:
        endpoint = wait_for_ssh(api, pod_id, args.ssh_key, minutes=5)
        probe = "runpodctl version; nvidia-smi -L; df -h /root; python3 --version"
        subprocess.run([*ssh_command(endpoint, args.ssh_key), probe], check=False)
        while time.monotonic() - started < TIMER_SECONDS + SLACK_SECONDS:
            if pod_id not in {p["id"] for p in retried(api.list_pods)}:
                removed = True
                break
            time.sleep(20)
    finally:
        if not removed:
            retried(lambda: api.terminate_pod(pod_id))
        ledger.close(pod_id)
    elapsed = time.monotonic() - started
    if not removed:
        raise SystemExit(f"FAILED: pod still existed after {elapsed:.0f} s; removed it by API")
    print(f"PASSED: pod removed itself after {elapsed:.0f} s")


if __name__ == "__main__":
    main()
