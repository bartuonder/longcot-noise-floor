"""Watch pods from home: download verified results, enforce limits, keep the ledger.

Pods upload to the private repository and remove themselves, so nothing is lost
if this machine is offline. A pod over its hours without results there is stopped,
not deleted, so its volume disk keeps the work.
"""

import argparse
import json
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi

from scripts.runpod.api import RunPod
from scripts.runpod.launch import LEDGER, retried
from scripts.runpod.ledger import Entry, Ledger, utc_now
from scripts.storage import download_run, markers, repository

RESULTS = Path("results/runs")


def run_id_of(entry: Entry) -> str:
    return entry.purpose.split(":", 1)[0]


def poll(api: RunPod, hub: Any, ledger: Ledger, *, download=download_run) -> list[str]:
    """One pass over the open ledger rows; returns what happened."""
    events = []
    status = {pod["id"]: pod["status"] for pod in api.list_pods()}
    repo_id = repository()
    ledger.load()
    for entry in ledger.open_entries():
        run_id, state = run_id_of(entry), status.get(entry.pod_id)
        found = markers(hub, run_id, repo_id)
        stopped = state in ("EXITED", "ERROR", "TERMINATED")
        if found and (state is None or stopped):
            folder = download(run_id, RESULTS, repo_id)
            if state is not None:
                api.terminate_pod(entry.pod_id)
            ledger.close(entry.pod_id)
            how = "stopped itself" if stopped else "removed itself"
            events.append(f"{run_id}: {'/'.join(found)}, pod {how}, results in {folder}")
        elif state is None:
            ledger.close(entry.pod_id)
            events.append(f"{run_id}: pod {entry.pod_id} is gone and nothing was uploaded")
        elif stopped:
            ledger.close(entry.pod_id)
            events.append(
                f"{run_id}: pod {entry.pod_id} is stopped without verified results; "
                "its volume disk is kept (and billed) until you decide"
            )
        elif entry.hours(utc_now()) > entry.max_hours:
            api.stop_pod(entry.pod_id)
            events.append(f"{run_id}: exceeded {entry.max_hours:.2f} h, stopped the pod")
    ledger.load()
    ledger.save()
    return events


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interval", type=float, default=120.0)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--until-event", action="store_true", help="return after the first event")
    args = parser.parse_args(argv)
    api, hub, ledger = RunPod.from_env(), HfApi(), Ledger(LEDGER)
    while True:
        try:
            events = retried(lambda: poll(api, hub, ledger))
        except (OSError, RuntimeError) as error:
            events = []
            print(f"poll failed, will retry: {error}", flush=True)
        for event in events:
            print(event, flush=True)
        if args.once or not ledger.open_entries() or (args.until_event and events):
            break
        time.sleep(args.interval)
    summary = {"open_pods": len(ledger.open_entries()), "spent_usd": round(ledger.spent(), 2)}
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
