"""Start one pod for one job. Prints the plan and does nothing without --confirm.

The pod stops after 1.25 times the approved hours even if everything else fails:
the timer is part of the container start command. It is deleted only after its
results are verified in the private repository.
"""

import argparse
import json
import os
import shlex
import subprocess
import tempfile
import time
from collections.abc import Callable, Sequence
from pathlib import Path

from huggingface_hub import HfApi

from scripts.jobs import Job
from scripts.pod.leave import VERIFIED_MARKER
from scripts.runpod.api import RunPod
from scripts.runpod.ledger import BUDGET_USD, Entry, Ledger, utc_now
from scripts.storage import check_upload_quota, repository, require_private
from src.common.config import load_config

IMAGE = "runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404"
# Torch 2.8.0 wheels are built against CUDA 12.8.
MIN_CUDA = "12.8"
LEDGER = Path("results/cost_ledger.csv")
VOLUME_MOUNT = "/workspace"
SECRET_VARIABLES = ("HF_TOKEN", "WANDB_API_KEY")


def start_script(max_hours: float) -> str:
    """After `max_hours`: delete the pod if its upload is verified, else stop it.

    A stopped pod keeps its volume disk and is no longer billed for the GPU, so
    nothing is lost. The loop retries until the pod is gone.
    """
    delete = (
        'runpodctl pod delete "$RUNPOD_POD_ID"'
        ' || runpodctl remove pod "$RUNPOD_POD_ID"'
        ' || curl -fsS -X DELETE -H "Authorization: Bearer $RUNPOD_API_KEY"'
        ' "https://api.runpod.io/v2/pods/$RUNPOD_POD_ID"'
    )
    stop = (
        'curl -fsS -X POST -H "Authorization: Bearer $RUNPOD_API_KEY"'
        ' -H "Content-Type: application/json" -d \'{"action":"stop"}\''
        ' "https://api.runpod.io/v2/pods/$RUNPOD_POD_ID/action"'
        ' || runpodctl stop pod "$RUNPOD_POD_ID"'
        ' || runpodctl pod stop "$RUNPOD_POD_ID"'
    )
    choose = f"if [ -f {VOLUME_MOUNT}/{VERIFIED_MARKER} ]; then {delete}; else {stop}; fi"
    seconds = int(max_hours * 3600)
    return f"( sleep {seconds}; while true; do {choose}; sleep 60; done ) & exec /start.sh"


def pod_spec(
    job: Job,
    *,
    public_key: str,
    volume_id: str | None,
    data_center: str | None,
    environment: dict[str, str],
) -> dict:
    spec = {
        "name": job.run_id,
        "image": IMAGE,
        "cloud": "SECURE",
        "gpu": {"id": job.gpu_type, "count": job.gpu_count, "minCudaVersion": MIN_CUDA},
        "disk": job.disk_gb,
        "ports": ["22/tcp"],
        "env": {"PUBLIC_KEY": public_key, **environment},
        "entrypoint": ["/bin/bash", "-c"],
        "cmd": [start_script(job.max_hours)],
    }
    if volume_id:
        spec["mounts"] = {"network": [{"volumeId": volume_id, "path": VOLUME_MOUNT}]}
    else:
        spec["mounts"] = {"persistent": {"size": job.persistent_gb, "path": VOLUME_MOUNT}}
    if data_center:
        spec["dataCenterIds"] = [data_center]
    return spec


def redacted(spec: dict) -> dict:
    hidden = {k: "<set>" for k in spec["env"] if k != "PUBLIC_KEY"}
    return spec | {"env": spec["env"] | hidden}


def retried[T](action: Callable[[], T], *, attempts: int = 6, wait: float = 20.0) -> T:
    """The home connection drops now and then; a paid pod should survive that."""
    for _ in range(attempts - 1):
        try:
            return action()
        except (OSError, subprocess.SubprocessError):
            time.sleep(wait)
    return action()


def ssh_options(key: Path) -> list[str]:
    options = ["StrictHostKeyChecking=accept-new", "ConnectTimeout=20", "BatchMode=yes"]
    return ["-i", str(key), *(part for option in options for part in ("-o", option))]


def wait_for_ssh(api: RunPod, pod_id: str, key: Path, *, minutes: float = 15) -> dict:
    deadline = time.monotonic() + minutes * 60
    last_error = "no SSH endpoint yet"
    while time.monotonic() < deadline:
        pod = retried(lambda: api.get_pod(pod_id))
        endpoint = (pod.get("ssh") or {}).get("direct")
        if pod["status"] == "RUNNING" and endpoint:
            probe = [*ssh_command(endpoint, key), "true"]
            done = subprocess.run(probe, capture_output=True, text=True)
            if done.returncode == 0:
                return endpoint
            last_error = done.stderr.strip()[-200:]
        time.sleep(15)
    raise TimeoutError(f"pod {pod_id}: no SSH within {minutes} minutes ({last_error})")


def ssh_command(endpoint: dict, key: Path) -> list[str]:
    target = f"{endpoint['username']}@{endpoint['host']}"
    return ["ssh", *ssh_options(key), "-p", str(endpoint["port"]), target]


def _run(command: list[str]) -> None:
    retried(lambda: subprocess.run(command, check=True))


def send_code(
    endpoint: dict,
    key: Path,
    repo: Path,
    job_path: Path,
    *,
    environments: Sequence[str],
    data_dir: Path | None = None,
) -> None:
    """Copy a git bundle of HEAD (and the data) and start the bootstrap script."""
    target = f"{endpoint['username']}@{endpoint['host']}"
    with tempfile.TemporaryDirectory() as folder:
        bundle = Path(folder) / "code.bundle"
        subprocess.run(
            ["git", "bundle", "create", str(bundle), "HEAD", "--tags"], cwd=repo, check=True
        )
        copy = ["scp", *ssh_options(key), "-P", str(endpoint["port"])]
        _run([*copy, str(bundle), f"{target}:/root/code.bundle"])
    if data_dir:
        make = f"mkdir -p {VOLUME_MOUNT}/data"
        _run([*ssh_command(endpoint, key), make])
        files = [str(p) for p in sorted(data_dir.glob("*.parquet"))]
        _run([*copy, *files, f"{target}:{VOLUME_MOUNT}/data/"])
    job = shlex.quote(job_path.resolve().relative_to(repo.resolve()).as_posix())
    selected = shlex.quote(" ".join(environments))
    remote = (
        "rm -rf /root/repo && git -c advice.detachedHead=false clone -q /root/code.bundle "
        "/root/repo && cd /root/repo && "
        f"{{ ENVIRONMENTS={selected} nohup sh scripts/pod/bootstrap.sh {job} {VOLUME_MOUNT} "
        "> /root/bootstrap.log 2>&1 < /dev/null & }"
    )
    subprocess.run([*ssh_command(endpoint, key), remote], check=True)


def launch(
    job: Job,
    job_path: Path,
    *,
    api: RunPod,
    ledger: Ledger,
    spec: dict,
    key: Path,
    price_per_hour: float,
    repo: Path,
) -> str:
    ledger.check_budget(price_per_hour, job.max_hours)
    pod = api.create_pod(spec)
    actual = float(pod.get("cost") or price_per_hour)
    ledger.add(
        Entry(
            pod_id=pod["id"],
            purpose=f"{job.run_id}: {job.purpose}",
            gpu=job.gpu_type,
            price_per_hour=actual,
            max_hours=job.max_hours,
            started_at=utc_now().isoformat(timespec="seconds"),
        )
    )
    try:
        if actual > price_per_hour * 1.001:
            raise RuntimeError(f"price ${actual}/h is above the approved ${price_per_hour}/h")
        data_dir = repo / "data/processed" if job.needs_data else None
        send_code(
            wait_for_ssh(api, pod["id"], key),
            key,
            repo,
            job_path,
            environments=job.environments,
            data_dir=data_dir,
        )
    except BaseException:
        retried(lambda: api.terminate_pod(pod["id"]))
        ledger.close(pod["id"])
        raise
    return pod["id"]


def uncommitted(repo: Path) -> str:
    """Changes that would not reach the pod; the cost ledger changes on every launch."""
    command = ["git", "status", "--porcelain", "--", ".", f":(exclude){LEDGER.as_posix()}"]
    done = subprocess.run(command, cwd=repo, capture_output=True, text=True, check=True)
    return done.stdout.strip()


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    parser.add_argument("--price", type=float, required=True, help="approved USD per hour")
    parser.add_argument("--ssh-key", type=Path, default=Path.home() / ".ssh/longcot_ed25519")
    parser.add_argument("--volume-id")
    parser.add_argument("--data-center")
    parser.add_argument("--confirm", action="store_true", help="really create the pod")
    parser.add_argument(
        "--expected-upload-gb",
        type=float,
        default=8.0,
        help="size of the run that the pod will upload; the quota check asks for this much",
    )
    parser.add_argument(
        "--skip-upload-check",
        action="store_true",
        help="do not require free space in the results repository (results are fetched by hand)",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    repo = Path.cwd()
    job = load_config(args.job, Job)
    ledger = Ledger(LEDGER)
    public = args.ssh_key.with_name(args.ssh_key.name + ".pub")
    environment = {k: os.environ[k] for k in SECRET_VARIABLES if os.environ.get(k)}
    environment["IMAGE_DIGEST"] = IMAGE
    environment["POD_PRICE_PER_HOUR"] = str(args.price)
    environment["RESULTS_REPO"] = repository()
    spec = pod_spec(
        job,
        public_key=public.read_text().strip() if public.exists() else "<missing>",
        volume_id=args.volume_id,
        data_center=args.data_center,
        environment=environment,
    )
    ledger.check_budget(args.price, job.max_hours)
    print(json.dumps(redacted(spec), indent=2))
    print(
        f"estimate ${args.price * job.estimated_hours:.2f}, "
        f"at most ${args.price * job.max_hours:.2f}; "
        f"committed so far ${ledger.committed():.2f} of ${BUDGET_USD:.0f}"
    )
    if not args.confirm:
        print("dry run: nothing was created (pass --confirm after approval)")
        return
    if uncommitted(repo):
        raise SystemExit("working tree is not clean; the pod only receives committed code")
    if not public.exists():
        raise SystemExit(f"no public key at {public}")
    if "HF_TOKEN" not in environment:
        raise SystemExit("HF_TOKEN is not set; the pod could not save its results")
    require_private(HfApi(), repository())
    if not args.skip_upload_check:
        check_upload_quota(repository(), probe_bytes=int(args.expected_upload_gb * 2**30))
    pod_id = launch(
        job,
        args.job,
        api=RunPod.from_env(),
        ledger=ledger,
        spec=spec,
        key=args.ssh_key,
        price_per_hour=args.price,
        repo=repo,
    )
    print(f"started pod {pod_id}")


if __name__ == "__main__":
    main()
