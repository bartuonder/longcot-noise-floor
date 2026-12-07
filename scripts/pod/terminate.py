"""Remove or stop the pod this code runs on."""

import os
import subprocess
import time
from collections.abc import Callable, Mapping
from pathlib import Path

from scripts.runpod.api import RunPod


def pod_environment(init: Path = Path("/proc/1/environ")) -> dict[str, str]:
    """Pod variables are set on PID 1; SSH sessions do not inherit them."""
    variables: dict[str, str] = {}
    try:
        for item in init.read_bytes().split(b"\0"):
            name, separator, value = item.decode(errors="replace").partition("=")
            if separator:
                variables[name] = value
    except OSError:
        pass
    return variables | dict(os.environ)


def _try_once(environment: Mapping[str, str], run: Callable) -> bool:
    pod_id = environment["RUNPOD_POD_ID"]
    for command in (
        ["runpodctl", "pod", "delete", pod_id],
        ["runpodctl", "remove", "pod", pod_id],
    ):
        try:
            if run(command, capture_output=True, timeout=60, env=dict(environment)).returncode == 0:
                return True
        except (OSError, subprocess.TimeoutExpired):
            continue
    try:
        RunPod(environment["RUNPOD_API_KEY"]).terminate_pod(pod_id)
    except Exception:  # any failure means "try again"
        return False
    return True


def terminate_self(
    *,
    environment: Mapping[str, str] | None = None,
    run: Callable = subprocess.run,
    attempts: int = 30,
    sleep: Callable[[float], None] = time.sleep,
) -> bool:
    environment = environment if environment is not None else pod_environment()
    for _ in range(attempts):
        if _try_once(environment, run):
            return True
        sleep(60)
    return False


def stop_self(
    *,
    environment: Mapping[str, str] | None = None,
    run: Callable = subprocess.run,
    sleep: Callable[[float], None] = time.sleep,
) -> bool:
    """Stop the pod. Stopping kills this process, so returning means it did not work."""
    environment = environment if environment is not None else pod_environment()
    pod_id = environment["RUNPOD_POD_ID"]

    def through_api() -> None:
        RunPod(environment["RUNPOD_API_KEY"]).stop_pod(pod_id)

    def through_cli(*command: str) -> Callable[[], None]:
        return lambda: run(
            [*command, pod_id], capture_output=True, timeout=60, env=dict(environment)
        )

    for attempt in (
        through_api,
        through_cli("runpodctl", "stop", "pod"),
        through_cli("runpodctl", "pod", "stop"),
    ):
        try:
            attempt()
        except Exception:  # try the next way
            continue
        sleep(90)
    return False


if __name__ == "__main__":
    raise SystemExit(0 if terminate_self() else 1)
