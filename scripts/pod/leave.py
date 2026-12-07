"""Upload the run, verify it, and only then remove the pod."""

import contextlib
import json
import logging
import shutil
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

from src.common.files import atomic_write_text

log = logging.getLogger("leave")

# The start-command timer deletes the pod only if this file exists; else it stops it.
VERIFIED_MARKER = "UPLOAD_VERIFIED"


def snapshot_logs(out_dir: Path, bootstrap_log: Path) -> None:
    """Copy files that are still being written, so their upload can be verified.

    A missing or unreadable bootstrap log must not block the upload.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "gpu_log.csv").exists():
        shutil.copyfile(out_dir / "gpu_log.csv", out_dir / "telemetry.csv")
    (out_dir / "logs").mkdir(exist_ok=True)
    with contextlib.suppress(OSError):
        shutil.copyfile(bootstrap_log, out_dir / "logs" / "bootstrap.log")


def upload_until_verified(
    upload: Callable[[], int], *, sleep: Callable[[float], None] = time.sleep
) -> int:
    """Retry for as long as the pod lives; the pod is never removed on failure."""
    wait = 30.0
    while True:
        try:
            return upload()
        except Exception as error:  # network, server or checksum: all mean "again"
            log.warning("upload not verified, retrying in %.0f s: %s", wait, error)
            sleep(wait)
            wait = min(wait * 2, 600.0)


def mark_verified(out_dir: Path, volume: Path, *, pod_id: str | None, files: int) -> None:
    record = {
        "pod_id": pod_id,
        "files": files,
        "verified_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    atomic_write_text(volume / VERIFIED_MARKER, json.dumps(record) + "\n")
