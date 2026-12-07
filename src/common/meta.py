"""Provenance record (`meta.json`) written next to every run."""

import json
import os
import platform
import subprocess
import sys
from collections.abc import Mapping
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

import torch

from src.common.files import atomic_write_text


def _output(command: list[str], cwd: Path | None = None) -> str | None:
    try:
        done = subprocess.run(command, cwd=cwd, capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return done.stdout.strip()


def git_state(repo: Path) -> dict[str, Any]:
    """Return the commit hash and dirty flag, or nulls outside a repository."""
    commit = _output(["git", "rev-parse", "HEAD"], repo)
    status = _output(["git", "status", "--porcelain"], repo)
    return {"commit": commit, "dirty": None if status is None else bool(status)}


def hardware() -> dict[str, Any]:
    cuda = torch.cuda.is_available()
    count = torch.cuda.device_count() if cuda else 0
    driver = ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"]
    return {
        "host": platform.node(),
        "pod_id": os.environ.get("RUNPOD_POD_ID"),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpus": [torch.cuda.get_device_name(index) for index in range(count)],
        "driver": _output(driver) if cuda else None,
    }


def installed_packages() -> list[str]:
    return sorted({f"{d.metadata['Name']}=={d.version}" for d in metadata.distributions()})


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def start_meta(
    path: Path,
    *,
    repo: Path,
    config_hash: str,
    seeds: Mapping[str, int],
    data_hashes: Mapping[str, str],
    price_per_hour: float | None = None,
    extra: Mapping[str, Any] | None = None,
) -> None:
    record = {
        "git": git_state(repo),
        "config_hash": config_hash,
        "seeds": dict(seeds),
        "data_sha256": dict(data_hashes),
        "hardware": hardware(),
        "packages": installed_packages(),
        "image_digest": os.environ.get("IMAGE_DIGEST"),
        "price_per_hour_usd": price_per_hour,
        "argv": sys.argv,
        "started_at": now(),
        "finished_at": None,
        **(extra or {}),
    }
    atomic_write_text(path, json.dumps(record, indent=2) + "\n")


def finish_meta(path: Path) -> None:
    record = json.loads(Path(path).read_text(encoding="utf-8"))
    record["finished_at"] = now()
    atomic_write_text(path, json.dumps(record, indent=2) + "\n")
