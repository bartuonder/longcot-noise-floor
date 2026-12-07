"""Atomic training checkpoints with everything needed to continue exactly."""

import os
import random
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from torch import nn

PATTERN = "step-*.pt"


def _rng_state() -> dict:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def _restore_rng(state: dict) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"]:
        torch.cuda.set_rng_state_all(state["cuda"])


def atomic_save(payload: dict, path: Path) -> None:
    temporary = path.with_name(f"{path.name}.tmp")
    with temporary.open("wb") as handle:
        torch.save(payload, handle)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def checkpoints(directory: Path) -> list[Path]:
    return sorted(Path(directory).glob(PATTERN))


def save_checkpoint(
    directory: Path,
    *,
    step: int,
    parameters: Sequence[tuple[str, nn.Parameter]],
    optimizer: torch.optim.Optimizer,
    config_hash: str,
    keep: int = 2,
) -> Path:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"step-{step:07d}.pt"
    atomic_save(
        {
            "step": step,
            "config_hash": config_hash,
            "weights": {name: p.detach().cpu() for name, p in parameters},
            "optimizer": optimizer.state_dict(),
            "rng": _rng_state(),
        },
        path,
    )
    for old in checkpoints(directory)[:-keep]:
        old.unlink()
    return path


def load_checkpoint(
    path: Path,
    *,
    parameters: Sequence[tuple[str, nn.Parameter]],
    optimizer: torch.optim.Optimizer,
    config_hash: str,
) -> int:
    """Restore weights, optimizer and RNG state; return the next step to run."""
    # Our own files; they hold numpy and python RNG state, so full unpickling is needed.
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload["config_hash"] != config_hash:
        raise ValueError(f"{path} was written by a different configuration")
    if set(payload["weights"]) != {name for name, _ in parameters}:
        raise ValueError(f"{path} does not match the trainable parameters")
    with torch.no_grad():
        for name, parameter in parameters:
            parameter.copy_(payload["weights"][name])
    optimizer.load_state_dict(payload["optimizer"])
    _restore_rng(payload["rng"])
    return payload["step"]
