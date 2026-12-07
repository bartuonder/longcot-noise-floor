"""Shared timing, workloads and the measured training step."""

import contextlib
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from src.common.config import load_config
from src.common.meta import hardware
from src.train.config import TrainConfig
from src.train.data import Example, MicroBatch, collate_packed, collate_padded
from src.train.loss import IGNORE_INDEX, chunked_cross_entropy
from src.train.model import causal_lm, hidden_states

SEQUENCE_LENGTHS = (2048, 4096, 8192, 16384)


def environment() -> dict[str, str]:
    """The columns every system measurement carries."""
    info = hardware()
    return {"gpu": ";".join(info["gpus"]) or "cpu", "pod_id": info["pod_id"] or ""}


def bench_config(method: str, *overrides: str) -> TrainConfig:
    """The training configuration of `method`; the paths are never opened."""
    base = ["run_id=bench", "train_data=unused", "validation_data=unused", "seed=1"]
    path = Path(__file__).parents[1] / "configs" / "train" / f"{method}.yaml"
    return load_config(path, TrainConfig, [*base, *overrides])


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()


def measure(
    step: Callable[[], object], device: torch.device, *, warmup: int = 2, repeats: int = 5
) -> dict[str, Any]:
    """Median and quartiles of the step time; running out of memory is a result."""
    try:
        for _ in range(warmup):
            step()
        synchronize(device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        seconds = []
        for _ in range(repeats):
            started = time.perf_counter()
            step()
            synchronize(device)
            seconds.append(time.perf_counter() - started)
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        return {"status": "oom"}
    q1, median, q3 = np.percentile(seconds, [25, 50, 75])
    peak = torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else 0.0
    return {
        "status": "ok",
        "median_seconds": round(float(median), 5),
        "q1_seconds": round(float(q1), 5),
        "q3_seconds": round(float(q3), 5),
        "repeats": repeats,
        "peak_memory_gib": round(peak, 3),
    }


def synthetic_example(length: int, vocab: int, seed: int = 0, prompt: int = 64) -> Example:
    ids = np.random.default_rng(seed).integers(0, vocab, length)
    return Example(ids, min(prompt, length // 2))


def pad_to_bucket(batch: MicroBatch, bucket: int) -> MicroBatch:
    """Extend a packed row with one ignored sequence up to a multiple of `bucket`."""
    missing = -batch.input_ids.shape[1] % bucket
    if not missing:
        return batch
    filler = batch.input_ids.new_zeros((1, missing))
    return MicroBatch(
        torch.cat([batch.input_ids, filler], dim=1),
        torch.cat([batch.position_ids, torch.arange(missing)[None]], dim=1),
        torch.cat([batch.labels, torch.full_like(filler, IGNORE_INDEX)], dim=1),
        None,
    )


def autocast(device: torch.device):
    if device.type != "cuda":
        return contextlib.nullcontext()
    return torch.autocast("cuda", dtype=torch.bfloat16)


def training_step(
    model: nn.Module,
    groups: Sequence[Sequence[Example]],
    config: TrainConfig,
    device: torch.device,
    *,
    bucket: int | None = None,
) -> float:
    """Forward and backward over the micro-batches of one global batch.

    The same computation as the training loop, without the optimizer step.
    """
    model.zero_grad(set_to_none=True)
    normalizer = sum(e.target_tokens for group in groups for e in group)
    head = causal_lm(model).lm_head.weight
    total = 0.0
    for group in groups:
        batch = collate_packed(group) if config.packing else collate_padded(group)
        if bucket:
            batch = pad_to_bucket(batch, bucket)
        batch = batch.to(device)
        with autocast(device):
            hidden = hidden_states(model, batch)
        if device.type == "cuda":
            hidden = hidden.to(torch.bfloat16)
        loss = chunked_cross_entropy(
            hidden, head, batch.labels, normalizer=normalizer, chunk_size=config.loss_chunk_size
        )
        loss.backward()
        total += loss.item()
    return total
