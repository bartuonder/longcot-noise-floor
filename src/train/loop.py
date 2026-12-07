"""The training loop: global batches, token-level loss mean, resumable steps."""

import contextlib
import csv
import logging
import math
import time
from collections.abc import Sequence
from pathlib import Path

import torch
from torch import nn

from src.common.config import config_hash
from src.common.files import atomic_write_text
from src.common.logs import CsvLogger
from src.train.checkpoint import checkpoints, load_checkpoint, save_checkpoint
from src.train.config import TrainConfig
from src.train.data import (
    Example,
    batch_indices,
    collate_packed,
    collate_padded,
    group_by_tokens,
)
from src.train.loss import chunked_cross_entropy
from src.train.model import causal_lm, hidden_states, trainable_parameters

log = logging.getLogger("train")

STEP_FIELDS = (
    "step",
    "epoch",
    "loss",
    "learning_rate",
    "grad_norm",
    "tokens",
    "target_tokens",
    "seconds",
    "peak_memory_gib",
    "micro_batch_tokens",
)


class DivergedError(RuntimeError):
    """Raised on a non-finite loss or gradient; the last checkpoint stays intact."""


def learning_rate(step: int, *, base: float, warmup_steps: int, total_steps: int) -> float:
    """Linear warmup then cosine decay to zero, as in transformers."""
    if step < warmup_steps:
        return base * step / max(1, warmup_steps)
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return base * max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))


def _autocast(device: torch.device):
    if device.type != "cuda":
        return contextlib.nullcontext()
    return torch.autocast("cuda", dtype=torch.bfloat16)


def _batch_loss(
    model: nn.Module,
    examples: Sequence[Example],
    config: TrainConfig,
    device: torch.device,
    *,
    max_tokens: int,
    backward: bool,
) -> float:
    """Mean cross-entropy over all response tokens of `examples`."""
    packed = config.packing
    normalizer = sum(e.target_tokens for e in examples)
    head = causal_lm(model).lm_head.weight
    total = 0.0
    for group in group_by_tokens(examples, max_tokens, padded=not packed):
        batch = (collate_packed(group) if packed else collate_padded(group)).to(device)
        with _autocast(device):
            hidden = hidden_states(model, batch)
        if device.type == "cuda":
            hidden = hidden.to(torch.bfloat16)
        loss = chunked_cross_entropy(
            hidden,
            head,
            batch.labels,
            normalizer=normalizer,
            chunk_size=config.loss_chunk_size,
        )
        if backward:
            loss.backward()
        total += loss.item()
    return total


@torch.no_grad()
def validation_loss(
    model: nn.Module,
    examples: Sequence[Example],
    config: TrainConfig,
    device: torch.device,
    *,
    max_tokens: int,
) -> float:
    model.eval()
    total, tokens = 0.0, 0
    for start in range(0, len(examples), config.batch_size):
        batch = examples[start : start + config.batch_size]
        count = sum(e.target_tokens for e in batch)
        loss = _batch_loss(model, batch, config, device, max_tokens=max_tokens, backward=False)
        total, tokens = total + loss * count, tokens + count
    model.train()
    return total / tokens


def _drop_rows_from(path: Path, step: int) -> None:
    """Remove rows logged after the checkpoint we are resuming from."""
    if not path.exists():
        return
    with path.open(encoding="utf-8", newline="") as handle:
        header, *rows = list(csv.reader(handle))
    kept = [row for row in rows if len(row) == len(header) and int(row[0]) < step]
    atomic_write_text(path, "".join(",".join(row) + "\n" for row in [header, *kept]))


def train(
    model: nn.Module,
    train_examples: Sequence[Example],
    validation_examples: Sequence[Example],
    config: TrainConfig,
    out_dir: Path,
    *,
    device: torch.device,
) -> int:
    """Train until the schedule or `stop_after_steps` ends; return the step reached."""
    out_dir = Path(out_dir)
    steps_per_epoch = len(train_examples) // config.batch_size
    total_steps = steps_per_epoch * config.epochs
    warmup_steps = math.ceil(config.optim.warmup_ratio * total_steps)
    last_step = min(total_steps, config.stop_after_steps or total_steps)
    parameters = trainable_parameters(model)
    optimizer = torch.optim.AdamW(
        [p for _, p in parameters],
        lr=config.optim.learning_rate,
        betas=config.optim.betas,
        eps=config.optim.eps,
        weight_decay=config.optim.weight_decay,
    )
    digest = config_hash(config)
    folder = out_dir / "checkpoints"
    step = 0
    if existing := checkpoints(folder):
        step = load_checkpoint(
            existing[-1], parameters=parameters, optimizer=optimizer, config_hash=digest
        )
        log.info("resumed from %s", existing[-1].name)
    _drop_rows_from(out_dir / "metrics.csv", step)
    _drop_rows_from(out_dir / "validation.csv", step + 1)
    metrics = CsvLogger(out_dir / "metrics.csv", STEP_FIELDS)
    validation = CsvLogger(out_dir / "validation.csv", ("step", "loss"))
    max_tokens = config.micro_batch_tokens
    saved_at = time.monotonic()

    while step < last_step:
        started = time.monotonic()
        epoch, indices = batch_indices(
            step,
            dataset_size=len(train_examples),
            batch_size=config.batch_size,
            seed=config.seed,
        )
        batch = [train_examples[i] for i in indices]
        rate = learning_rate(
            step,
            base=config.optim.learning_rate,
            warmup_steps=warmup_steps,
            total_steps=total_steps,
        )
        for group in optimizer.param_groups:
            group["lr"] = rate
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()

        while True:
            optimizer.zero_grad(set_to_none=True)
            try:
                loss = _batch_loss(
                    model, batch, config, device, max_tokens=max_tokens, backward=True
                )
                break
            except torch.cuda.OutOfMemoryError:
                # Smaller micro-batches keep the global batch and its loss unchanged.
                smaller = max(config.max_length, max_tokens * 3 // 4)
                if smaller == max_tokens:
                    raise
                log.warning("out of memory: micro-batch cap %d -> %d", max_tokens, smaller)
                max_tokens = smaller
                torch.cuda.empty_cache()

        norm = torch.nn.utils.clip_grad_norm_([p for _, p in parameters], config.optim.clip_norm)
        if not (math.isfinite(loss) and math.isfinite(norm.item())):
            raise DivergedError(f"step {step}: loss {loss}, gradient norm {norm.item()}")
        optimizer.step()
        step += 1

        peak = torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else 0.0
        metrics.log(
            step=step - 1,
            epoch=epoch,
            loss=repr(loss),
            learning_rate=rate,
            grad_norm=norm.item(),
            tokens=sum(map(len, batch)),
            target_tokens=sum(e.target_tokens for e in batch),
            seconds=round(time.monotonic() - started, 4),
            peak_memory_gib=round(peak, 3),
            micro_batch_tokens=max_tokens,
        )
        if step % config.validate_every == 0 or step == last_step:
            value = validation_loss(
                model, validation_examples, config, device, max_tokens=max_tokens
            )
            validation.log(step=step, loss=repr(value))
        due = time.monotonic() - saved_at >= config.checkpoint_minutes * 60
        if due or step % steps_per_epoch == 0 or step == last_step:
            save_checkpoint(
                folder,
                step=step,
                parameters=parameters,
                optimizer=optimizer,
                config_hash=digest,
            )
            saved_at = time.monotonic()
    return step
