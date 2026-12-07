"""Tokenized examples, deterministic batch order and micro-batch collation."""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

from src.train.loss import IGNORE_INDEX


@dataclass(frozen=True)
class Example:
    input_ids: Sequence[int]
    prompt_length: int  # tokens before the assistant response

    def __len__(self) -> int:
        return len(self.input_ids)

    @property
    def target_tokens(self) -> int:
        return len(self.input_ids) - self.prompt_length


def load_examples(path: Path) -> list[Example]:
    table = pq.read_table(path, columns=["input_ids", "prompt_length"])
    ids = table["input_ids"].to_numpy(zero_copy_only=False)
    return [
        Example(row.astype(np.int64), int(prompt))
        for row, prompt in zip(ids, table["prompt_length"].to_pylist(), strict=True)
    ]


def shifted_labels(example: Example) -> torch.Tensor:
    """Label at position i is token i+1 if that token belongs to the response."""
    ids = torch.as_tensor(np.asarray(example.input_ids), dtype=torch.long)
    labels = torch.full_like(ids, IGNORE_INDEX)
    labels[example.prompt_length - 1 : -1] = ids[example.prompt_length :]
    return labels


def batch_indices(
    step: int, *, dataset_size: int, batch_size: int, seed: int
) -> tuple[int, list[int]]:
    """Return (epoch, example indices) for a global step; no loader state to save."""
    steps_per_epoch = dataset_size // batch_size
    epoch, position = divmod(step, steps_per_epoch)
    order = np.random.default_rng([seed, epoch]).permutation(dataset_size)
    start = position * batch_size
    return epoch, order[start : start + batch_size].tolist()


def group_by_tokens(
    examples: Sequence[Example], max_tokens: int, *, padded: bool
) -> list[list[Example]]:
    """Greedy grouping, longest first, so each micro-batch fits in `max_tokens`."""
    groups: list[list[Example]] = []
    for example in sorted(examples, key=len, reverse=True):
        for group in groups:
            if padded:
                fits = (len(group) + 1) * len(group[0]) <= max_tokens
            else:
                fits = sum(map(len, group)) + len(example) <= max_tokens
            if fits:
                group.append(example)
                break
        else:
            if len(example) > max_tokens:
                raise ValueError(f"example of {len(example)} tokens exceeds the cap {max_tokens}")
            groups.append([example])
    return groups


@dataclass
class MicroBatch:
    input_ids: torch.Tensor
    position_ids: torch.Tensor
    labels: torch.Tensor
    attention_mask: torch.Tensor | None  # padding mask; None for packed batches

    def to(self, device: torch.device) -> "MicroBatch":
        mask = None if self.attention_mask is None else self.attention_mask.to(device)
        return MicroBatch(
            self.input_ids.to(device),
            self.position_ids.to(device),
            self.labels.to(device),
            mask,
        )


def collate_packed(group: Sequence[Example]) -> MicroBatch:
    """Concatenate into one row; positions restart at 0 for every sequence."""
    ids = [torch.as_tensor(np.asarray(e.input_ids), dtype=torch.long) for e in group]
    return MicroBatch(
        torch.cat(ids).unsqueeze(0),
        torch.cat([torch.arange(len(e)) for e in group]).unsqueeze(0),
        torch.cat([shifted_labels(e) for e in group]).unsqueeze(0),
        None,
    )


def collate_padded(group: Sequence[Example], pad_id: int = 0) -> MicroBatch:
    width = max(map(len, group))
    input_ids = torch.full((len(group), width), pad_id, dtype=torch.long)
    labels = torch.full((len(group), width), IGNORE_INDEX, dtype=torch.long)
    mask = torch.zeros((len(group), width), dtype=torch.long)
    for row, example in enumerate(group):
        length = len(example)
        input_ids[row, :length] = torch.as_tensor(np.asarray(example.input_ids), dtype=torch.long)
        labels[row, :length] = shifted_labels(example)
        mask[row, :length] = 1
    positions = torch.arange(width).expand(len(group), width)
    return MicroBatch(input_ids, positions, labels, mask)


def block_diagonal_mask(position_ids: torch.Tensor) -> torch.Tensor:
    """Boolean 4D causal mask for a packed row; the SDPA reference for varlen attention."""
    positions = position_ids[0]
    sequence = torch.cumsum((positions == 0).long(), dim=0)
    index = torch.arange(len(positions), device=positions.device)
    allowed = (sequence[:, None] == sequence[None, :]) & (index[:, None] >= index[None, :])
    return allowed[None, None]
