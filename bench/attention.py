"""Eager, SDPA and FlashAttention-2 on one full training step at several lengths."""

import argparse
import gc
from collections.abc import Callable, Sequence
from functools import partial
from pathlib import Path
from typing import Any

import torch
from torch import nn

from bench import common
from scripts.report.analyze import write_csv
from src.common.device import get_device
from src.train.model import causal_lm, load_base, prepare_model

IMPLEMENTATIONS = ("eager", "sdpa", "flash_attention_2")


def load(attention: str, device: torch.device) -> nn.Module:
    config = common.bench_config("full", f"attention={attention}")
    return prepare_model(load_base(config, device), config)


def run(
    loader: Callable[[str, torch.device], nn.Module],
    device: torch.device,
    *,
    implementations: Sequence[str] = IMPLEMENTATIONS,
    lengths: Sequence[int] = common.SEQUENCE_LENGTHS,
    warmup: int = 2,
    repeats: int = 5,
) -> list[dict[str, Any]]:
    rows = []
    for attention in implementations:
        # One unpacked sequence, so that all three backends do the same work.
        config = common.bench_config("full", f"attention={attention}", "packing=false")
        model = loader(attention, device)
        vocab = causal_lm(model).config.vocab_size
        for length in lengths:
            groups = [[common.synthetic_example(length, vocab)]]
            step = partial(common.training_step, model, groups, config, device)
            timing = common.measure(step, device, warmup=warmup, repeats=repeats)
            if timing["status"] == "ok":
                timing["tokens_per_second"] = round(length / timing["median_seconds"])
            rows.append(
                {"attention": attention, "length": length, **timing, **common.environment()}
            )
        del model, step
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return rows


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    write_csv(args.out / "attention.csv", run(load, get_device()))


if __name__ == "__main__":
    main()
