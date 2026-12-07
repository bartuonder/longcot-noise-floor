"""Linear + cross-entropy: full logits, the training reference, our kernel, Liger.

Peak memory is the amount allocated above the inputs while the loss and its
gradients are computed, which also settles the claim that full logits do not fit.
"""

import argparse
from collections.abc import Callable, Sequence
from functools import partial
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from bench import common
from scripts.report.analyze import write_csv
from src.common.device import get_device
from src.train.loss import IGNORE_INDEX, chunked_cross_entropy

# Dimensions of Qwen2.5-0.5B.
HIDDEN, VOCAB = 896, 151_936
Loss = Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]


def naive(hidden: torch.Tensor, weight: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    logits = (hidden @ weight.T).float()
    loss = F.cross_entropy(logits, labels, ignore_index=IGNORE_INDEX, reduction="sum")
    return loss / len(labels)


def chunked(hidden: torch.Tensor, weight: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    return chunked_cross_entropy(hidden, weight, labels, normalizer=len(labels))


def methods() -> dict[str, Loss]:
    """The Triton methods are included when their packages can be imported."""
    found: dict[str, Loss] = {"naive": naive, "chunked_pytorch": chunked}
    try:
        from src.kernels.fused_linear_cross_entropy import fused_linear_cross_entropy
    except ImportError:
        return found

    def triton_kernel(hidden, weight, labels):
        return fused_linear_cross_entropy(hidden, weight, labels, normalizer=len(labels))

    found["triton"] = triton_kernel
    try:
        from liger_kernel.transformers.fused_linear_cross_entropy import (
            LigerFusedLinearCrossEntropyLoss,
        )
    except ImportError:
        return found
    liger = LigerFusedLinearCrossEntropyLoss(reduction="sum")

    def liger_kernel(hidden, weight, labels):
        return liger(weight, hidden, labels) / len(labels)

    found["liger"] = liger_kernel
    return found


def one_step(function: Loss, hidden, weight, labels) -> float:
    hidden.grad = weight.grad = None
    loss = function(hidden, weight, labels)
    loss.backward()
    return loss.item()


def run(
    functions: dict[str, Loss],
    device: torch.device,
    *,
    lengths: Sequence[int] = common.SEQUENCE_LENGTHS,
    hidden_size: int = HIDDEN,
    vocab: int = VOCAB,
    dtype: torch.dtype = torch.bfloat16,
    warmup: int = 2,
    repeats: int = 5,
) -> list[dict[str, Any]]:
    rows = []
    for trains_weight in (True, False):  # full fine-tuning, then a frozen head (LoRA)
        for length in lengths:
            torch.manual_seed(length)
            hidden = torch.randn(length, hidden_size, device=device, dtype=dtype)
            hidden.requires_grad_()
            # Scaled so that the logits have a realistic spread.
            weight = torch.randn(vocab, hidden_size, device=device, dtype=dtype)
            weight = (weight / hidden_size**0.5).requires_grad_(trains_weight)
            labels = torch.randint(0, vocab, (length,), device=device)
            for name, function in functions.items():
                hidden.grad = weight.grad = None
                before = torch.cuda.memory_allocated() if device.type == "cuda" else 0
                step = partial(one_step, function, hidden, weight, labels)
                timing = common.measure(step, device, warmup=warmup, repeats=repeats)
                if timing["status"] == "ok":
                    extra = timing.pop("peak_memory_gib") - before / 2**30
                    timing["extra_memory_gib"] = round(max(extra, 0.0), 3)
                    timing["loss"] = round(step(), 6)
                rows.append(
                    {
                        "method": name,
                        "length": length,
                        "head_gradient": trains_weight,
                        **timing,
                        **common.environment(),
                    }
                )
    return rows


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    functions = methods()
    if set(functions) != {"naive", "chunked_pytorch", "triton", "liger"}:
        raise SystemExit(f"only {sorted(functions)} could be imported")
    write_csv(args.out / "kernel.csv", run(functions, get_device()))


if __name__ == "__main__":
    main()
