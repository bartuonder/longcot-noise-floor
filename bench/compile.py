"""torch.compile on the backbone with packed batches, and a torch.profiler trace.

Packed micro-batches differ in length from step to step, so the number of graphs
compiled after the first step is the number of recompilations to report.
"""

import argparse
import time
from collections.abc import Callable, Sequence
from functools import partial
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.autograd import DeviceType

from bench import common
from scripts.tables import write_csv
from src.common.device import get_device
from src.train.config import TrainConfig
from src.train.data import Example, batch_indices, group_by_tokens, load_examples
from src.train.model import causal_lm, load_base, prepare_model

# mode -> (compile the backbone, pad packed rows to a multiple of this)
MODES = {"off": (False, None), "on": (True, None), "on_bucketed": (True, 4096)}


def global_batches(
    examples: Sequence[Example], config: TrainConfig, steps: int
) -> list[list[list[Example]]]:
    """The first `steps` global batches of training, already split into micro-batches."""
    batches = []
    for step in range(steps):
        _, indices = batch_indices(
            step, dataset_size=len(examples), batch_size=config.batch_size, seed=config.seed
        )
        batch = [examples[i] for i in indices]
        batches.append(group_by_tokens(batch, config.micro_batch_tokens, padded=False))
    return batches


def graphs_compiled() -> int:
    return torch._dynamo.utils.counters["stats"]["unique_graphs"]


def run_mode(
    model: nn.Module,
    batches: Sequence[Sequence[Sequence[Example]]],
    config: TrainConfig,
    device: torch.device,
    *,
    compiled: bool,
    bucket: int | None,
    backend: str = "inductor",
) -> dict[str, Any]:
    torch._dynamo.reset()
    if compiled:
        causal_lm(model).model.compile(backend=backend)
    before = graphs_compiled()
    try:
        started = time.perf_counter()
        common.training_step(model, batches[0], config, device, bucket=bucket)
        common.synchronize(device)
        first = time.perf_counter() - started
        after_first = graphs_compiled()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        for groups in batches[1:]:
            common.training_step(model, groups, config, device, bucket=bucket)
        common.synchronize(device)
        seconds = time.perf_counter() - started
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        return {"status": "oom"}
    except Exception as error:  # a failed compilation is a result to report
        return {"status": f"error: {type(error).__name__}"}
    tokens = sum(len(e) for groups in batches[1:] for group in groups for e in group)
    peak = torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else 0.0
    return {
        "status": "ok",
        "steps": len(batches) - 1,
        "first_step_seconds": round(first, 3),
        "seconds": round(seconds, 3),
        "tokens_per_second": round(tokens / seconds),
        "peak_memory_gib": round(peak, 3),
        "graphs_first_step": after_first - before,
        "graphs_later_steps": graphs_compiled() - after_first,
    }


def profile(
    step: Callable[[], object], device: torch.device, out: Path, *, steps: int = 3, top: int = 15
) -> list[dict[str, Any]]:
    """Save a Chrome trace and return the operators with the most self time."""
    activities = [torch.profiler.ProfilerActivity.CPU]
    if device.type == "cuda":
        activities.append(torch.profiler.ProfilerActivity.CUDA)
    step()
    with torch.profiler.profile(activities=activities, profile_memory=True) as prof:
        for _ in range(steps):
            step()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    prof.export_chrome_trace(str(out / "trace.json"))
    key = "self_device_time_total" if device.type == "cuda" else "self_cpu_time_total"
    # An operator carries the time of the kernels it launched, so listing the
    # kernel events as well would count that time twice.
    operators = [e for e in prof.key_averages() if e.device_type == DeviceType.CPU]
    events = sorted(operators, key=lambda e: getattr(e, key), reverse=True)
    total = sum(getattr(e, key) for e in events) or 1
    return [
        {
            "operator": event.key,
            "calls": event.count,
            "self_ms": round(getattr(event, key) / 1000, 2),
            "share": round(getattr(event, key) / total, 4),
            **common.environment(),
        }
        for event in events[:top]
    ]


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="a training subset parquet")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=21)
    args = parser.parse_args(argv)
    device = get_device()
    config = common.bench_config("full")
    batches = global_batches(load_examples(args.data), config, args.steps)

    def fresh() -> nn.Module:
        return prepare_model(load_base(config, device), config)

    step = partial(common.training_step, fresh(), batches[0], config, device)
    ops = profile(step, device, args.out)
    del step
    write_csv(args.out / "profile_ops.csv", ops)
    rows = []
    for mode, (compiled, bucket) in MODES.items():
        result = run_mode(fresh(), batches, config, device, compiled=compiled, bucket=bucket)
        rows.append({"compile": mode, "bucket": bucket or "", **result, **common.environment()})
        write_csv(args.out / "compile.csv", rows)
        if device.type == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
