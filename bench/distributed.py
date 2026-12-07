"""DDP and FSDP scaling of full fine-tuning steps; the study itself uses one GPU.

Run under torchrun once per GPU count, one process first:

    torchrun --nproc_per_node=N -m bench.distributed --data SUBSET --out DIR

Scaling is weak: every GPU processes the same number of micro-batches per step,
so efficiency is throughput_N / (N x throughput_1).
"""

import argparse
import contextlib
import json
import os
import subprocess
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
from torch import nn
from torch.autograd import DeviceType
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import FSDPModule, fully_shard
from torch.nn.parallel import DistributedDataParallel

from bench import common
from bench.compile import global_batches
from scripts.tables import read_csv, write_csv
from src.train.config import TrainConfig
from src.train.data import Example, MicroBatch, collate_packed, load_examples
from src.train.loss import IGNORE_INDEX, chunked_cross_entropy
from src.train.model import causal_lm, hidden_states, load_base, prepare_model

# (method, when gradients are communicated within an accumulation step)
SINGLE = [("single", "none")]
PARALLEL = [
    ("ddp", "once"),
    ("ddp", "every_micro_batch"),
    ("ddp", "never"),
    ("fsdp", "once"),
    ("fsdp", "every_micro_batch"),
]


class TrainingLoss(nn.Module):
    """The training loss as one forward, which the parallel wrappers need."""

    def __init__(self, model: nn.Module, chunk_size: int) -> None:
        super().__init__()
        self.model = model
        self.chunk_size = chunk_size

    def forward(self, input_ids, position_ids, labels, normalizer: int) -> torch.Tensor:
        device = input_ids.device
        batch = MicroBatch(input_ids, position_ids, labels, None)
        with common.autocast(device):
            hidden = hidden_states(self.model, batch)
        if device.type == "cuda":
            hidden = hidden.to(torch.bfloat16)
        head = causal_lm(self.model).lm_head.weight
        return chunked_cross_entropy(
            hidden, head, labels, normalizer=normalizer, chunk_size=self.chunk_size
        )


def wrap(model: nn.Module, method: str, config: TrainConfig, device: torch.device) -> nn.Module:
    module = TrainingLoss(model, config.loss_chunk_size)
    if method == "ddp":
        ids = [device.index] if device.type == "cuda" else None
        return DistributedDataParallel(module, device_ids=ids)
    if method == "fsdp":
        mesh = init_device_mesh(device.type, (dist.get_world_size(),))
        for layer in causal_lm(model).model.layers:
            fully_shard(layer, mesh=mesh)
        fully_shard(module, mesh=mesh)
        if device.type == "cpu":
            # With gloo the default averaging reduction returned the sum.
            for part in module.modules():
                if isinstance(part, FSDPModule):
                    part.set_force_sum_reduction_for_comms(True)
    return module


def accumulate(
    module: nn.Module,
    method: str,
    sync: str,
    micro_batches: Sequence[MicroBatch],
    device: torch.device,
) -> float:
    """Forward and backward of one optimizer step; returns the global mean loss."""
    world = dist.get_world_size()
    module.zero_grad(set_to_none=True)
    tokens = torch.tensor(
        sum(int((b.labels != IGNORE_INDEX).sum()) for b in micro_batches), device=device
    )
    dist.all_reduce(tokens)
    total = torch.zeros((), device=device)
    for index, batch in enumerate(micro_batches):
        last = index == len(micro_batches) - 1
        communicate = sync == "every_micro_batch" or (sync == "once" and last)
        context = contextlib.nullcontext()
        if method == "ddp" and not communicate:
            context = module.no_sync()
        if method == "fsdp":
            module.set_requires_gradient_sync(communicate)
            module.set_is_last_backward(last)
        with context:
            batch = batch.to(device)
            loss = module(batch.input_ids, batch.position_ids, batch.labels, int(tokens))
            # Both wrappers average gradients over ranks; the loss is a sum.
            (loss * (world if method != "single" else 1)).backward()
        total += loss.detach()
    dist.all_reduce(total)
    return total.item()


def rank_steps(
    examples: Sequence[Example], config: TrainConfig, *, steps: int, per_step: int
) -> list[list[MicroBatch]]:
    """This rank's micro-batches: the same number for every rank and step."""
    rank, world = dist.get_rank(), dist.get_world_size()
    needed = steps * per_step * world
    count = needed
    while True:
        groups = [g for batch in global_batches(examples, config, count) for g in batch]
        if len(groups) >= needed:
            break
        count *= 2
    mine = groups[:needed][rank::world]
    return [
        [collate_packed(g) for g in mine[start : start + per_step]]
        for start in range(0, len(mine), per_step)
    ]


def nccl_share(step: Callable[[], object], device: torch.device) -> float | str:
    """Device time of NCCL kernels relative to the step's wall time."""
    if device.type != "cuda":
        return ""
    activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    with torch.profiler.profile(activities=activities) as prof:
        started = time.perf_counter()
        step()
        common.synchronize(device)
        wall = time.perf_counter() - started
    spent = sum(
        e.self_device_time_total
        for e in prof.key_averages()
        if e.device_type == DeviceType.CUDA and "ncclDevKernel" in e.key
    )
    return round(spent / 1e6 / wall, 4) if spent else ""


def measure_method(
    model: nn.Module,
    method: str,
    sync: str,
    steps: Sequence[Sequence[MicroBatch]],
    config: TrainConfig,
    device: torch.device,
    *,
    warmup: int,
) -> dict[str, Any]:
    module = wrap(model, method, config, device)
    for micro_batches in steps[:warmup]:
        accumulate(module, method, sync, micro_batches, device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    dist.barrier()
    started = time.perf_counter()
    for micro_batches in steps[warmup:]:
        accumulate(module, method, sync, micro_batches, device)
    common.synchronize(device)
    dist.barrier()
    seconds = time.perf_counter() - started
    tokens = torch.tensor(
        sum(b.input_ids.numel() for step in steps[warmup:] for b in step), device=device
    )
    dist.all_reduce(tokens)
    peak = torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else 0.0
    peak = torch.tensor(peak, device=device)
    dist.all_reduce(peak, op=dist.ReduceOp.MAX)
    share = nccl_share(lambda: accumulate(module, method, sync, steps[-1], device), device)
    return {
        "method": method,
        "gradient_sync": sync,
        "world_size": dist.get_world_size(),
        "steps": len(steps) - warmup,
        "micro_batches_per_step": len(steps[0]),
        "seconds": round(seconds, 3),
        "tokens_per_second": round(tokens.item() / seconds),
        "peak_memory_gib": round(peak.item(), 3),
        "nccl_share": share,
    }


def add_efficiency(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    single = [float(r["tokens_per_second"]) for r in rows if r["method"] == "single"]
    for row in rows:
        row["efficiency"] = ""
        if single:
            ideal = int(row["world_size"]) * single[-1]
            row["efficiency"] = round(float(row["tokens_per_second"]) / ideal, 4)
    return rows


def run(
    loader: Callable[[], nn.Module],
    examples: Sequence[Example],
    config: TrainConfig,
    device: torch.device,
    out: Path,
    *,
    steps: int = 12,
    per_step: int = 3,
    warmup: int = 2,
) -> None:
    out = Path(out)
    plan = SINGLE if dist.get_world_size() == 1 else PARALLEL
    batches = rank_steps(examples, config, steps=steps, per_step=per_step)
    for method, sync in plan:
        row = (
            measure_method(loader(), method, sync, batches, config, device, warmup=warmup)
            | common.environment()
        )
        if dist.get_rank() == 0:
            path = out / "distributed.csv"
            previous = read_csv(path) if path.exists() else []
            write_csv(path, add_efficiency([*previous, row]))
        if device.type == "cuda":
            torch.cuda.empty_cache()


def record_topology(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    done = subprocess.run(["nvidia-smi", "topo", "-m"], capture_output=True, text=True)
    (out / "topology.txt").write_text(done.stdout, encoding="utf-8")
    settings = {k: v for k, v in os.environ.items() if k.startswith("NCCL_")}
    (out / "nccl_env.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="a training subset parquet")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    local = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    device = torch.device("cuda", local)
    dist.init_process_group("nccl")
    config = common.bench_config("full")
    if dist.get_rank() == 0:
        record_topology(args.out)

    def loader() -> nn.Module:
        return prepare_model(load_base(config, device), config)

    run(loader, load_examples(args.data), config, device, args.out)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
