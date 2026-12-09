"""Started by torchrun from test_distributed.py with a tiny model.

Uses CPU and gloo, or NCCL when there is one GPU per process.
"""

import gc
import os
import sys
from pathlib import Path

import torch
import torch.distributed as dist

from bench import common, distributed
from src.train.data import collate_packed
from src.train.model import prepare_model
from tests.tiny import tiny_examples, tiny_model


def select_device() -> torch.device:
    if torch.cuda.device_count() < int(os.environ["WORLD_SIZE"]):
        return torch.device("cpu")
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    return device


def build(config, device):
    return prepare_model(tiny_model().to(device), config)


def gradients(model) -> dict[str, torch.Tensor]:
    result = {}
    for name, parameter in model.named_parameters():
        grad = parameter.grad
        # FSDP keeps sharded gradients; gathering them is a collective call.
        grad = grad.full_tensor() if hasattr(grad, "full_tensor") else grad
        result[name] = grad.cpu().clone()
    return result


def main(out: Path) -> None:
    device = select_device()
    dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    config = common.bench_config("full", "attention=sdpa", "micro_batch_tokens=100")
    distributed.run(
        lambda: build(config, device),
        tiny_examples(32),
        config,
        device,
        out,
        steps=3,
        per_step=2,
        warmup=1,
    )
    if dist.get_world_size() > 1:
        # One fixed global batch of 8 examples, two micro-batches per rank.
        examples = tiny_examples(8)
        groups = [examples[i : i + 2] for i in range(0, 8, 2)]
        mine = [collate_packed(g) for g in groups[dist.get_rank() :: dist.get_world_size()]]
        results = {}
        for method, sync in distributed.PARALLEL:
            if sync == "never":
                continue
            model = build(config, device)
            module = distributed.wrap(model, method, config, device)
            loss = distributed.accumulate(module, method, sync, mine, device)
            results[f"{method}:{sync}"] = (loss, gradients(model))
        if dist.get_rank() == 0:
            torch.save(results, out / "gradients.pt")
    # Free the wrapped modules first, then wait for the other rank, so that no
    # communication thread is still running when the process group goes away.
    gc.collect()
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main(Path(sys.argv[1]))
