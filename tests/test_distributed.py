"""DDP and FSDP on two processes against the single-process training loss.

Tolerances: 1e-4 relative on CPU; 2e-2 on GPUs, where the forward runs in bf16.
"""

import os
import socket
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from bench import common
from scripts.tables import read_csv
from src.train.loop import _batch_loss
from src.train.model import prepare_model
from tests.tiny import tiny_examples, tiny_model

REPO = Path(__file__).resolve().parents[1]

# torch 2.8 torchrun on Windows asks for libuv, which its build does not have.
pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="torchrun needs Linux")


def torchrun(processes: int, out: Path) -> None:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    command = [sys.executable, "-m", "torch.distributed.run", "--master_addr=127.0.0.1"]
    command += [f"--master_port={port}", f"--nproc_per_node={processes}"]
    command += ["-m", "tests.ddp_worker", str(out)]
    # Gloo picks a network interface from the host name; loopback is always there.
    environment = {"GLOO_SOCKET_IFNAME": "lo"} | os.environ | {"OMP_NUM_THREADS": "1"}
    done = subprocess.run(
        command, cwd=REPO, env=environment, capture_output=True, text=True, timeout=600
    )
    assert done.returncode == 0, done.stderr[-4000:]


@pytest.fixture(scope="module")
def outputs(tmp_path_factory):
    out = tmp_path_factory.mktemp("distributed")
    torchrun(1, out)
    torchrun(2, out)
    return out


def test_parallel_loss_and_gradients_equal_one_process(outputs):
    config = common.bench_config("full", "attention=sdpa")
    model = prepare_model(tiny_model(), config)
    gpus = torch.cuda.device_count() >= 2
    device = torch.device("cuda" if gpus else "cpu")
    model.to(device)
    loss = _batch_loss(model, tiny_examples(8), config, device, max_tokens=1000, backward=True)
    rtol, atol = (2e-2, 1e-3) if gpus else (1e-4, 1e-6)
    results = torch.load(outputs / "gradients.pt", weights_only=True)
    assert set(results) == {
        "ddp:once",
        "ddp:every_micro_batch",
        "fsdp:once",
        "fsdp:every_micro_batch",
    }
    for name, (value, grads) in results.items():
        assert value == pytest.approx(loss, rel=rtol / 10), name
        for parameter_name, parameter in model.named_parameters():
            torch.testing.assert_close(
                grads[parameter_name],
                parameter.grad.cpu(),
                rtol=rtol,
                atol=atol,
                msg=f"{name} {parameter_name}",
            )


def test_rows_carry_efficiency_relative_to_one_process(outputs):
    rows = read_csv(outputs / "distributed.csv")
    assert [(r["method"], r["world_size"]) for r in rows][0] == ("single", "1")
    assert len(rows) == 6
    assert float(rows[0]["efficiency"]) == 1.0
    for row in rows[1:]:
        ideal = 2 * float(rows[0]["tokens_per_second"])
        assert float(row["efficiency"]) == pytest.approx(
            float(row["tokens_per_second"]) / ideal, abs=1e-3
        )
