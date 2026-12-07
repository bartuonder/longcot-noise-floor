"""The Triton kernel against the PyTorch reference.

Without a GPU the kernel runs in Triton's interpreter, which checks its logic;
Triton is only installable on Linux. Tolerances: fp32 1e-5 relative on the loss
and 1e-6 absolute on gradients; bf16 1e-2 relative on both.
"""

import os

import pytest
import torch
import torch.nn.functional as F

if not torch.cuda.is_available():
    os.environ["TRITON_INTERPRET"] = "1"
pytest.importorskip("triton")

from src.kernels.fused_linear_cross_entropy import fused_linear_cross_entropy  # noqa: E402
from src.train.loss import IGNORE_INDEX, chunked_cross_entropy  # noqa: E402

DEVICES = (
    ["cpu"] if not torch.cuda.is_available() else [pytest.param("cuda", marks=pytest.mark.gpu)]
)


def problem(rows, vocab, device, dtype, *, ignore=0.25, seed=0):
    generator = torch.Generator().manual_seed(seed)
    hidden = torch.randn(rows, 16, generator=generator).to(device, dtype)
    weight = torch.randn(vocab, 16, generator=generator).to(device, dtype)
    labels = torch.randint(0, vocab, (rows,), generator=generator)
    labels[torch.rand(rows, generator=generator) < ignore] = IGNORE_INDEX
    return hidden, weight, labels.to(device)


def losses_and_gradients(function, hidden, weight, labels, **options):
    hidden = hidden.clone().requires_grad_()
    weight = weight.clone().requires_grad_()
    loss = function(hidden, weight, labels, normalizer=7, **options)
    (loss * 3).backward()
    return loss.detach(), hidden.grad, weight.grad


def assert_matches(device, dtype, rows, vocab, *, chunk=8, block=32, ignore=0.25):
    hidden, weight, labels = problem(rows, vocab, device, dtype, ignore=ignore)
    ours = losses_and_gradients(
        fused_linear_cross_entropy, hidden, weight, labels, chunk_size=chunk, max_block=block
    )
    reference = losses_and_gradients(
        chunked_cross_entropy, hidden, weight, labels, chunk_size=chunk
    )
    rtol, atol = (1e-5, 1e-6) if dtype == torch.float32 else (1e-2, 1e-2)
    torch.testing.assert_close(ours[0], reference[0], rtol=rtol, atol=atol)
    for mine, wanted in zip(ours[1:], reference[1:], strict=True):
        torch.testing.assert_close(mine, wanted, rtol=rtol, atol=atol)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_matches_the_reference(device, dtype):
    assert_matches(device, dtype, rows=37, vocab=64)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("vocab", [3, 31, 33, 97])
def test_vocabulary_not_a_multiple_of_the_block(device, vocab):
    assert_matches(device, torch.float32, rows=11, vocab=vocab)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("rows", [1, 2, 8, 9])
def test_small_and_uneven_row_counts(device, rows):
    assert_matches(device, torch.float32, rows=rows, vocab=40, ignore=0.0)


@pytest.mark.parametrize("device", DEVICES)
def test_everything_ignored_gives_zero_loss_and_gradients(device):
    hidden, weight, labels = problem(10, 50, device, torch.float32, ignore=1.0)
    loss, hidden_grad, weight_grad = losses_and_gradients(
        fused_linear_cross_entropy, hidden, weight, labels
    )
    assert loss.item() == 0
    assert not hidden_grad.any() and not weight_grad.any()


@pytest.mark.parametrize("device", DEVICES)
def test_large_logits_do_not_overflow(device):
    hidden, weight, labels = problem(6, 40, device, torch.float32, ignore=0.0)
    loss, hidden_grad, _ = losses_and_gradients(
        fused_linear_cross_entropy, hidden * 100, weight, labels, max_block=8
    )
    expected = F.cross_entropy((hidden * 100) @ weight.T, labels, reduction="sum") / 7
    torch.testing.assert_close(loss, expected, rtol=1e-5, atol=0)
    assert torch.isfinite(hidden_grad).all()


@pytest.mark.parametrize("device", DEVICES)
def test_frozen_weight_gets_no_gradient(device):
    hidden, weight, labels = problem(9, 40, device, torch.float32)
    hidden.requires_grad_()
    fused_linear_cross_entropy(hidden, weight, labels, normalizer=5).backward()
    assert weight.grad is None and hidden.grad is not None


@pytest.mark.parametrize("device", DEVICES)
def test_tied_embedding_receives_both_gradients(device):
    labels = torch.tensor([3, 1, IGNORE_INDEX, 4], device=device)
    tokens = torch.tensor([1, 2, 3, 4], device=device)
    grads = []
    for function in (fused_linear_cross_entropy, chunked_cross_entropy):
        torch.manual_seed(0)
        embedding = torch.nn.Embedding(8, 16).to(device)
        function(embedding(tokens), embedding.weight, labels, normalizer=3).backward()
        grads.append(embedding.weight.grad)
    torch.testing.assert_close(*grads, rtol=1e-5, atol=1e-6)
