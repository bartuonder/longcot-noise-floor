import pytest
import torch
import torch.nn.functional as F

from src.train.loss import IGNORE_INDEX, chunked_cross_entropy

VOCAB, HIDDEN, LENGTH = 53, 16, 40


def inputs(dtype=torch.float64, ignored=0.3, seed=0):
    generator = torch.Generator().manual_seed(seed)
    hidden = torch.randn(2, LENGTH, HIDDEN, generator=generator).to(dtype)
    weight = torch.randn(VOCAB, HIDDEN, generator=generator).to(dtype)
    labels = torch.randint(VOCAB, (2, LENGTH), generator=generator)
    labels[torch.rand(2, LENGTH, generator=generator) < ignored] = IGNORE_INDEX
    return hidden, weight, labels


def reference(hidden, weight, labels, normalizer):
    logits = (hidden @ weight.T).float().reshape(-1, VOCAB)
    return (
        F.cross_entropy(logits, labels.reshape(-1), ignore_index=IGNORE_INDEX, reduction="sum")
        / normalizer
    )


def run(function, hidden, weight, labels, **kwargs):
    hidden, weight = hidden.clone().requires_grad_(), weight.clone().requires_grad_()
    loss = function(hidden, weight, labels, **kwargs)
    loss.backward()
    return loss.detach(), hidden.grad, weight.grad


@pytest.mark.parametrize("chunk_size", [1, 7, 80, 1000])
def test_matches_reference_loss_and_gradients(chunk_size):
    hidden, weight, labels = inputs(torch.float32)
    expected = run(reference, hidden, weight, labels, normalizer=11)
    actual = run(
        chunked_cross_entropy, hidden, weight, labels, normalizer=11, chunk_size=chunk_size
    )
    for got, want in zip(actual, expected, strict=True):
        torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-6)


def test_bfloat16_hidden_with_float32_weight():
    # Loose tolerance: bf16 matmuls carry about three significant digits.
    hidden, weight, labels = inputs(torch.float32)
    low = hidden.to(torch.bfloat16)
    expected = run(reference, low.float(), weight, labels, normalizer=11)
    actual = run(chunked_cross_entropy, low, weight, labels, normalizer=11, chunk_size=9)
    assert actual[1].dtype == torch.bfloat16 and actual[2].dtype == torch.float32
    for got, want in zip(actual, expected, strict=True):
        torch.testing.assert_close(got.float(), want, rtol=3e-2, atol=3e-2)


def test_frozen_weight_gets_no_gradient():
    hidden, weight, labels = inputs()
    hidden.requires_grad_()
    chunked_cross_entropy(hidden, weight, labels, normalizer=5).backward()
    assert weight.grad is None and hidden.grad is not None


def test_ignored_positions_get_zero_gradient():
    hidden, weight, labels = inputs()
    _, hidden_grad, _ = run(chunked_cross_entropy, hidden, weight, labels, normalizer=5)
    assert torch.all(hidden_grad[labels == IGNORE_INDEX] == 0)


def test_everything_ignored():
    hidden, weight, labels = inputs(ignored=1.1)
    loss, hidden_grad, weight_grad = run(
        chunked_cross_entropy, hidden, weight, labels, normalizer=1
    )
    assert loss == 0 and torch.all(hidden_grad == 0) and torch.all(weight_grad == 0)


def test_gradient_scaling_follows_the_graph():
    hidden, weight, labels = inputs(torch.float32)
    once = run(chunked_cross_entropy, hidden, weight, labels, normalizer=4)

    def doubled(*args, **kwargs):
        return 2 * chunked_cross_entropy(*args, **kwargs)

    twice = run(doubled, hidden, weight, labels, normalizer=4)
    torch.testing.assert_close(twice[1], 2 * once[1])
    torch.testing.assert_close(twice[2], 2 * once[2])
