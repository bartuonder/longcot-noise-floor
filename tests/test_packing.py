"""Packed, padded and one-by-one paths must give the same loss and gradients."""

import pytest
import torch

from src.train.data import collate_packed, collate_padded
from src.train.loss import chunked_cross_entropy
from src.train.model import hidden_states
from tests.tiny import tiny_examples, tiny_model

EXAMPLES = tiny_examples(5)
TOKENS = sum(e.target_tokens for e in EXAMPLES)


def loss_and_grads(batches):
    model = tiny_model().double()
    total = 0.0
    for batch in batches:
        loss = chunked_cross_entropy(
            hidden_states(model, batch),
            model.lm_head.weight,
            batch.labels,
            normalizer=TOKENS,
            chunk_size=7,
        )
        loss.backward()
        total += loss.item()
    return total, {name: p.grad for name, p in model.named_parameters()}


@pytest.mark.parametrize("collate", [collate_packed, collate_padded])
def test_batched_paths_match_single_sequences(collate):
    expected_loss, expected = loss_and_grads([collate_padded([e]) for e in EXAMPLES])
    loss, grads = loss_and_grads([collate(EXAMPLES)])
    assert loss == pytest.approx(expected_loss, rel=1e-6)
    for name, grad in grads.items():
        torch.testing.assert_close(grad, expected[name], rtol=1e-5, atol=1e-7, msg=name)


def test_loss_matches_the_library_head():
    model = tiny_model().double()
    batch = collate_padded(EXAMPLES[:1])
    logits = model(batch.input_ids).logits[0].float()
    expected = torch.nn.functional.cross_entropy(logits, batch.labels[0])
    actual = chunked_cross_entropy(
        hidden_states(model, batch),
        model.lm_head.weight,
        batch.labels,
        normalizer=EXAMPLES[0].target_tokens,
    )
    assert actual.item() == pytest.approx(expected.item(), rel=1e-5)
