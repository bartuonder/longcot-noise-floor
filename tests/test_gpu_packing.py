"""FlashAttention-2 varlen packing against one sequence at a time (pod only)."""

import pytest
import torch

from src.train.data import collate_packed
from src.train.loss import chunked_cross_entropy
from src.train.model import causal_lm, hidden_states
from tests.tiny import tiny_examples, tiny_model

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU"),
]


def loss_and_gradients(model, groups):
    model.zero_grad(set_to_none=True)
    total_targets = sum(e.target_tokens for group in groups for e in group)
    head = causal_lm(model).lm_head.weight
    total = 0.0
    for group in groups:
        batch = collate_packed(group).to(torch.device("cuda"))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            hidden = hidden_states(model, batch)
        loss = chunked_cross_entropy(
            hidden.float(), head, batch.labels, normalizer=total_targets, chunk_size=11
        )
        loss.backward()
        total += loss.item()
    return total, {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}


def test_packed_flash_attention_matches_single_sequences():
    pytest.importorskip("flash_attn")
    model = tiny_model(0, attention="flash_attention_2").cuda().train()
    examples = tiny_examples(5, seed=4)
    packed_loss, packed = loss_and_gradients(model, [examples])
    single_loss, single = loss_and_gradients(model, [[e] for e in examples])
    # bf16 compute: agreement is to rounding, not bit for bit.
    assert packed_loss == pytest.approx(single_loss, rel=2e-3)
    assert packed.keys() == single.keys()
    for name, gradient in packed.items():
        difference = (gradient - single[name]).norm() / single[name].norm().clamp_min(1e-6)
        assert difference < 2e-2, name
