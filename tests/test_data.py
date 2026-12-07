import pytest
import torch

from src.train.data import (
    Example,
    batch_indices,
    block_diagonal_mask,
    collate_packed,
    collate_padded,
    group_by_tokens,
    shifted_labels,
)
from src.train.loss import IGNORE_INDEX
from tests.tiny import tiny_examples

I = IGNORE_INDEX  # noqa: E741


def test_labels_cover_exactly_the_response_including_the_end_token():
    example = Example([10, 11, 12, 20, 21, 99], prompt_length=3)
    assert shifted_labels(example).tolist() == [I, I, 20, 21, 99, I]
    assert example.target_tokens == 3


def test_packed_batch_restarts_positions_and_never_predicts_across_sequences():
    batch = collate_packed([Example([1, 2, 3], 2), Example([4, 5], 1)])
    assert batch.input_ids.tolist() == [[1, 2, 3, 4, 5]]
    assert batch.position_ids.tolist() == [[0, 1, 2, 0, 1]]
    assert batch.labels.tolist() == [[I, 3, I, 5, I]]
    assert batch.attention_mask is None


def test_block_diagonal_mask_isolates_sequences():
    mask = block_diagonal_mask(torch.tensor([[0, 1, 0, 1]]))
    assert mask[0, 0].int().tolist() == [
        [1, 0, 0, 0],
        [1, 1, 0, 0],
        [0, 0, 1, 0],
        [0, 0, 1, 1],
    ]


def test_padded_batch():
    batch = collate_padded([Example([1, 2, 3], 2), Example([4, 5], 1)])
    assert batch.attention_mask.tolist() == [[1, 1, 1], [1, 1, 0]]
    assert batch.labels.tolist() == [[I, 3, I], [5, I, I]]


@pytest.mark.parametrize("padded", [False, True])
def test_grouping_keeps_every_example_within_the_cap(padded):
    examples = tiny_examples(32)
    groups = group_by_tokens(examples, 60, padded=padded)
    assert sorted(map(id, sum(groups, []))) == sorted(map(id, examples))
    for group in groups:
        size = len(group) * max(map(len, group)) if padded else sum(map(len, group))
        assert size <= 60


def test_oversized_example_is_an_error():
    with pytest.raises(ValueError):
        group_by_tokens([Example(list(range(10)), 2)], 8, padded=False)


def test_batch_order_is_deterministic_and_covers_each_epoch():
    def epoch(number, seed):
        steps = [
            batch_indices(number * 4 + s, dataset_size=32, batch_size=8, seed=seed)
            for s in range(4)
        ]
        assert {e for e, _ in steps} == {number}
        return sum((indices for _, indices in steps), [])

    assert sorted(epoch(0, 1)) == list(range(32))
    assert epoch(0, 1) == epoch(0, 1)
    assert epoch(0, 1) != epoch(1, 1)
    assert epoch(0, 1) != epoch(0, 2)
