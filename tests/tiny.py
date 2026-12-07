"""A two-layer random Qwen2 and synthetic data; nothing is downloaded."""

import numpy as np
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from src.train.data import Example

VOCAB = 97


def tiny_model(seed: int = 0, attention: str = "sdpa") -> Qwen2ForCausalLM:
    torch.manual_seed(seed)
    config = Qwen2Config(
        vocab_size=VOCAB,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        tie_word_embeddings=True,
        attn_implementation=attention,
    )
    return Qwen2ForCausalLM(config)


def tiny_examples(count: int = 16, seed: int = 0) -> list[Example]:
    rng = np.random.default_rng(seed)
    examples = []
    for _ in range(count):
        length = int(rng.integers(8, 24))
        examples.append(Example(rng.integers(1, VOCAB, length), int(rng.integers(3, 6))))
    return examples
