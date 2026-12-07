"""Tokenize one training example: prompt, trace and the end-of-turn token."""

from typing import Any

from src.data.template import encode_prompt

END_OF_TURN = "<|im_end|>"


def encode_example(tokenizer: Any, problem: str, trace: str) -> tuple[list[int], int]:
    """Return (input_ids, prompt_length); everything after the prompt is a target."""
    prompt = encode_prompt(tokenizer, problem)
    response = tokenizer.encode(trace, add_special_tokens=False)
    end = tokenizer.convert_tokens_to_ids(END_OF_TURN)
    return [*prompt, *response, end], len(prompt)
