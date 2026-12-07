"""Preregistered prompt, identical for training and evaluation."""

import hashlib
from typing import Any

USER_SUFFIX = "\n\nPlease reason step by step, and put your final answer within \\boxed{}."


def user_messages(problem: str) -> list[dict[str, str]]:
    # The Qwen2.5 chat template adds its default system prompt by itself.
    return [{"role": "user", "content": problem + USER_SUFFIX}]


def encode_prompt(tokenizer: Any, problem: str) -> list[int]:
    return tokenizer.apply_chat_template(
        user_messages(problem), tokenize=True, add_generation_prompt=True
    )


def template_hash(tokenizer: Any) -> str:
    text = tokenizer.chat_template + USER_SUFFIX
    return hashlib.sha256(text.encode()).hexdigest()
