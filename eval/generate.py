"""Generator interface shared by the vLLM backend and the test stub."""

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import Protocol

END_TOKEN_IDS = (151645, 151643)  # <|im_end|> and <|endoftext|>


@dataclass(frozen=True)
class Sampling:
    temperature: float = 0.6
    top_p: float = 0.95
    max_new_tokens: int = 16384


@dataclass(frozen=True)
class Request:
    question_id: str
    sample_index: int
    seed: int
    prompt_ids: list[int]


@dataclass(frozen=True)
class Completion:
    token_ids: list[int]
    text: str
    finish_reason: str  # "stop" (end token produced) or "length"


class Generator(Protocol):
    def generate(self, requests: Sequence[Request]) -> Iterator[tuple[Request, Completion]]:
        """Yield each request with its completion as soon as it finishes."""


class StubGenerator:
    """Deterministic stand-in for tests; `reply` maps a request to a completion."""

    def __init__(self, reply: Callable[[Request], Completion]) -> None:
        self.reply = reply

    def generate(self, requests: Sequence[Request]) -> Iterator[tuple[Request, Completion]]:
        for request in requests:
            yield request, self.reply(request)
