"""Preregistered answer extraction and symbolic grading."""

from math_verify import ExprExtractionConfig, LatexExtractionConfig, parse, verify

THINK_OPEN = "<think>"
THINK_CLOSE = "</think>"
BOXED = "\\boxed{"

_TARGETS = (LatexExtractionConfig(), ExprExtractionConfig())


def _closing_brace(text: str, start: int) -> int | None:
    depth, index = 1, start
    while index < len(text):
        char = text[index]
        if char == "\\":
            index += 2
            continue
        depth += {"{": 1, "}": -1}.get(char, 0)
        if depth == 0:
            return index
        index += 1
    return None


def last_boxed(text: str) -> str | None:
    """Return the content of the last complete `\\boxed{...}`."""
    position = len(text)
    while (position := text.rfind(BOXED, 0, position)) != -1:
        start = position + len(BOXED)
        end = _closing_brace(text, start)
        if end is not None:
            return text[start:end]
    return None


def extract_answer(text: str, *, lenient: bool = False) -> str | None:
    """Apply the strict rule: only the part after the think block counts."""
    if not lenient:
        if THINK_CLOSE in text:
            text = text.rsplit(THINK_CLOSE, 1)[1]
        elif THINK_OPEN in text:
            return None
    return last_boxed(text)


def parse_expression(expression: str) -> list:
    # Timeouts are enforced per item by the grading pool, not inside the library.
    return parse(f"{BOXED}{expression}}}", extraction_config=_TARGETS, parsing_timeout=None)


def grade(gold: str, answer: str) -> str:
    """Return `correct`, `wrong` or `unparsable_gold`."""
    parsed_gold = parse_expression(gold)
    if not parsed_gold:
        return "unparsable_gold"
    parsed_answer = parse_expression(answer)
    if parsed_answer and verify(parsed_gold, parsed_answer, timeout_seconds=None):
        return "correct"
    return "wrong"
