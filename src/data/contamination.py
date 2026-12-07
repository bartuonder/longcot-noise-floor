"""Find training problems that duplicate a benchmark problem."""

from collections.abc import Sequence

from rapidfuzz import fuzz, process

from src.data.select import normalize

NGRAM = 5
JACCARD_THRESHOLD = 0.5
RATIO_THRESHOLD = 90.0  # percent


def word_ngrams(text: str, size: int = NGRAM) -> set[tuple[str, ...]]:
    words = text.split()
    return {tuple(words[i : i + size]) for i in range(len(words) - size + 1)}


def jaccard(left: set, right: set) -> float:
    union = len(left | right)
    return len(left & right) / union if union else 0.0


def find_matches(problems: Sequence[str], benchmark: Sequence[str]) -> dict[int, str]:
    """Map the index of each contaminated problem to the rule that caught it."""
    texts = [normalize(p) for p in problems]
    targets = [normalize(b) for b in benchmark]
    exact = set(targets)
    grams = [word_ngrams(t) for t in targets]
    index: dict[tuple[str, ...], list[int]] = {}
    for number, target in enumerate(grams):
        for gram in target:
            index.setdefault(gram, []).append(number)

    matches: dict[int, str] = {}
    for position, text in enumerate(texts):
        if text in exact:
            matches[position] = "exact"
            continue
        own = word_ngrams(text)
        candidates = {number for gram in own for number in index.get(gram, ())}
        if any(jaccard(own, grams[n]) >= JACCARD_THRESHOLD for n in candidates):
            matches[position] = "ngram"

    rest = [i for i in range(len(texts)) if i not in matches]
    for start in range(0, len(rest), 5000):
        block = rest[start : start + 5000]
        scores = process.cdist(
            [texts[i] for i in block],
            targets,
            scorer=fuzz.ratio,
            score_cutoff=RATIO_THRESHOLD,
            workers=-1,
        )
        for position, row in zip(block, scores, strict=True):
            if row.any():
                matches[position] = "ratio"
    return matches
