"""How often a response graded correct names more than one boxed value in its final part.

The grader takes the last `\boxed{}` after the closing think tag. If that part holds several
different boxed values, the last one is not the only candidate for the answer. The count here
is an upper bound on that uncertainty, not a false-positive rate: values are compared as text
without spaces (`1/2` and `\frac{1}{2}` count as different), and a response with several values
may still commit to the last one.

    python -m scripts.report.boxed [--runs results/runs] [--out results/analysis]
"""

import argparse
import json
from collections.abc import Iterator, Sequence
from pathlib import Path

from eval.verifier import BOXED, THINK_CLOSE, _closing_brace
from scripts.tables import write_csv

RUNS = ("base-0.5b",) + tuple(
    f"{method}-d{d}-t{t}" for method in ("full", "lora") for d in (1, 2, 3) for t in (1, 2)
)


def final_part(text: str) -> str:
    """The part the grader reads: after the last closing think tag, else the whole text."""
    return text.rsplit(THINK_CLOSE, 1)[1] if THINK_CLOSE in text else text


def boxed_values(text: str) -> list[str]:
    values, position = [], 0
    while (position := text.find(BOXED, position)) != -1:
        start = position + len(BOXED)
        end = _closing_brace(text, start)
        if end is not None:
            values.append("".join(text[start:end].split()))
        position = start
    return values


def is_multi(text: str) -> bool:
    return len(set(boxed_values(final_part(text)))) > 1


def generations(runs: Path, run: str) -> Path:
    folder = "base-eval" if run == "base-0.5b" else run
    return runs / folder / "generations" / run / "math500.jsonl"


def rows(runs: Path) -> Iterator[dict[str, object]]:
    for run in RUNS:
        path = generations(runs, run)
        if not path.exists():
            continue
        correct = multi = 0
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                if row["grade"] == "correct":
                    correct += 1
                    multi += is_multi(row.get("text", ""))
        yield {"run_id": run, "correct": correct, "multi_boxed": multi}


def write(runs: Path, out: Path) -> None:
    found = list(rows(runs))
    if found:
        write_csv(Path(out) / "boxed_ambiguity.csv", found)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("results/runs"))
    parser.add_argument("--out", type=Path, default=Path("results/analysis"))
    args = parser.parse_args(argv)
    write(args.runs, args.out)


if __name__ == "__main__":
    main()
