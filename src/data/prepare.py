"""Build the validation set and three disjoint training subsets."""

import argparse
import json
import logging
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from src.common.files import atomic_write_text, sha256_file
from src.common.logs import setup_logging
from src.data.contamination import find_matches
from src.data.encode import encode_example
from src.data.select import Problem, draw, group_problems

log = logging.getLogger("data")

DATASET = "open-r1/OpenR1-Math-220k"
DATASET_REVISION = "e4e141ec9dea9f8326f4d347be56105859b2bd68"
TOKENIZER = "Qwen/Qwen2.5-0.5B-Instruct"
TOKENIZER_REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
POOL_SEED = 2026
TRACE_SEED = 2026
MAX_LENGTH = 16384
SPLITS = {"validation": 200, "subset1": 8000, "subset2": 8000, "subset3": 8000}
COLUMNS = (
    "uuid",
    "source",
    "problem",
    "generations",
    "correctness_math_verify",
    "is_reasoning_complete",
    "finish_reasons",
)

Encoder = Callable[[str, str], tuple[list[int], int]]


def build_splits(
    problems: Sequence[Problem],
    encode: Encoder,
    *,
    sizes: dict[str, int],
    max_length: int,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, int]]:
    """Walk a fixed random order and fill the splits with examples that fit.

    Rejecting over-long examples during the walk selects the same sets as
    filtering everything first, without tokenizing the whole pool.
    """
    order = np.random.default_rng(POOL_SEED).permutation(len(problems))
    splits: dict[str, list[dict[str, Any]]] = {name: [] for name in sizes}
    open_splits = list(sizes)
    counts = {"examined": 0, "too_long": 0}
    for position in order:
        if not open_splits:
            break
        problem = problems[position]
        choice = draw(problem.key, TRACE_SEED, len(problem.traces))
        input_ids, prompt_length = encode(problem.problem, problem.traces[choice])
        counts["examined"] += 1
        if len(input_ids) > max_length:
            counts["too_long"] += 1
            continue
        name = open_splits[0]
        splits[name].append(
            {
                "uuid": problem.uuid,
                "key": problem.key,
                "source": problem.source,
                "trace": choice,
                "input_ids": input_ids,
                "prompt_length": prompt_length,
            }
        )
        if len(splits[name]) == sizes[name]:
            open_splits.pop(0)
    if open_splits:
        raise ValueError(f"not enough eligible problems to fill {open_splits}")
    return splits, counts


def describe(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    lengths = np.array([len(r["input_ids"]) for r in rows])
    targets = lengths - np.array([r["prompt_length"] for r in rows])
    quantiles = (0, 25, 50, 75, 95, 99, 100)
    return {
        "examples": len(rows),
        "total_tokens": int(lengths.sum()),
        "target_tokens": int(targets.sum()),
        "length_percentiles": {str(q): int(np.percentile(lengths, q)) for q in quantiles},
        "sources": dict(sorted(Counter(r["source"] for r in rows).items())),
    }


def write_split(
    name: str, rows: Sequence[dict[str, Any]], data_dir: Path, manifest_dir: Path
) -> dict[str, Any]:
    data_path = data_dir / f"{name}.parquet"
    data_dir.mkdir(parents=True, exist_ok=True)
    columns = {key: [r[key] for r in rows] for key in rows[0] if key != "input_ids"}
    columns["input_ids"] = pa.array([r["input_ids"] for r in rows], type=pa.list_(pa.int32()))
    pq.write_table(pa.table(columns), data_path, compression="zstd")
    ids_path = manifest_dir / f"{name}.ids.csv"
    lines = [f"{r['uuid']},{r['key']},{r['trace']}" for r in rows]
    atomic_write_text(ids_path, "\n".join(["uuid,problem_sha256,trace", *lines]) + "\n")
    return {
        **describe(rows),
        "ids_sha256": sha256_file(ids_path),
        "parquet_sha256": sha256_file(data_path),
    }


def read_dataset() -> Iterable[dict[str, Any]]:
    from huggingface_hub import HfApi, hf_hub_download

    files = HfApi().list_repo_files(DATASET, repo_type="dataset", revision=DATASET_REVISION)
    for name in sorted(f for f in files if f.startswith("all/train-")):
        path = hf_hub_download(DATASET, name, repo_type="dataset", revision=DATASET_REVISION)
        for batch in pq.ParquetFile(path).iter_batches(batch_size=1000, columns=list(COLUMNS)):
            yield from batch.to_pylist()


def main(argv: Sequence[str] | None = None) -> None:
    from transformers import AutoTokenizer

    from eval.benchmarks import BENCHMARKS, load_questions
    from src.data.template import template_hash

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--manifest-dir", type=Path, default=Path("results/data"))
    args = parser.parse_args(argv)
    setup_logging()

    problems = group_problems(read_dataset())
    log.info("%d distinct problems with an eligible trace", len(problems))
    benchmark = [q.problem for name in BENCHMARKS for q in load_questions(name)]
    matches = find_matches([p.problem for p in problems], benchmark)
    clean = [p for i, p in enumerate(problems) if i not in matches]
    log.info("removed %d contaminated problems", len(matches))

    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER, revision=TOKENIZER_REVISION)
    splits, counts = build_splits(
        clean,
        lambda problem, trace: encode_example(tokenizer, problem, trace),
        sizes=SPLITS,
        max_length=MAX_LENGTH,
    )
    summary = {
        "dataset": DATASET,
        "dataset_revision": DATASET_REVISION,
        "tokenizer_revision": TOKENIZER_REVISION,
        "template_sha256": template_hash(tokenizer),
        "pool_seed": POOL_SEED,
        "trace_seed": TRACE_SEED,
        "max_length": MAX_LENGTH,
        "eligible_problems": len(problems),
        "contaminated": dict(sorted(Counter(matches.values()).items())),
        "examined": counts["examined"],
        "too_long": counts["too_long"],
        "splits": {
            name: write_split(name, rows, args.data_dir, args.manifest_dir)
            for name, rows in splits.items()
        },
    }
    atomic_write_text(args.manifest_dir / "summary.json", json.dumps(summary, indent=2) + "\n")
    log.info("examined %d, over length %d", counts["examined"], counts["too_long"])


if __name__ == "__main__":
    main()
