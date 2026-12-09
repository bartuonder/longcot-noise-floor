"""Long traces for the problems of the short chain-of-thought set (matched control).

Each problem gets the long trace of the original selection (same trace draw and encoding).
Every problem must have an eligible trace (verified correct, complete, one closed think
block, not cut off) that fits in 16,384 tokens; if one does not, nothing is written.
"""

import argparse
import csv
import json
import logging
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from src.common.files import atomic_write_text, sha256_file
from src.common.logs import setup_logging
from src.data.encode import encode_example
from src.data.prepare import MAX_LENGTH, TOKENIZER, TOKENIZER_REVISION, TRACE_SEED
from src.data.select import THINK_CLOSE, draw
from src.data.short import collect, percentiles, pool_walk, read_dataset, write_split

log = logging.getLogger("longmatch-data")


def main(argv: Sequence[str] | None = None) -> None:
    from transformers import AutoTokenizer

    from eval.benchmarks import BENCHMARKS, load_questions

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--ids", type=Path, default=Path("results/extra/short-data.ids.csv"))
    parser.add_argument("--manifest", type=Path, default=Path("results/extra/longmatch-data.json"))
    args = parser.parse_args(argv)
    setup_logging()

    with args.ids.open(encoding="utf-8", newline="") as handle:
        members = list(csv.DictReader(handle))
    keys = [m["problem_sha256"] for m in members]
    origin = {m["problem_sha256"]: m["origin"] for m in members}

    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER, revision=TOKENIZER_REVISION)
    benchmark = [q.problem for name in BENCHMARKS for q in load_questions(name)]
    walk = pool_walk(read_dataset(), benchmark)
    wanted = {k: walk["representative"][k] for k in keys if k in walk["representative"]}
    problems = collect(read_dataset(), wanted)

    original = {r["key"]: r for r in pq.read_table(args.data_dir / "subset1.parquet").to_pylist()}
    outcome: Counter = Counter()
    rows: list[dict[str, Any]] = []
    for key in keys:
        problem = problems.get(key)
        if problem is None or not problem["traces"]:
            outcome["no_eligible_trace"] += 1
            continue
        choice = draw(key, TRACE_SEED, len(problem["traces"]))
        trace = problem["traces"][choice]
        if trace.count(THINK_CLOSE) != 1:
            outcome["think_block_not_closed_once"] += 1
            continue
        ids, prompt = encode_example(tokenizer, problem["problem"], trace)
        if len(ids) > MAX_LENGTH:
            outcome["over_16384_tokens"] += 1
            continue
        if origin[key] == "d1":
            before = original[key]
            same = before["input_ids"] == ids and before["trace"] == choice
            outcome["d1_identical_to_subset1" if same else "d1_differs_from_subset1"] += 1
        outcome["usable_" + origin[key]] += 1
        rows.append(
            {
                "uuid": problem["uuid"],
                "key": key,
                "source": problem["source"],
                "trace": choice,
                "prompt_length": prompt,
                "input_ids": ids,
            }
        )
    log.info("%s", json.dumps(dict(outcome)))
    bad = {
        k: v
        for k, v in outcome.items()
        if k
        in (
            "no_eligible_trace",
            "think_block_not_closed_once",
            "over_16384_tokens",
            "d1_differs_from_subset1",
        )
    }
    summary: dict[str, Any] = {
        "problems": len(keys),
        "usable": len(rows),
        "outcome": dict(sorted(outcome.items())),
    }
    if bad or len(rows) != len(keys):
        atomic_write_text(args.manifest, json.dumps(summary, indent=2) + "\n")
        raise SystemExit(f"matching not possible: {bad}; nothing was written")
    path = write_split("longmatch_subset1", rows, args.data_dir)
    targets = {
        o: [len(r["input_ids"]) - r["prompt_length"] for r in rows if origin[r["key"]] == o]
        for o in ("d1", "added")
    }
    summary |= {
        "target_tokens": {o: sum(v) for o, v in targets.items()},
        "target_length_percentiles": {o: percentiles(v) for o, v in targets.items()},
        "parquet_sha256": sha256_file(path),
    }
    atomic_write_text(args.manifest, json.dumps(summary, indent=2) + "\n")
    log.info("wrote %s", path)


if __name__ == "__main__":
    main()
