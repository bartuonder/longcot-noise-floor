"""Short chain-of-thought control: the reference solutions as the training target.

Same prompt, encoding and selection rules as the long-trace subsets; the assistant text is
the `solution` field instead of the long trace. Examples of subset 1 whose solution has no
`\\boxed{}` or whose last boxed answer disagrees with the verified answer are dropped and
replaced by the next problems of the original selection walk (same pool, seeds, trace draw,
length rule and contamination filter), which must also pass the solution check.
"""

import argparse
import hashlib
import json
import logging
from collections import Counter
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from eval.pool import map_with_timeout
from eval.verifier import grade, last_boxed
from src.common.files import atomic_write_text, sha256_file
from src.common.logs import setup_logging
from src.data.contamination import find_matches
from src.data.encode import encode_example
from src.data.prepare import (
    COLUMNS,
    DATASET,
    DATASET_REVISION,
    MAX_LENGTH,
    POOL_SEED,
    TOKENIZER,
    TOKENIZER_REVISION,
    TRACE_SEED,
)
from src.data.select import draw, eligible_traces, normalize

log = logging.getLogger("short-data")

GRADE_TIMEOUT = 20.0
EXTRA_COLUMNS = ("solution", "answer", "problem_type")
QUANTILES = (0, 25, 50, 75, 95, 99, 100)
SPLITS = ("validation", "subset1", "subset2", "subset3")
WALK_END = 24406  # problems examined by the original selection (results/data/summary.json)
BATCH = 500


def problem_key(text: str) -> str:
    return hashlib.sha256(normalize(text).encode()).hexdigest()


def read_dataset() -> Iterator[dict[str, Any]]:
    from huggingface_hub import HfApi, hf_hub_download

    files = HfApi().list_repo_files(DATASET, repo_type="dataset", revision=DATASET_REVISION)
    columns = list(dict.fromkeys([*COLUMNS, *EXTRA_COLUMNS]))
    for name in sorted(f for f in files if f.startswith("all/train-")):
        path = hf_hub_download(DATASET, name, repo_type="dataset", revision=DATASET_REVISION)
        for batch in pq.ParquetFile(path).iter_batches(batch_size=1000, columns=columns):
            yield from batch.to_pylist()


def digest(text: str) -> bytes:
    return hashlib.sha1(text.encode()).digest()[:8]


def pool_walk(rows: Iterable[dict[str, Any]], benchmark: Sequence[str]) -> dict[str, Any]:
    """First pass: the problems with an eligible trace, as `select.group_problems` has them.

    Only a digest of each trace is kept, which is enough for the count the trace draw needs.
    """
    found: dict[str, dict[str, Any]] = {}
    for row in rows:
        traces = eligible_traces(row)
        if not traces:
            continue
        key = problem_key(row["problem"])
        entry = found.setdefault(key, {"uuid": None, "traces": set()})
        entry["traces"].update(digest(t) for t in traces)
        if entry["uuid"] is None or row["uuid"] < entry["uuid"]:
            entry["uuid"], entry["problem"] = row["uuid"], row["problem"]
    keys = sorted(found)
    matches = find_matches([found[k]["problem"] for k in keys], benchmark)
    clean = [k for i, k in enumerate(keys) if i not in matches]
    order = np.random.default_rng(POOL_SEED).permutation(len(clean))
    return {
        "eligible": len(keys),
        "contaminated": dict(sorted(Counter(matches.values()).items())),
        "sequence": [clean[i] for i in order],
        "count": {k: len(found[k]["traces"]) for k in clean},
        "representative": {k: found[k]["uuid"] for k in clean},
    }


def collect(rows: Iterable[dict[str, Any]], wanted: dict[str, str]) -> dict[str, dict[str, Any]]:
    """Second pass: traces and the representative row of each wanted problem."""
    out: dict[str, dict[str, Any]] = {}
    for row in rows:
        key = problem_key(row["problem"])
        if key not in wanted:
            continue
        traces = eligible_traces(row)
        if not traces:
            continue
        entry = out.setdefault(key, {"key": key, "traces": set()})
        entry["traces"].update(traces)
        if row["uuid"] == wanted[key] and "solution" not in entry:
            entry |= {k: row[k] for k in ("uuid", "source", "problem", *EXTRA_COLUMNS)}
    return {k: v | {"traces": tuple(sorted(v["traces"]))} for k, v in out.items()}


def long_example(tokenizer: Any, problem: dict[str, Any]) -> tuple[int, int]:
    """Trace index of the original draw and the length of the long example in tokens."""
    choice = draw(problem["key"], TRACE_SEED, len(problem["traces"]))
    ids, _ = encode_example(tokenizer, problem["problem"], problem["traces"][choice])
    return choice, len(ids)


def check_answers(rows: Sequence[dict[str, Any]], workers: int) -> list[str]:
    """Per row: `ok`, `no_boxed`, `no_answer`, `mismatch`, `unparsable_gold` or `error`."""
    verdicts = ["ok"] * len(rows)
    pairs, positions = [], []
    for i, row in enumerate(rows):
        boxed = last_boxed(row["solution"] or "")
        if boxed is None:
            verdicts[i] = "no_boxed"
        elif not (row["answer"] or "").strip():
            verdicts[i] = "no_answer"
        else:
            pairs.append((row["answer"], boxed))
            positions.append(i)
    outcomes = map_with_timeout(grade, pairs, workers=workers, timeout=GRADE_TIMEOUT)
    for i, outcome in zip(positions, outcomes, strict=True):
        if outcome.status != "ok":
            verdicts[i] = "error"
        elif outcome.value != "correct":
            verdicts[i] = "mismatch" if outcome.value == "wrong" else outcome.value
    return verdicts


def percentiles(values: Sequence[int]) -> dict[str, int]:
    ordered = sorted(values)
    return {str(q): ordered[min(len(ordered) - 1, int(q / 100 * len(ordered)))] for q in QUANTILES}


def describe(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Sources, problem types and target lengths of a group of examples."""
    return {
        "examples": len(rows),
        "sources": dict(sorted(Counter(r["source"] for r in rows).items())),
        "problem_types": dict(sorted(Counter(r["problem_type"] for r in rows).items())),
        "long_trace_tokens": percentiles([r["long_target"] for r in rows]),
        "long_trace_tokens_total": sum(r["long_target"] for r in rows),
        "solution_tokens": percentiles([r["short_target"] for r in rows]),
        "solution_tokens_total": sum(r["short_target"] for r in rows),
    }


def example(tokenizer: Any, problem: dict[str, Any], choice: int, long_length: int) -> dict:
    ids, prompt = encode_example(tokenizer, problem["problem"], problem["solution"])
    return {
        "uuid": problem["uuid"],
        "key": problem["key"],
        "source": problem["source"],
        "problem_type": problem["problem_type"],
        "trace": choice,
        "prompt_length": prompt,
        "input_ids": ids,
        "long_target": long_length - prompt,
        "short_target": len(ids) - prompt,
    }


def replay(
    sequence: Sequence[str], problems: dict[str, dict], tokenizer: Any, sizes: dict[str, int]
) -> tuple[int, dict[str, list[str]], dict[str, tuple[int, int]]]:
    """Walk the original selection; return the position after the last split is full."""
    got: dict[str, list[str]] = {name: [] for name in sizes}
    drawn: dict[str, tuple[int, int]] = {}
    open_splits = list(sizes)
    for position, key in enumerate(sequence):
        if not open_splits:
            return position, got, drawn
        drawn[key] = long_example(tokenizer, problems[key])
        if drawn[key][1] > MAX_LENGTH:
            continue
        name = open_splits[0]
        got[name].append(key)
        if len(got[name]) == sizes[name]:
            open_splits.pop(0)
    raise SystemExit("the walk ended before every split was full")


def write_split(name: str, rows: Sequence[dict[str, Any]], out: Path) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    table = {k: [r[k] for r in rows] for k in ("uuid", "key", "source", "trace", "prompt_length")}
    table["input_ids"] = pa.array([r["input_ids"] for r in rows], type=pa.list_(pa.int32()))
    path = out / f"{name}.parquet"
    pq.write_table(pa.table(table), path, compression="zstd")
    return path


def continue_walk(
    sequence: Sequence[str],
    start: int,
    problems: dict[str, dict],
    tokenizer: Any,
    needed: int,
    workers: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Take the next problems of the walk that fit and pass the solution check."""
    added: list[dict[str, Any]] = []
    outcomes: Counter = Counter()
    cursor = start
    while len(added) < needed:
        batch = []
        while cursor < len(sequence) and len(batch) < BATCH and sequence[cursor] in problems:
            key = sequence[cursor]
            cursor += 1
            batch.append((key, *long_example(tokenizer, problems[key])))
        if not batch:
            raise SystemExit("the collected part of the walk ran out before 8,000 examples")
        fits = [b for b in batch if b[2] <= MAX_LENGTH]
        verdicts = iter(check_answers([problems[b[0]] for b in fits], workers))
        for key, choice, length in batch:
            if len(added) == needed:
                break
            outcomes["examined"] += 1
            if length > MAX_LENGTH:
                outcomes["too_long"] += 1
                continue
            verdict = next(verdicts)
            outcomes[verdict] += 1
            if verdict == "ok":
                added.append(example(tokenizer, problems[key], choice, length))
    last = start + outcomes["examined"] - 1
    return added, {"first_position": start, "last_position": last, "outcomes": dict(outcomes)}


def main(argv: Sequence[str] | None = None) -> None:
    from transformers import AutoTokenizer

    from eval.benchmarks import BENCHMARKS, load_questions

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--out", type=Path, default=Path("data/processed"))
    parser.add_argument("--manifest", type=Path, default=Path("results/extra/short-data.json"))
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--margin", type=int, default=12000)
    args = parser.parse_args(argv)
    setup_logging()

    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER, revision=TOKENIZER_REVISION)
    benchmark = [q.problem for name in BENCHMARKS for q in load_questions(name)]
    expected = {
        name: pq.read_table(args.data_dir / f"{name}.parquet", columns=["key"])["key"].to_pylist()
        for name in SPLITS
    }

    walk = pool_walk(read_dataset(), benchmark)
    log.info("%d problems with an eligible trace, pool %d", walk["eligible"], len(walk["count"]))
    wanted = {k: walk["representative"][k] for k in walk["sequence"][: WALK_END + args.margin]}
    problems = collect(read_dataset(), wanted)
    for key, problem in problems.items():
        if len(problem["traces"]) != walk["count"][key]:
            raise SystemExit(f"trace count differs for {key}")
    log.info("collected %d problems", len(problems))

    sizes = {name: len(keys) for name, keys in expected.items()}
    position, got, drawn = replay(walk["sequence"], problems, tokenizer, sizes)
    for name in SPLITS:
        if got[name] != expected[name]:
            raise SystemExit(f"the replayed walk does not give {name}")
    if position != WALK_END:
        raise SystemExit(f"the walk ends at {position}, the summary says {WALK_END}")
    log.info("replayed the original selection exactly; it ends after %d problems", position)

    def build(keys: Sequence[str]) -> list[dict[str, Any]]:
        return [example(tokenizer, problems[k], *drawn[k]) for k in keys]

    original = build(expected["subset1"])
    verdicts = check_answers([problems[k] for k in expected["subset1"]], args.workers)
    kept = [r for r, v in zip(original, verdicts, strict=True) if v == "ok"]
    dropped = [r for r, v in zip(original, verdicts, strict=True) if v != "ok"]
    added, walked = continue_walk(
        walk["sequence"], position, problems, tokenizer, len(dropped), args.workers
    )
    final = [*kept, *added]
    if len({r["key"] for r in final}) != len(final) or len(final) != len(original):
        raise SystemExit("the completed subset has repeated problems or the wrong size")

    path = write_split("short_subset1", final, args.out)
    origin = {r["key"]: "d1" for r in kept} | {r["key"]: "added" for r in added}
    ids_path = args.manifest.with_suffix(".ids.csv")
    lines = [f"{r['uuid']},{r['key']},{origin[r['key']]}" for r in final]
    atomic_write_text(ids_path, "\n".join(["uuid,problem_sha256,origin", *lines]) + "\n")

    validation = [problems[k] for k in expected["validation"]]
    checked = check_answers(validation, args.workers)
    kept_validation = [
        example(tokenizer, problems[k], *drawn[k])
        for k, v in zip(expected["validation"], checked, strict=True)
        if v == "ok"
    ]
    vpath = write_split("short_validation", kept_validation, args.out)

    summary = {
        "dataset": DATASET,
        "dataset_revision": DATASET_REVISION,
        "tokenizer_revision": TOKENIZER_REVISION,
        "pool_seed": POOL_SEED,
        "trace_seed": TRACE_SEED,
        "eligible_problems": walk["eligible"],
        "contaminated_in_pool": walk["contaminated"],
        "walk_replayed_exactly": True,
        "walk_length": position,
        "subset1": {
            "answer_check": dict(sorted(Counter(verdicts).items())),
            "kept": len(kept),
            "dropped": len(dropped),
        },
        "continuation": walked | {"added": len(added)},
        "short_subset1": {
            "examples": len(final),
            "total_tokens": sum(len(r["input_ids"]) for r in final),
            "target_tokens": sum(r["short_target"] for r in final),
            "target_length_percentiles": percentiles([r["short_target"] for r in final]),
            "parquet_sha256": sha256_file(path),
            "ids_sha256": sha256_file(ids_path),
        },
        "short_validation": {
            "original_examples": len(validation),
            "answer_check": dict(sorted(Counter(checked).items())),
            "examples": len(kept_validation),
            "parquet_sha256": sha256_file(vpath),
        },
        "comparison": {
            "subset1": describe(original),
            "kept_from_subset1": describe(kept),
            "dropped_from_subset1": describe(dropped),
            "added": describe(added),
        },
    }
    atomic_write_text(args.manifest, json.dumps(summary, indent=2) + "\n")
    log.info("done: %s", json.dumps({k: summary[k] for k in ("subset1", "continuation")}))


if __name__ == "__main__":
    main()
