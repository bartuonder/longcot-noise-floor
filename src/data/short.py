"""Short chain-of-thought control: the reference solutions of the problems of one subset.

Same problems, prompt and encoding as the long-trace subset; the assistant text is the
`solution` field instead of the long trace. Nothing is replaced when an example is dropped.
"""

import argparse
import hashlib
import json
import logging
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from eval.pool import map_with_timeout
from eval.verifier import grade, last_boxed
from src.common.files import atomic_write_text, sha256_file
from src.common.logs import setup_logging
from src.data.contamination import find_matches
from src.data.encode import encode_example
from src.data.prepare import DATASET, DATASET_REVISION, TOKENIZER, TOKENIZER_REVISION
from src.data.select import normalize

log = logging.getLogger("short-data")

COLUMNS = ("uuid", "source", "problem", "solution", "answer")
GRADE_TIMEOUT = 20.0


def problem_key(text: str) -> str:
    return hashlib.sha256(normalize(text).encode()).hexdigest()


def read_rows(wanted: set[str]) -> dict[tuple[str, str], list[dict[str, Any]]]:
    """Rows of the pinned revision by (problem key, uuid); a uuid is not unique in the data."""
    from huggingface_hub import HfApi, hf_hub_download

    files = HfApi().list_repo_files(DATASET, repo_type="dataset", revision=DATASET_REVISION)
    found: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for name in sorted(f for f in files if f.startswith("all/train-")):
        path = hf_hub_download(DATASET, name, repo_type="dataset", revision=DATASET_REVISION)
        for batch in pq.ParquetFile(path).iter_batches(batch_size=2000, columns=list(COLUMNS)):
            for row in batch.to_pylist():
                key = problem_key(row["problem"])
                if key in wanted:
                    found.setdefault((key, row["uuid"]), []).append(row)
        log.info("%s: %d problems found of %d", name, len(found), len(wanted))
    return found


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


def build_split(
    name: str,
    source: Path,
    rows: dict[tuple[str, str], list[dict[str, Any]]],
    tokenizer: Any,
    benchmark: Sequence[str],
    workers: int,
) -> tuple[dict[str, list], dict[str, Any]]:
    original = pq.read_table(source, columns=["uuid", "key", "source", "trace"]).to_pylist()
    report: dict[str, Any] = {"original_examples": len(original)}
    usable = [r for r in original if (r["key"], r["uuid"]) in rows]
    report["problem_not_found"] = len(original) - len(usable)
    report["same_problem_and_uuid_in_several_rows"] = sum(
        len(rows[(r["key"], r["uuid"])]) > 1 for r in usable
    )
    different_solutions = sum(
        len({x["solution"] for x in rows[(r["key"], r["uuid"])]}) > 1 for r in usable
    )
    report["several_rows_with_different_solutions"] = different_solutions
    checked = [rows[(r["key"], r["uuid"])][0] for r in usable]
    verdicts = check_answers(checked, workers)
    report["answer_check"] = dict(sorted(Counter(verdicts).items()))
    kept = [(o, row) for o, row, v in zip(usable, checked, verdicts, strict=True) if v == "ok"]
    matches = find_matches([row["problem"] for _, row in kept], benchmark)
    report["contaminated"] = dict(sorted(Counter(matches.values()).items()))
    kept = [pair for i, pair in enumerate(kept) if i not in matches]
    columns: dict[str, list] = {
        k: [] for k in ("uuid", "key", "source", "trace", "prompt_length", "input_ids")
    }
    too_long = 0
    for original_row, row in kept:
        ids, prompt = encode_example(tokenizer, row["problem"], row["solution"])
        if len(ids) > 16384:
            too_long += 1
            continue
        for key, value in zip(
            columns, (row["uuid"], original_row["key"], row["source"], -1, prompt, ids), strict=True
        ):
            columns[key].append(value)
    lengths = sorted(
        len(i) - p for i, p in zip(columns["input_ids"], columns["prompt_length"], strict=True)
    )
    report |= {
        "too_long": too_long,
        "examples": len(columns["uuid"]),
        "dropped": len(original) - len(columns["uuid"]),
        "target_tokens": sum(lengths),
        "total_tokens": sum(len(i) for i in columns["input_ids"]),
        "target_length_percentiles": {
            str(q): lengths[min(len(lengths) - 1, int(q / 100 * len(lengths)))]
            for q in (0, 25, 50, 75, 95, 99, 100)
        },
    }
    return columns, report


def write_split(name: str, columns: dict[str, list], out: Path) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    table = {k: v for k, v in columns.items() if k != "input_ids"}
    table["input_ids"] = pa.array(columns["input_ids"], type=pa.list_(pa.int32()))
    path = out / f"{name}.parquet"
    pq.write_table(pa.table(table), path, compression="zstd")
    return path


def main(argv: Sequence[str] | None = None) -> None:
    from transformers import AutoTokenizer

    from eval.benchmarks import BENCHMARKS, load_questions

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--out", type=Path, default=Path("data/short"))
    parser.add_argument("--manifest", type=Path, default=Path("results/extra/short-data.json"))
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args(argv)
    setup_logging()

    names = {"short_subset1": "subset1", "short_validation": "validation"}
    wanted: set[str] = set()
    for source in names.values():
        table = pq.read_table(args.data_dir / f"{source}.parquet", columns=["key"])
        wanted |= set(table["key"].to_pylist())
    rows = read_rows(wanted)
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER, revision=TOKENIZER_REVISION)
    benchmark = [q.problem for name in BENCHMARKS for q in load_questions(name)]
    summary: dict[str, Any] = {
        "dataset": DATASET,
        "dataset_revision": DATASET_REVISION,
        "tokenizer_revision": TOKENIZER_REVISION,
        "splits": {},
    }
    for name, source in names.items():
        columns, report = build_split(
            name, args.data_dir / f"{source}.parquet", rows, tokenizer, benchmark, args.workers
        )
        path = write_split(name, columns, args.out)
        summary["splits"][name] = report | {"parquet_sha256": sha256_file(path)}
        log.info("%s: %s", name, json.dumps(report))
    atomic_write_text(args.manifest, json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
