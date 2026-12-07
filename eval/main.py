"""Evaluate one model on the benchmarks: generate, grade, summarize."""

import argparse
import logging
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from eval.benchmarks import BENCHMARKS, Question, load_questions
from eval.generate import Generator
from eval.metrics import summarize
from eval.runner import build_requests, generate_to_jsonl, read_rows, write_graded
from src.common.logs import CsvLogger, setup_logging
from src.common.meta import finish_meta, start_meta
from src.data.template import encode_prompt, template_hash

log = logging.getLogger("eval")
TIMING_FIELDS = ("benchmark", "new_samples", "new_tokens", "seconds")


def evaluate(
    generator: Generator,
    tokenizer: Any,
    questions: Mapping[str, Sequence[Question]],
    *,
    model_id: str,
    out_dir: Path,
    base_seed: int = 0,
) -> list[dict[str, Any]]:
    """Run every benchmark into `out_dir/model_id`; safe to rerun after a crash."""
    target = Path(out_dir) / model_id
    timing = CsvLogger(target / "timing.csv", TIMING_FIELDS)
    summaries = []
    for name, items in questions.items():
        samples = BENCHMARKS[name].samples
        requests = build_requests(
            items,
            lambda problem: encode_prompt(tokenizer, problem),
            model_id=model_id,
            benchmark=name,
            samples=samples,
            base_seed=base_seed,
        )
        raw = target / f"{name}.raw.jsonl"
        before = sum(row["num_tokens"] for row in read_rows(raw))
        start = time.monotonic()
        count = generate_to_jsonl(generator, requests, raw)
        seconds = time.monotonic() - start
        tokens = sum(row["num_tokens"] for row in read_rows(raw)) - before
        timing.log(benchmark=name, new_samples=count, new_tokens=tokens, seconds=round(seconds, 2))
        rows = write_graded(raw, target / f"{name}.jsonl", items)
        summary = {"model_id": model_id, "benchmark": name, **summarize(rows, samples)}
        log.info("%s %s accuracy %.4f", model_id, name, summary["accuracy"])
        summaries.append(summary)
    summary_path = target / "summary.csv"
    summary_path.unlink(missing_ok=True)
    table = CsvLogger(summary_path, list(summaries[0]))
    for summary in summaries:
        table.log(**summary)
    return summaries


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="model path or Hub id")
    parser.add_argument("--revision", help="Hub revision of the model")
    parser.add_argument("--model-id", required=True, help="name used for outputs and seeds")
    parser.add_argument("--out", type=Path, default=Path("results/generations"))
    parser.add_argument(
        "--benchmarks", nargs="+", choices=list(BENCHMARKS), default=list(BENCHMARKS)
    )
    parser.add_argument("--base-seed", type=int, default=0)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    from transformers import AutoTokenizer

    from eval.vllm_generator import VLLMGenerator

    args = parse_args(argv)
    setup_logging()
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    questions = {name: load_questions(name) for name in args.benchmarks}
    meta = args.out / args.model_id / "meta.json"
    start_meta(
        meta,
        repo=Path.cwd(),
        config_hash=template_hash(tokenizer),
        seeds={"eval_base": args.base_seed},
        data_hashes={name: BENCHMARKS[name].revision for name in args.benchmarks},
    )
    evaluate(
        VLLMGenerator(args.model, revision=args.revision),
        tokenizer,
        questions,
        model_id=args.model_id,
        out_dir=args.out,
        base_seed=args.base_seed,
    )
    finish_meta(meta)


if __name__ == "__main__":
    main()
