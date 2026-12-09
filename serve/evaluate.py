"""Evaluate one serving variant: MATH-500 at k=8 and teacher-forced NLL.

The model id is `<name>.<scheme>`, so the analysis can pair every variant with
the bf16 evaluation of the same model made on the same GPU.
"""

import argparse
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from eval.benchmarks import BENCHMARKS, Question, load_questions
from eval.generate import Generator
from eval.metrics import summarize
from eval.runner import build_requests, generate_to_jsonl, read_rows, write_graded
from scripts.tables import append_row, write_csv
from serve.kv_scales import apply_kv_scales
from src.common.logs import setup_logging
from src.common.meta import finish_meta, hardware, start_meta
from src.data.template import encode_prompt, template_hash
from src.train.data import Example, load_examples

# Engine arguments per scheme; quantized weights are detected from the model's config.
SCHEMES: dict[str, dict[str, Any]] = {
    "bf16": {},
    "fp8": {},
    "fp8kv": {"kv_cache_dtype": "fp8"},
    "fp8kvcal": {"kv_cache_dtype": "fp8"},
    "awq": {},
}
# Prompt log probabilities take (tokens in a prefill step) x vocabulary x 4 bytes
# outside the memory vLLM plans for: 4.6 GiB at its default step of 8192 tokens,
# which does not fit next to the engine on a 24 GiB card. Used for every scheme.
ENGINE = {"max_num_batched_tokens": 2048, "gpu_memory_utilization": 0.85}
NLL_TRACES = 64
NLL_LENGTH = 8192
NLL_BIN = 1024


def evaluate_variant(
    generator: Generator,
    tokenizer: Any,
    questions: Sequence[Question],
    *,
    model_id: str,
    out_dir: Path,
    samples: int,
    base_seed: int = 0,
) -> dict[str, Any]:
    """The study's evaluation steps for MATH-500 with a chosen number of samples."""
    target = Path(out_dir) / model_id
    requests = build_requests(
        questions,
        lambda problem: encode_prompt(tokenizer, problem),
        model_id=model_id,
        benchmark="math500",
        samples=samples,
        base_seed=base_seed,
    )
    raw = target / "math500.raw.jsonl"
    before = sum(row["num_tokens"] for row in read_rows(raw))
    started = time.monotonic()
    count = generate_to_jsonl(generator, requests, raw)
    seconds = time.monotonic() - started
    append_row(
        target / "timing.csv",
        {
            "benchmark": "math500",
            "new_samples": count,
            "new_tokens": sum(row["num_tokens"] for row in read_rows(raw)) - before,
            "seconds": round(seconds, 2),
        },
    )
    rows = write_graded(raw, target / "math500.jsonl", questions)
    summary = {"model_id": model_id, "benchmark": "math500", **summarize(rows, samples)}
    write_csv(target / "summary.csv", [summary])
    return summary


def nll_by_position(
    prompt_logprobs: Sequence[Sequence[Mapping[int, Any] | None]],
    examples: Sequence[Example],
    *,
    bin_size: int = NLL_BIN,
) -> list[dict[str, Any]]:
    """Mean NLL of response tokens, grouped by their position within the response."""
    totals: dict[int, list[float]] = {}
    for entries, example in zip(prompt_logprobs, examples, strict=True):
        if len(entries) != len(example):
            raise ValueError(f"{len(entries)} log probabilities for {len(example)} tokens")
        for index in range(max(example.prompt_length, 1), len(example)):
            value = entries[index][int(example.input_ids[index])].logprob
            totals.setdefault((index - example.prompt_length) // bin_size, []).append(-value)
    return [
        {
            "position_from": key * bin_size,
            "tokens": len(values),
            "mean_nll": round(float(np.mean(values)), 6),
        }
        for key, values in sorted(totals.items())
    ]


def teacher_forced(llm: Any, examples: Sequence[Example]) -> list[Any]:
    from vllm import SamplingParams

    params = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=1)
    results = []
    for start in range(0, len(examples), 8):
        prompts = [
            {"prompt_token_ids": [int(t) for t in e.input_ids]} for e in examples[start : start + 8]
        ]
        results += [o.prompt_logprobs for o in llm.generate(prompts, params)]
    return results


def main(argv: Sequence[str] | None = None) -> None:
    from transformers import AutoTokenizer

    from eval.vllm_generator import VLLMGenerator

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision")
    parser.add_argument("--name", required=True, help="model id without the scheme suffix")
    parser.add_argument("--scheme", choices=list(SCHEMES), required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=8)
    args = parser.parse_args(argv)

    setup_logging()
    model_id = f"{args.name}.{args.scheme}"
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    meta = args.out / model_id / "meta.json"
    start_meta(
        meta,
        repo=Path.cwd(),
        config_hash=template_hash(tokenizer),
        seeds={"eval_base": 0},
        data_hashes={"math500": BENCHMARKS["math500"].revision},
    )
    if args.scheme == "fp8kvcal":
        apply_kv_scales()
    generator = VLLMGenerator(args.model, revision=args.revision, **ENGINE, **SCHEMES[args.scheme])
    evaluate_variant(
        generator,
        tokenizer,
        load_questions("math500"),
        model_id=model_id,
        out_dir=args.out,
        samples=args.samples,
    )
    examples = [
        Example(e.input_ids[:NLL_LENGTH], e.prompt_length)
        for e in load_examples(args.validation)[:NLL_TRACES]
    ]
    info = hardware()
    columns = {"gpu": ";".join(info["gpus"]), "pod_id": info["pod_id"] or ""}
    rows = nll_by_position(teacher_forced(generator.llm, examples), examples)
    write_csv(
        args.out / model_id / "nll.csv", [{"model_id": model_id, **r, **columns} for r in rows]
    )
    finish_meta(meta)


if __name__ == "__main__":
    main()
