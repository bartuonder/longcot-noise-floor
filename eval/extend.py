"""Continue unfinished responses that do not loop up to a longer total length (post-hoc).

The models were trained on sequences of at most 16,384 tokens, so everything past that
length is outside the training distribution. The continuation starts from the stored
prompt and generated tokens, with the same chat template and sampling settings, and the
per-sample seed of the original evaluation. Only the continuation is generated here.
"""

import argparse
import json
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from eval.benchmarks import load_questions
from eval.generate import END_TOKEN_IDS, Sampling
from eval.metrics import has_loop
from eval.runner import Row, read_rows
from src.common.logs import setup_logging
from src.data.template import encode_prompt

log = logging.getLogger("extend")

TOTAL_LIMIT = 32768  # prompt and response together
BENCHMARK = "math500"


def needs_continuation(row: Row) -> bool:
    """Cut off at the token limit and not in a repetition loop."""
    return row["finish_reason"] == "length" and not has_loop(row["token_ids"])


def room(prompt_length: int, row: Row, total: int = TOTAL_LIMIT) -> int:
    """New tokens still allowed after the prompt and the stored response."""
    return total - prompt_length - len(row["token_ids"])


def done_keys(path: Path) -> set[tuple[str, int]]:
    return {(r["question_id"], r["sample_index"]) for r in read_rows(path)}


def extend(
    llm: Any,
    tokenizer: Any,
    rows: Sequence[Row],
    problems: dict[str, str],
    path: Path,
    *,
    sampling: Sampling | None = None,
    total: int = TOTAL_LIMIT,
) -> int:
    """Append one line per finished continuation; samples already on disk are skipped."""
    from vllm import SamplingParams

    sampling = sampling or Sampling()
    path.parent.mkdir(parents=True, exist_ok=True)
    done = done_keys(path)
    pending = {}
    engine = llm.llm_engine
    for number, row in enumerate(rows):
        if (row["question_id"], row["sample_index"]) in done or not needs_continuation(row):
            continue
        prompt = encode_prompt(tokenizer, problems[row["question_id"]])
        allowed = room(len(prompt), row, total)
        if allowed <= 0:
            continue
        params = SamplingParams(
            temperature=sampling.temperature,
            top_p=sampling.top_p,
            top_k=0,
            repetition_penalty=1.0,
            max_tokens=allowed,
            stop_token_ids=list(END_TOKEN_IDS),
            seed=row["seed"],
        )
        engine.add_request(str(number), {"prompt_token_ids": [*prompt, *row["token_ids"]]}, params)
        pending[str(number)] = (row, len(prompt))
    written = 0
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        while engine.has_unfinished_requests():
            for output in engine.step():
                if not output.finished:
                    continue
                row, prompt_length = pending.pop(output.request_id)
                result = output.outputs[0]
                line = {
                    "question_id": row["question_id"],
                    "sample_index": row["sample_index"],
                    "seed": row["seed"],
                    "prompt_tokens": prompt_length,
                    "stored_tokens": len(row["token_ids"]),
                    "finish_reason": result.finish_reason,
                    "new_token_ids": list(result.token_ids),
                }
                handle.write(json.dumps(line) + "\n")
                handle.flush()
                written += 1
    return written


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision")
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--source", type=Path, required=True, help="raw MATH-500 generations")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-num-seqs", type=int, default=128)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    from transformers import AutoTokenizer
    from vllm import LLM

    args = parse_args(argv)
    setup_logging()
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    problems = {q.id: q.problem for q in load_questions(BENCHMARK)}
    rows = read_rows(args.source)
    chosen = sum(needs_continuation(r) for r in rows)
    log.info("%s: %d of %d responses to continue", args.model_id, chosen, len(rows))
    llm = LLM(
        model=args.model,
        revision=args.revision,
        dtype="bfloat16",
        max_model_len=TOTAL_LIMIT,
        max_num_seqs=args.max_num_seqs,
        generation_config="vllm",
    )
    target = args.out / args.model_id
    written = extend(llm, tokenizer, rows, problems, target / f"{BENCHMARK}.extend.jsonl")
    meta = {"model_id": args.model_id, "source": args.source.name, "total_limit": TOTAL_LIMIT}
    meta |= {"selected": chosen, "written": written, "seeds": {"continuation_of": "eval_base"}}
    (target / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
