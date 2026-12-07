"""HF `generate` (static batching) against vLLM (continuous batching).

Both backends get the same MATH-500 prompts and generate the same number of
tokens per request, drawn once from a fixed distribution. Throughput counts
those requested tokens, so padding work in a static batch is not credited.
"""

import argparse
import random
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch

from eval.benchmarks import load_questions
from eval.generate import Sampling
from scripts.tables import append_row
from src.common.meta import hardware
from src.data.template import encode_prompt

CONCURRENCY = (1, 8, 32, 128)
MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"


def request_count(concurrency: int) -> int:
    return max(16, 2 * concurrency)


def requested_lengths(count: int, *, low: int = 64, high: int = 1024, seed: int = 0) -> list[int]:
    generator = random.Random(seed)
    return [generator.randint(low, high) for _ in range(count)]


def left_padded(prompts: Sequence[list[int]], pad: int) -> tuple[torch.Tensor, torch.Tensor]:
    width = max(map(len, prompts))
    ids = torch.tensor([[pad] * (width - len(p)) + p for p in prompts])
    mask = torch.tensor([[0] * (width - len(p)) + [1] * len(p) for p in prompts])
    return ids, mask


def run_hf(
    model: Any,
    prompts: Sequence[list[int]],
    lengths: Sequence[int],
    concurrency: int,
    *,
    pad: int,
) -> int:
    """Batches of `concurrency`; each batch runs until its longest request is done."""
    sampling = Sampling()
    device = next(model.parameters()).device
    for start in range(0, len(prompts), concurrency):
        ids, mask = left_padded(prompts[start : start + concurrency], pad)
        longest = max(lengths[start : start + concurrency])
        model.generate(
            input_ids=ids.to(device),
            attention_mask=mask.to(device),
            max_new_tokens=longest,
            min_new_tokens=longest,
            do_sample=True,
            temperature=sampling.temperature,
            top_p=sampling.top_p,
            top_k=0,
            repetition_penalty=1.0,
            pad_token_id=pad,
        )
    return sum(lengths)


def run_vllm(
    llm: Any, prompts: Sequence[list[int]], lengths: Sequence[int], concurrency: int
) -> int:
    """Keep `concurrency` requests in the engine until all have finished."""
    from vllm import SamplingParams

    sampling = Sampling()
    engine = llm.llm_engine
    waiting = list(enumerate(zip(prompts, lengths, strict=True)))[::-1]
    running = generated = 0
    while waiting or running:
        while waiting and running < concurrency:
            number, (prompt, length) = waiting.pop()
            params = SamplingParams(
                temperature=sampling.temperature,
                top_p=sampling.top_p,
                top_k=0,
                repetition_penalty=1.0,
                max_tokens=length,
                ignore_eos=True,
                seed=number,
            )
            engine.add_request(f"{concurrency}-{number}", {"prompt_token_ids": prompt}, params)
            running += 1
        for output in engine.step():
            if output.finished:
                running -= 1
                generated += len(output.outputs[0].token_ids)
    return generated


def row(
    backend: str, concurrency: int, prompts: Sequence[list[int]], tokens: int, seconds: float
) -> dict[str, Any]:
    info = hardware()
    return {
        "backend": backend,
        "concurrency": concurrency,
        "requests": len(prompts),
        "prompt_tokens": sum(map(len, prompts)),
        "output_tokens": tokens,
        "seconds": round(seconds, 2),
        "output_tokens_per_second": round(tokens / seconds),
        "gpu": ";".join(info["gpus"]) or "cpu",
        "pod_id": info["pod_id"] or "",
    }


def main(argv: Sequence[str] | None = None) -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["hf", "vllm"], required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--concurrency", type=int, nargs="+", default=list(CONCURRENCY))
    args = parser.parse_args(argv)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    questions = load_questions("math500")
    prompts = [encode_prompt(tokenizer, q.problem) for q in questions]
    if args.backend == "hf":
        model = AutoModelForCausalLM.from_pretrained(
            MODEL, revision=REVISION, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
        ).to("cuda")

        def generate(batch, lengths, concurrency):
            return run_hf(model.eval(), batch, lengths, concurrency, pad=tokenizer.pad_token_id)

    else:
        from vllm import LLM

        llm = LLM(
            model=MODEL,
            revision=REVISION,
            dtype="bfloat16",
            max_model_len=4096,
            max_num_seqs=max(args.concurrency),
            generation_config="vllm",
        )

        def generate(batch, lengths, concurrency):
            return run_vllm(llm, batch, lengths, concurrency)

    generate(prompts[:2], [32, 32], 2)  # warm-up
    for concurrency in args.concurrency:
        count = request_count(concurrency)
        batch, lengths = prompts[:count], requested_lengths(count)
        started = time.perf_counter()
        tokens = generate(batch, lengths, concurrency)
        seconds = time.perf_counter() - started
        append_row(
            args.out / "inference.csv", row(args.backend, concurrency, batch, tokens, seconds)
        )


if __name__ == "__main__":
    main()
