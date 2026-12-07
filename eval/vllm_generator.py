"""vLLM backend that yields completions as they finish (pod only)."""

from collections.abc import Iterator, Sequence
from typing import Any

from vllm import LLM, SamplingParams

from eval.generate import END_TOKEN_IDS, Completion, Request, Sampling


class VLLMGenerator:
    def __init__(
        self,
        model: str,
        *,
        revision: str | None = None,
        sampling: Sampling | None = None,
        max_model_len: int = 20480,
        **engine_args: Any,
    ) -> None:
        self.sampling = sampling or Sampling()
        engine_args.setdefault("dtype", "bfloat16")
        # "vllm" keeps the model's generation_config.json from overriding sampling.
        self.llm = LLM(
            model=model,
            revision=revision,
            max_model_len=max_model_len,
            generation_config="vllm",
            **engine_args,
        )

    def _params(self, seed: int) -> SamplingParams:
        return SamplingParams(
            temperature=self.sampling.temperature,
            top_p=self.sampling.top_p,
            top_k=0,
            repetition_penalty=1.0,
            max_tokens=self.sampling.max_new_tokens,
            stop_token_ids=list(END_TOKEN_IDS),
            seed=seed,
        )

    def generate(self, requests: Sequence[Request]) -> Iterator[tuple[Request, Completion]]:
        engine = self.llm.llm_engine
        pending = {}
        for number, request in enumerate(requests):
            pending[str(number)] = request
            prompt = {"prompt_token_ids": request.prompt_ids}
            engine.add_request(str(number), prompt, self._params(request.seed))
        while engine.has_unfinished_requests():
            for output in engine.step():
                if not output.finished:
                    continue
                result = output.outputs[0]
                if result.finish_reason not in ("stop", "length"):
                    raise RuntimeError(f"request ended with {result.finish_reason!r}")
                completion = Completion(list(result.token_ids), result.text, result.finish_reason)
                yield pending.pop(output.request_id), completion
