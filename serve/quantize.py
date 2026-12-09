"""Write FP8 (W8A8), AWQ 4-bit or calibrated FP8 KV cache copies of a model.

Runs in the `quant` environment. AWQ and the KV cache scales are calibrated on
training traces, a possible confounder that is recorded next to the model.
"""

import argparse
import hashlib
import json
from collections.abc import Sequence
from pathlib import Path

from src.common.files import atomic_write_text
from src.common.meta import hardware
from src.train.data import load_examples

SCHEMES = {"fp8": "FP8_DYNAMIC", "awq": "W4A16_ASYM", "fp8kvcal": "FP8_KV_STATIC"}
CALIBRATED = ("awq", "fp8kvcal")
# Weights stay bf16; one static FP8 scale per layer for keys and one for values.
KV_CACHE = {
    "num_bits": 8,
    "type": "float",
    "strategy": "tensor",
    "dynamic": False,
    "symmetric": True,
}
CALIBRATION_SAMPLES = 256
CALIBRATION_LENGTH = 2048


def calibration_ids(path: Path, samples: int, max_length: int) -> list[list[int]]:
    """The first `samples` traces of a training subset, truncated."""
    examples = load_examples(path)[:samples]
    return [[int(t) for t in example.input_ids[:max_length]] for example in examples]


def digest(rows: Sequence[Sequence[int]]) -> str:
    return hashlib.sha256(json.dumps([list(r) for r in rows]).encode()).hexdigest()


def recipe(scheme: str):
    """llm-compressor modifier for `scheme`; the output head stays in bf16."""
    if scheme == "fp8":
        from llmcompressor.modifiers.quantization import QuantizationModifier

        return QuantizationModifier(targets="Linear", scheme=SCHEMES[scheme], ignore=["lm_head"])
    if scheme == "fp8kvcal":
        from llmcompressor.modifiers.quantization import QuantizationModifier

        return QuantizationModifier(kv_cache_scheme=KV_CACHE)
    from llmcompressor.modifiers.awq import AWQModifier

    return AWQModifier(targets="Linear", scheme=SCHEMES[scheme], ignore=["lm_head"])


def kv_scales(model) -> dict[str, float]:
    """The calibrated key and value scales of every attention layer."""
    return {
        name: float(value)
        for name, value in model.state_dict().items()
        if name.endswith(("self_attn.k_scale", "self_attn.v_scale"))
    }


def main(argv: Sequence[str] | None = None) -> None:
    import torch
    from datasets import Dataset
    from llmcompressor import oneshot
    from transformers import AutoModelForCausalLM, AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="bf16 model directory or Hub id")
    parser.add_argument("--revision")
    parser.add_argument("--scheme", choices=list(SCHEMES), required=True)
    parser.add_argument("--calibration", type=Path, required=True, help="a training subset")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--record", type=Path, required=True, help="calibration record")
    args = parser.parse_args(argv)

    model = AutoModelForCausalLM.from_pretrained(
        args.model, revision=args.revision, torch_dtype=torch.bfloat16
    ).to("cuda")
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    record = {"model": args.model, "scheme": SCHEMES[args.scheme], "hardware": hardware()}
    options = {}
    if args.scheme in CALIBRATED:
        rows = calibration_ids(args.calibration, CALIBRATION_SAMPLES, CALIBRATION_LENGTH)
        options = {
            "dataset": Dataset.from_dict(
                {"input_ids": rows, "attention_mask": [[1] * len(r) for r in rows]}
            ),
            "max_seq_length": CALIBRATION_LENGTH,
            "num_calibration_samples": len(rows),
        }
        record["calibration"] = {
            "file": args.calibration.name,
            "samples": len(rows),
            "max_length": CALIBRATION_LENGTH,
            "sha256": digest(rows),
        }
    # The head is not quantized, so it can stay tied to the embeddings. Untying (the
    # default) would add a full copy of them to the weights of every quantized model.
    oneshot(model=model, recipe=recipe(args.scheme), tie_word_embeddings=True, **options)
    if args.scheme == "fp8kvcal":
        record["kv_scales"] = kv_scales(model)
        layers = model.config.num_hidden_layers
        if len(record["kv_scales"]) != 2 * layers:
            raise RuntimeError(f"{len(record['kv_scales'])} KV scales for {layers} layers")
    model.save_pretrained(args.out, save_compressed=True)
    tokenizer.save_pretrained(args.out)
    atomic_write_text(args.record, json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    main()
