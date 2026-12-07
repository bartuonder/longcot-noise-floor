"""KV cache size computed from config.json, checked against the vLLM engine log."""

import argparse
import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from huggingface_hub import hf_hub_download

from scripts.report.analyze import write_csv

SEQUENCE_TOKENS = 16_384
DTYPE_BYTES = {"bfloat16": 2, "fp8": 1}


def bytes_per_token(config: Mapping[str, Any], dtype: str = "bfloat16") -> int:
    """2 (keys and values) x layers x KV heads x head dimension x bytes."""
    heads = config["num_attention_heads"]
    head_dim = config.get("head_dim") or config["hidden_size"] // heads
    kv_heads = config.get("num_key_value_heads") or heads
    return 2 * config["num_hidden_layers"] * kv_heads * head_dim * DTYPE_BYTES[dtype]


def parse_engine_log(text: str) -> dict[str, float]:
    """The KV memory pool and its capacity in tokens, as vLLM reports them."""
    memory = re.search(r"Available KV cache memory: ([\d.]+) GiB", text)
    tokens = re.search(r"GPU KV cache size: ([\d,]+) tokens", text)
    if not memory or not tokens:
        raise ValueError("the log has no KV cache report")
    return {"pool_gib": float(memory[1]), "pool_tokens": int(tokens[1].replace(",", ""))}


def report_row(
    model: str, config: Mapping[str, Any], log_text: str, *, dtype: str, gpu: str, pod_id: str
) -> dict[str, Any]:
    measured = parse_engine_log(log_text)
    computed = bytes_per_token(config, dtype)
    observed = measured["pool_gib"] * 2**30 / measured["pool_tokens"]
    return {
        "model": model,
        "kv_dtype": dtype,
        "computed_bytes_per_token": computed,
        "measured_bytes_per_token": round(observed, 1),
        "pool_gib": measured["pool_gib"],
        "pool_tokens": measured["pool_tokens"],
        f"sequences_of_{SEQUENCE_TOKENS}_tokens": measured["pool_tokens"] // SEQUENCE_TOKENS,
        "gpu": gpu,
        "pod_id": pod_id,
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--entry",
        nargs=5,
        action="append",
        required=True,
        metavar=("MODEL", "REVISION", "DTYPE", "ENGINE_LOG", "META_JSON"),
    )
    parser.add_argument("--out", type=Path, default=Path("results/system/kv_cache.csv"))
    args = parser.parse_args(argv)
    rows = []
    for model, revision, dtype, log_path, meta_path in args.entry:
        config = json.loads(
            Path(hf_hub_download(model, "config.json", revision=revision)).read_text()
        )
        hardware = json.loads(Path(meta_path).read_text(encoding="utf-8"))["hardware"]
        rows.append(
            report_row(
                model,
                config,
                Path(log_path).read_text(encoding="utf-8", errors="replace"),
                dtype=dtype,
                gpu=";".join(hardware["gpus"]),
                pod_id=hardware["pod_id"],
            )
        )
    write_csv(args.out, rows)


if __name__ == "__main__":
    main()
