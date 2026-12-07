"""Turn a finished run into a bf16 model directory that vLLM can serve."""

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.train.config import TrainConfig


def export(run_dir: Path, out_dir: Path, *, with_tokenizer: bool = True) -> None:
    """Merge LoRA adapters if needed; both methods are served in the same dtype."""
    meta = json.loads((Path(run_dir) / "meta.json").read_text(encoding="utf-8"))
    config = TrainConfig.model_validate(meta["config"])
    final = Path(run_dir) / "final"
    if config.method == "lora":
        base = AutoModelForCausalLM.from_pretrained(
            config.model, revision=config.model_revision, torch_dtype=torch.float32
        )
        model = PeftModel.from_pretrained(base, final).merge_and_unload()
    else:
        model = AutoModelForCausalLM.from_pretrained(final, torch_dtype=torch.float32)
    model.to(torch.bfloat16).save_pretrained(out_dir)
    if with_tokenizer:
        tokenizer = AutoTokenizer.from_pretrained(config.model, revision=config.model_revision)
        tokenizer.save_pretrained(out_dir)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    export(args.run, args.out)


if __name__ == "__main__":
    main()
