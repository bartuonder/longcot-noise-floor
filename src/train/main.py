"""Training entry point for one run."""

import argparse
import os
import random
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch

from src.common.config import config_hash, load_config
from src.common.device import get_device
from src.common.files import sha256_file
from src.common.gitchecks import PREREG_TAG, is_preregistered
from src.common.logs import setup_logging
from src.common.meta import finish_meta, git_state, start_meta
from src.train.config import TrainConfig
from src.train.data import load_examples
from src.train.loop import DivergedError, train
from src.train.model import load_base, prepare_model

DIVERGED_EXIT_CODE = 3


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", dest="overrides")
    parser.add_argument("--out", type=Path, required=True, help="run directory; reused to resume")
    parser.add_argument(
        "--price-per-hour", type=float, default=os.environ.get("POD_PRICE_PER_HOUR")
    )
    parser.add_argument("--allow-dirty", action="store_true")
    parser.add_argument(
        "--allow-unregistered", action="store_true", help="for smoke tests; recorded in meta.json"
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    setup_logging()
    repo = Path(__file__).resolve().parents[2]
    registered = is_preregistered(repo)
    if not registered and not args.allow_unregistered:
        sys.exit(f"{PREREG_TAG} is not an ancestor of HEAD; refusing to train")
    if git_state(repo)["dirty"] and not args.allow_dirty:
        sys.exit("working tree is not clean; commit first or pass --allow-dirty")
    config = load_config(args.config, TrainConfig, args.overrides)

    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    device = get_device()
    if device.type == "cpu":
        # Bit-exact resume on CPU.
        torch.use_deterministic_algorithms(True)
        torch.set_num_threads(1)

    meta = args.out / "meta.json"
    start_meta(
        meta,
        repo=repo,
        config_hash=config_hash(config),
        seeds={"train": config.seed},
        data_hashes={
            "train": sha256_file(config.train_data),
            "validation": sha256_file(config.validation_data),
        },
        price_per_hour=args.price_per_hour,
        extra={"config": config.model_dump(mode="json"), "preregistered": registered},
    )
    model = prepare_model(load_base(config, device), config)
    try:
        train(
            model,
            load_examples(config.train_data),
            load_examples(config.validation_data),
            config,
            args.out,
            device=device,
        )
    except DivergedError as error:
        print(error, file=sys.stderr)
        sys.exit(DIVERGED_EXIT_CODE)
    model.save_pretrained(args.out / "final")
    finish_meta(meta)


if __name__ == "__main__":
    main()
