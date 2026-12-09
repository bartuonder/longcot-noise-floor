"""Collect the serving measurements of every variant into one table.

Reads `generations/<model_id>/` and the engine log `logs/eval-<model_id>.log`
of each quantization job. Cost per correct answer counts generation time only.
"""

import argparse
import json
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from scripts.tables import read_csv, write_csv
from serve.kv_cache import SEQUENCE_TOKENS, parse_engine_log

QUESTIONS = 500


def variant_row(folder: Path, log_text: str, price_per_hour: float) -> dict[str, Any]:
    model_id = folder.name
    name, _, scheme = model_id.rpartition(".")
    summary = read_csv(folder / "summary.csv")[0]
    timing = read_csv(folder / "timing.csv")
    tokens = sum(int(r["new_tokens"]) for r in timing)
    seconds = sum(float(r["seconds"]) for r in timing)
    samples = sum(int(r["new_samples"]) for r in timing)
    correct = float(summary["accuracy"]) * samples
    weights = re.search(r"Model loading took ([\d.]+) GiB", log_text)
    pool = parse_engine_log(log_text)
    hardware = json.loads((folder / "meta.json").read_text(encoding="utf-8"))["hardware"]
    return {
        "model_id": name,
        "scheme": scheme,
        "samples_per_question": samples // QUESTIONS,
        "accuracy": summary["accuracy"],
        "output_tokens_per_second": round(tokens / seconds),
        "weight_gib": float(weights[1]) if weights else "",
        "kv_pool_tokens": pool["pool_tokens"],
        f"sequences_of_{SEQUENCE_TOKENS}_tokens": pool["pool_tokens"] // SEQUENCE_TOKENS,
        # Left empty when nothing was solved.
        "usd_per_1000_correct": round(price_per_hour * seconds / 3600 / correct * 1000, 5)
        if correct
        else "",
        "gpu": ";".join(hardware["gpus"]),
        "pod_id": hardware["pod_id"] or "",
    }


def collect(runs: Sequence[Path], price_per_hour: float) -> list[dict[str, Any]]:
    """One row per variant over all job folders; a variant may appear only once."""
    rows: dict[str, dict[str, Any]] = {}
    for run in runs:
        for folder in sorted((run / "generations").iterdir()):
            if folder.name in rows:
                raise ValueError(f"{folder.name} is in two job folders")
            log = run / "logs" / f"eval-{folder.name}.log"
            text = log.read_text(encoding="utf-8", errors="replace")
            rows[folder.name] = variant_row(folder, text, price_per_hour)
    # Later jobs add schemes to a model; keep the rows of one model together.
    models = list(dict.fromkeys(row["model_id"] for row in rows.values()))
    return sorted(rows.values(), key=lambda row: models.index(row["model_id"]))


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, nargs="+", required=True, help="downloaded job folders")
    parser.add_argument("--price-per-hour", type=float, required=True)
    parser.add_argument("--out", type=Path, default=Path("results/system/quantization.csv"))
    args = parser.parse_args(argv)
    write_csv(args.out, collect(args.run, args.price_per_hour))


if __name__ == "__main__":
    main()
