"""Check tokenized subsets against the committed hashes."""

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from src.common.files import sha256_file

SUMMARY = Path("results/data/summary.json")


def mismatches(data_dir: Path, summary_path: Path = SUMMARY) -> list[str]:
    splits = json.loads(Path(summary_path).read_text(encoding="utf-8"))["splits"]
    bad = []
    for name, info in splits.items():
        path = Path(data_dir) / f"{name}.parquet"
        if not path.exists() or sha256_file(path) != info["parquet_sha256"]:
            bad.append(name)
    return bad


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path)
    args = parser.parse_args(argv)
    if bad := mismatches(args.data_dir):
        raise SystemExit(f"missing or changed: {', '.join(bad)}")
    print("data matches results/data/summary.json")


if __name__ == "__main__":
    main()
