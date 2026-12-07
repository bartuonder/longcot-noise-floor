"""Download finished training runs from the private results repository."""

import argparse
from collections.abc import Sequence
from pathlib import Path

from scripts.storage import download_run, repository


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    for run_id in args.runs:
        print(download_run(run_id, args.out, repository()))


if __name__ == "__main__":
    main()
