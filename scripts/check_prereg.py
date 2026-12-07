"""Exit non-zero unless the preregistration tag is an ancestor of HEAD."""

import sys
from pathlib import Path

from src.common.gitchecks import PREREG_TAG, is_preregistered


def main() -> None:
    if not is_preregistered(Path(__file__).resolve().parents[1]):
        sys.exit(f"{PREREG_TAG} is not an ancestor of HEAD")
    print(f"{PREREG_TAG} is an ancestor of HEAD")


if __name__ == "__main__":
    main()
