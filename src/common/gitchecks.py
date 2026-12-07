"""Guards that tie a training run to committed, preregistered code."""

import subprocess
from pathlib import Path

PREREG_TAG = "prereg-v1"


def is_preregistered(repo: Path) -> bool:
    """True if the preregistration tag is an ancestor of HEAD."""
    command = ["git", "merge-base", "--is-ancestor", f"refs/tags/{PREREG_TAG}", "HEAD"]
    return subprocess.run(command, cwd=repo, capture_output=True).returncode == 0
