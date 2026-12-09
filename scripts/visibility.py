"""Make the published Hugging Face repositories public, or private again.

Without `--confirm` this only checks and prints the plan. A switch to public also
needs the GitHub repository that the cards link to to be reachable without login.
The dataset goes first because every model card links to it.
"""

import argparse
import urllib.error
import urllib.request
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from scripts.make_jobs import run_matrix
from scripts.publish import CODE, DATASET, repository

Plan = list[tuple[str, str]]


def plan() -> Plan:
    """(repository, kind) in the order they become public: dataset, full, LoRA, 1.5B."""
    runs = sorted(run_matrix(), key=lambda r: (r.base != "base-0.5b", r.method != "full"))
    return [(DATASET, "dataset")] + [(repository(run), "model") for run in runs]


def reachable(url: str) -> bool:
    """True if the address answers without credentials."""
    try:
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=30):
            return True
    except (urllib.error.URLError, OSError):
        return False


def problems(api: Any, staging: Path, repo_id: str, kind: str) -> list[str]:
    """What stops a repository from going public: not private now, or a card that differs."""
    try:
        info = api.repo_info(repo_id, repo_type=kind)
    except Exception as error:
        return [f"{repo_id}: not found ({type(error).__name__})"]
    found = [] if info.private else [f"{repo_id}: already public"]
    staged = (staging / repo_id.split("/")[1] / "README.md").read_text(encoding="utf-8")
    remote = Path(api.hf_hub_download(repo_id, "README.md", repo_type=kind))
    if remote.read_text(encoding="utf-8") != staged:
        found.append(f"{repo_id}: the card on the Hub differs from the staged card")
    return found


def switch(api: Any, repositories: Plan, *, private: bool) -> None:
    for repo_id, kind in repositories:
        api.update_repo_settings(repo_id, repo_type=kind, private=private)
        print(f"{repo_id}: {'private' if private else 'public'}")


def main(argv: Sequence[str] | None = None, api: Any = None, check_site: Any = reachable) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--staging", type=Path, default=Path("results/publish"))
    parser.add_argument("--revert", action="store_true", help="make them private again")
    parser.add_argument("--confirm", action="store_true", help="change; default is a dry run")
    args = parser.parse_args(argv)
    if api is None:
        from huggingface_hub import HfApi

        api = HfApi()
    repositories = plan()
    if args.revert:
        print(f"would make {len(repositories)} repositories private")
        if args.confirm:
            switch(api, repositories[::-1], private=True)
        return
    found = [
        p for repo_id, kind in repositories for p in problems(api, args.staging, repo_id, kind)
    ]
    site = check_site(CODE)
    for number, (repo_id, kind) in enumerate(repositories, 1):
        print(f"{number:2d}. {kind:7s} {repo_id}")
    print(f"cards link to {CODE} (reachable without login: {'yes' if site else 'NO'})")
    print(f"cards link to the dataset https://huggingface.co/datasets/{DATASET}")
    print("undo with: python -m scripts.visibility --revert --confirm")
    if not site:
        found.append(f"{CODE} is not reachable without login")
    if found:
        raise SystemExit("not ready:\n" + "\n".join(found))
    if not args.confirm:
        print("dry run: nothing was changed")
        return
    switch(api, repositories, private=False)


if __name__ == "__main__":
    main()
