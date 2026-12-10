"""Upload the raw outputs of the post-hoc analyses to the private dataset repository.

Dry run by default: it lists the files with their sizes, checks them against the tracked
manifest `results/extras-manifest.csv`, scans them for credentials and sends nothing.

    python -m scripts.upload_extras                    # dry run
    python -m scripts.upload_extras --write-manifest   # (re)write the manifest, still local
    python -m scripts.upload_extras --upload           # send, only after a clean dry run

The layout inside the dataset repository is the layout under `results/`, so that
`make reproduce-analysis` (which downloads the repository into `results/`) puts every file
where the report and the audit look for it:

    system/                          the system measurements (CSV, JSON, text)
    extra/short-*, longmatch-data    the data of the short-solution control and its summary
    extra/short/<arm>/               short-solution arms: graded generations, run records, curves
    extra/longmatch/                 the matched long arm, the same
    extra/extend/                    the 32k continuation of the unfinished responses
    extra/audit-samples-*.md         the responses read for the hand check
    runs/<run>/generations/...raw    token ids of the 13 runs that were continued (the audit
                                     joins the continuation with them)

Only the files matched by an allow rule below are ever sent. Pod logs, telemetry, models,
adapters, checkpoints and optimizer state are not matched, and a deny rule stops any of them
from slipping in; run records are reduced to the public fields of `scripts.publish`. The
token is read from `HF_TOKEN` and is never printed. A response with a 4xx status stops the
upload at once; the visibility of the repository is not touched.
"""

import argparse
import csv
import hashlib
import json
import os
import re
import sys
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from scripts.publish import DATASET, SECRETS, public_meta

MANIFEST = Path("results/extras-manifest.csv")
EXTENDED = (
    "base-0.5b",
    *(f"full-d{d}-t{t}" for d in (1, 2, 3) for t in (1, 2)),
    *(f"lora-d{d}-t{t}" for d in (1, 2, 3) for t in (1, 2)),
)
ARMS = ("short/short-full-d1", "short/short-lora-d1", "longmatch")
TOP_LEVEL = (
    "short-control.csv",
    "short-control.json",
    "short-data.json",
    "short-data.ids.csv",
    "longmatch-data.json",
)
# Anything that looks like one of these is refused even when an allow rule matches it.
DENIED = re.compile(
    r"(^|/)(logs?|model[^/]*|final|checkpoints?|telemetry\.csv|state\.json|DONE|SHA256SUMS|\.env[^/]*)(/|$)"
    r"|\.(safetensors|pt|pth|bin|ckpt|log|pem|key)$|optimizer|token|secret|credential",
    re.IGNORECASE,
)
FOUR_XX = range(400, 500)


@dataclass(frozen=True)
class Item:
    path: str  # inside the dataset repository
    source: Path
    reduce: bool = False  # a run record, reduced to its public fields

    def data(self) -> bytes:
        if self.reduce:
            return (json.dumps(public_meta(self.source), indent=2) + "\n").encode("utf-8")
        return self.source.read_bytes()

    @property
    def group(self) -> str:
        parts = self.path.split("/")
        if parts[0] != "extra":
            return parts[0]
        return "extra/" + parts[1] if len(parts) > 2 else "extra (top level)"


def _run_files(folder: Path, base: str) -> Iterator[Item]:
    """Graded generations, summaries and the run record of one evaluation folder."""
    for path in sorted(folder.iterdir()):
        graded = path.suffix == ".jsonl" and not path.name.endswith(".raw.jsonl")
        if graded or path.suffix == ".csv":
            yield Item(f"{base}/{path.name}", path)
    if (folder / "meta.json").exists():
        yield Item(f"{base}/meta.json", folder / "meta.json", reduce=True)


def plan(results: Path) -> list[Item]:
    """Every file that would be sent, in a fixed order; missing optional pieces are skipped."""
    items: list[Item] = []
    system = results / "system"
    if system.exists():
        items += [Item(f"system/{p.name}", p) for p in sorted(system.iterdir()) if p.is_file()]
    extra = results / "extra"
    items += [Item(f"extra/{n}", extra / n) for n in TOP_LEVEL if (extra / n).exists()]
    for arm in ARMS:
        root = extra / arm
        for generations in sorted((root / "generations").glob("*")):
            if generations.is_dir():
                items += _run_files(generations, f"extra/{arm}/generations/{generations.name}")
        for train in sorted(root.glob("train*")):
            for name in ("metrics.csv", "validation.csv"):
                if (train / name).exists():
                    items.append(Item(f"extra/{arm}/{train.name}/{name}", train / name))
            if (train / "meta.json").exists():
                items.append(
                    Item(f"extra/{arm}/{train.name}/meta.json", train / "meta.json", reduce=True)
                )
    for run in EXTENDED:
        path = extra / "extend/all" / run / "math500.extend.jsonl"
        if path.exists():
            items.append(Item(f"extra/extend/all/{run}/math500.extend.jsonl", path))
        base = "base-eval" if run == "base-0.5b" else run
        raw = results / "runs" / base / "generations" / run / "math500.raw.jsonl"
        if raw.exists():
            items.append(Item(f"runs/{base}/generations/{run}/math500.raw.jsonl", raw))
    if (extra / "extend/summary-all.csv").exists():
        items.append(Item("extra/extend/summary-all.csv", extra / "extend/summary-all.csv"))
    for name in ("audit-samples-32k.md", "audit-samples-32k-grading.md", "short/audit-samples.md"):
        if (extra / name).exists():
            items.append(Item(f"extra/{name}", extra / name))
    return items


def refused(items: Sequence[Item]) -> list[str]:
    """Paths that match a deny rule; there must be none."""
    return [i.path for i in items if DENIED.search(i.path)]


def scan(items: Sequence[Item]) -> list[str]:
    """Credentials anywhere in the content that would be sent."""
    problems = []
    for item in items:
        if SECRETS.search(item.data().decode("utf-8", errors="ignore")):
            problems.append(f"{item.path}: looks like a credential")
    return problems


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def measure(items: Sequence[Item]) -> list[dict[str, Any]]:
    rows = []
    for item in items:
        data = item.data()
        rows.append({"path": item.path, "size": len(data), "sha256": sha256(data)})
    return rows


def write_manifest(rows: Sequence[dict[str, Any]], path: Path = MANIFEST) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["path", "size", "sha256"], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_manifest(path: Path = MANIFEST) -> dict[str, dict[str, str]]:
    if not path.exists():
        return {}
    with path.open(encoding="utf-8", newline="") as handle:
        return {r["path"]: r for r in csv.DictReader(handle)}


def verify(rows: Sequence[dict[str, Any]], manifest: dict[str, dict[str, str]]) -> list[str]:
    """Differences between the files and the tracked manifest."""
    if not manifest:
        return ["no manifest: run with --write-manifest and commit it"]
    problems = []
    seen = set()
    for row in rows:
        seen.add(row["path"])
        found = manifest.get(row["path"])
        if found is None:
            problems.append(f"{row['path']}: not in the manifest")
        elif found["sha256"] != row["sha256"]:
            problems.append(f"{row['path']}: checksum differs from the manifest")
    problems += [f"{p}: in the manifest but not on disk" for p in sorted(set(manifest) - seen)]
    return problems


def megabytes(size: float) -> str:
    return f"{size / 1e6:,.1f} MB"


def report(rows: Sequence[dict[str, Any]], items: Sequence[Item]) -> list[str]:
    groups: dict[str, list[int]] = {}
    for item, row in zip(items, rows, strict=True):
        found = groups.setdefault(item.group, [0, 0])
        found[0] += 1
        found[1] += row["size"]
    lines = [
        f"{n:5d} files {megabytes(size):>12}  {name}" for name, (n, size) in sorted(groups.items())
    ]
    total = sum(r["size"] for r in rows)
    lines.append(f"{len(rows):5d} files {megabytes(total):>12}  total ({total / 1e9:.2f} GB)")
    return lines


def send(api: Any, items: Sequence[Item], repo: str = DATASET) -> int:
    """Upload file by file. Any 4xx response stops everything; a server error is retried twice."""
    from huggingface_hub.errors import HfHubHTTPError

    done = 0
    for item in items:
        for attempt in range(3):
            try:
                api.upload_file(
                    path_or_fileobj=item.data(),
                    path_in_repo=item.path,
                    repo_id=repo,
                    repo_type="dataset",
                    commit_message=f"Add {item.path}",
                )
                done += 1
                break
            except HfHubHTTPError as error:
                status = getattr(error.response, "status_code", 0)
                if status in FOUR_XX or attempt == 2:
                    raise SystemExit(
                        f"stopped after {done} files: HTTP {status} for {item.path}"
                    ) from None
    return done


def main(argv: Sequence[str] | None = None, api: Any = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument(
        "--write-manifest", action="store_true", help="write the manifest, send nothing"
    )
    parser.add_argument("--upload", action="store_true", help="send the files (default: dry run)")
    args = parser.parse_args(argv)
    items = plan(args.results)
    if not items:
        print("raw data not in repo: nothing to upload")
        return 1
    bad = refused(items)
    if bad:
        print("refused paths:", *bad, sep="\n  ")
        return 1
    rows = measure(items)
    print("\n".join(report(rows, items)))
    if args.write_manifest:
        write_manifest(rows, args.manifest)
        print(f"manifest written: {args.manifest} ({len(rows)} files)")
        return 0
    problems = scan(items) + verify(rows, read_manifest(args.manifest))
    for problem in problems:
        print("PROBLEM", problem)
    print("manifest and scan: " + ("clean" if not problems else f"{len(problems)} problems"))
    if not args.upload:
        print(f"dry run: nothing sent; target {DATASET} (private, visibility not touched)")
        return 1 if problems else 0
    if problems:
        print("not uploading: fix the problems above first")
        return 1
    if api is None:
        from huggingface_hub import HfApi

        api = HfApi(token=os.environ["HF_TOKEN"])
    print(f"sent {send(api, items)} files to {DATASET}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
