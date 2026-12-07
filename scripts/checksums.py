"""Write or verify a sha256 manifest of a run directory."""

import argparse
from collections.abc import Sequence
from pathlib import Path

from src.common.files import atomic_write_text, sha256_file

MANIFEST = "SHA256SUMS"
# These change after the manifest is written.
CHANGING = {MANIFEST, "DONE", "FAILED", "state.json", "logs", "gpu_log.csv"}
# Large and not needed at home: checkpoints and the fp32 weights of full runs
# (the bf16 export is fetched instead; LoRA adapters are small and are fetched).
NOT_FETCHED = ("checkpoints", "final/model.safetensors")


def _listed(relative: Path) -> bool:
    name = relative.as_posix()
    return not (
        CHANGING.intersection(relative.parts)
        or "checkpoints" in relative.parts
        or name.endswith("final/model.safetensors")
    )


def _files(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("*") if p.is_file() and _listed(p.relative_to(root)))


def write_manifest(root: Path) -> None:
    lines = [f"{sha256_file(p)}  {p.relative_to(root).as_posix()}\n" for p in _files(root)]
    atomic_write_text(root / MANIFEST, "".join(lines))


def verify_manifest(root: Path) -> list[str]:
    """Return the files that are missing or differ."""
    bad = []
    for line in (root / MANIFEST).read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        path = root / name
        if not path.is_file() or sha256_file(path) != digest:
            bad.append(name)
    return bad


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["write", "verify"])
    parser.add_argument("root", type=Path)
    args = parser.parse_args(argv)
    if args.action == "write":
        write_manifest(args.root)
    elif bad := verify_manifest(args.root):
        raise SystemExit(f"checksum mismatch: {', '.join(bad)}")


if __name__ == "__main__":
    main()
