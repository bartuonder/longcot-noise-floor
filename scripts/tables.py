"""Small CSV helpers. Pod environments import this, so it needs no analysis packages."""

import csv
import io
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from src.common.files import atomic_write_text


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    """Write rows atomically; the columns are the union of their keys."""
    buffer = io.StringIO()
    names = list(dict.fromkeys(name for row in rows for name in row))
    writer = csv.DictWriter(buffer, names, lineterminator="\n", restval="")
    writer.writeheader()
    writer.writerows(rows)
    atomic_write_text(Path(path), buffer.getvalue())


def read_csv(path: Path) -> list[dict[str, str]]:
    with Path(path).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def append_row(path: Path, row: Mapping[str, Any]) -> None:
    path = Path(path)
    write_csv(path, [*(read_csv(path) if path.exists() else []), row])
