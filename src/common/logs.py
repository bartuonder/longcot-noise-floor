"""Console logging setup and the append-only CSV metric log."""

import csv
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any


def setup_logging(level: int = logging.INFO) -> None:
    logging.basicConfig(level=level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


class CsvLogger:
    """Append rows with a fixed header; every row is flushed immediately."""

    def __init__(self, path: Path, fields: Sequence[str]) -> None:
        self.path = Path(path)
        self.fields = list(fields)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists() or self.path.stat().st_size == 0:
            self._append(self.fields)
            return
        with self.path.open(encoding="utf-8", newline="") as handle:
            header = next(csv.reader(handle))
        if header != self.fields:
            raise ValueError(f"{self.path} has header {header}, expected {self.fields}")

    def _append(self, values: Sequence[Any]) -> None:
        with self.path.open("a", encoding="utf-8", newline="") as handle:
            csv.writer(handle, lineterminator="\n").writerow(values)

    def log(self, **row: Any) -> None:
        if row.keys() != set(self.fields):
            raise ValueError(f"row keys {sorted(row)} do not match {sorted(self.fields)}")
        self._append([row[field] for field in self.fields])
