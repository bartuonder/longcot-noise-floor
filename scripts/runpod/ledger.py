"""Cost ledger: one row per pod (or fixed charge), with the running total."""

import csv
import io
from dataclasses import asdict, dataclass, fields
from datetime import UTC, datetime
from pathlib import Path

from src.common.files import atomic_write_text

BUDGET_USD = 105.0


@dataclass
class Entry:
    pod_id: str
    purpose: str
    gpu: str
    price_per_hour: float
    max_hours: float
    started_at: str
    ended_at: str = ""
    fixed_usd: float = 0.0

    def hours(self, now: datetime) -> float:
        end = datetime.fromisoformat(self.ended_at) if self.ended_at else now
        return max(0.0, (end - datetime.fromisoformat(self.started_at)).total_seconds() / 3600)

    def cost(self, now: datetime) -> float:
        return self.fixed_usd + self.price_per_hour * self.hours(now)

    def committed(self, now: datetime) -> float:
        """What this entry can still cost: open pods count up to their watchdog."""
        if self.ended_at:
            return self.cost(now)
        return max(self.cost(now), self.fixed_usd + self.price_per_hour * self.max_hours)


def utc_now() -> datetime:
    return datetime.now(UTC)


class Ledger:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.load()

    def load(self) -> None:
        """Re-read the file: a launch and the watcher may run at the same time."""
        self.entries: list[Entry] = []
        if self.path.exists():
            with self.path.open(encoding="utf-8", newline="") as handle:
                for row in csv.DictReader(handle):
                    values = {f.name: row[f.name] for f in fields(Entry)}
                    for name in ("price_per_hour", "max_hours", "fixed_usd"):
                        values[name] = float(values[name])
                    self.entries.append(Entry(**values))

    def spent(self, now: datetime | None = None) -> float:
        return sum(e.cost(now or utc_now()) for e in self.entries)

    def committed(self, now: datetime | None = None) -> float:
        return sum(e.committed(now or utc_now()) for e in self.entries)

    def check_budget(self, price_per_hour: float, max_hours: float) -> None:
        total = self.committed() + price_per_hour * max_hours
        if total > BUDGET_USD:
            raise SystemExit(f"refused: committed ${total:.2f} would exceed ${BUDGET_USD:.0f}")

    def open_entries(self) -> list[Entry]:
        return [e for e in self.entries if not e.ended_at]

    def add(self, entry: Entry) -> None:
        self.load()
        self.entries.append(entry)
        self.save()

    def close(self, pod_id: str, ended_at: datetime | None = None) -> None:
        self.load()
        for entry in self.open_entries():
            if entry.pod_id == pod_id:
                entry.ended_at = (ended_at or utc_now()).isoformat(timespec="seconds")
        self.save()

    def save(self) -> None:
        buffer = io.StringIO()
        names = [f.name for f in fields(Entry)] + ["hours", "cost_usd", "cumulative_usd"]
        writer = csv.DictWriter(buffer, names, lineterminator="\n")
        writer.writeheader()
        total, now = 0.0, utc_now()
        for entry in self.entries:
            total += entry.cost(now)
            writer.writerow(
                asdict(entry)
                | {
                    "hours": round(entry.hours(now), 4),
                    "cost_usd": round(entry.cost(now), 4),
                    "cumulative_usd": round(total, 4),
                }
            )
        atomic_write_text(self.path, buffer.getvalue())
