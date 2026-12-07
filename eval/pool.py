"""Process pool that kills and replaces any worker exceeding its per-item timeout."""

import multiprocessing as mp
import time
from collections.abc import Callable, Sequence
from multiprocessing.connection import Connection, wait
from typing import Any, NamedTuple

_READY = "ready"


class Outcome(NamedTuple):
    status: str  # "ok", "timeout" or "error"
    value: Any = None


def _serve(conn: Connection, func: Callable[..., Any]) -> None:
    conn.send(_READY)
    while True:
        item = conn.recv()
        try:
            conn.send(Outcome("ok", func(*item)))
        except Exception as error:
            conn.send(Outcome("error", repr(error)))


class _Worker:
    def __init__(self, func: Callable[..., Any]) -> None:
        self.conn, child = mp.get_context("spawn").Pipe()
        self.process = mp.get_context("spawn").Process(
            target=_serve, args=(child, func), daemon=True
        )
        self.process.start()
        child.close()
        self.ready = False
        self.index: int | None = None
        self.deadline = float("inf")

    def stop(self) -> None:
        self.process.kill()
        self.process.join()
        self.conn.close()


def map_with_timeout(
    func: Callable[..., Any], items: Sequence[tuple], *, workers: int, timeout: float
) -> list[Outcome]:
    """Run `func(*item)` for every item; results keep the input order."""
    results: list[Outcome | None] = [None] * len(items)
    pending = list(range(len(items)))[::-1]
    pool = [_Worker(func) for _ in range(min(workers, len(items)))]
    try:
        while any(result is None for result in results):
            for worker in pool:
                if worker.ready and worker.index is None and pending:
                    worker.index = pending.pop()
                    worker.deadline = time.monotonic() + timeout
                    worker.conn.send(items[worker.index])
            nearest = min(worker.deadline for worker in pool)
            patience = None if nearest == float("inf") else max(0.0, nearest - time.monotonic())
            readable = wait([worker.conn for worker in pool], timeout=patience)
            for slot, worker in enumerate(pool):
                if worker.conn in readable:
                    try:
                        message = worker.conn.recv()
                    except EOFError:
                        if worker.index is None:
                            raise RuntimeError("worker died before accepting work") from None
                        results[worker.index] = Outcome("error", "worker process died")
                        worker.stop()
                        pool[slot] = _Worker(func)
                        continue
                    if message == _READY:
                        worker.ready = True
                    else:
                        results[worker.index] = message
                        worker.index, worker.deadline = None, float("inf")
                elif time.monotonic() >= worker.deadline:
                    results[worker.index] = Outcome("timeout")
                    worker.stop()
                    pool[slot] = _Worker(func)
    finally:
        for worker in pool:
            worker.stop()
    return results
