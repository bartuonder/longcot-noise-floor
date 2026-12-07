import operator
import os
import time

from eval.pool import map_with_timeout


def test_results_keep_input_order():
    items = [(value, 10) for value in range(8)]
    outcomes = map_with_timeout(operator.mul, items, workers=3, timeout=30)
    assert [o.value for o in outcomes] == [value * 10 for value in range(8)]


def test_slow_item_times_out_without_blocking_the_rest():
    start = time.monotonic()
    outcomes = map_with_timeout(time.sleep, [(0,), (60,), (0,)], workers=1, timeout=2)
    assert [o.status for o in outcomes] == ["ok", "timeout", "ok"]
    assert time.monotonic() - start < 30


def test_exceptions_and_crashes_are_contained():
    assert map_with_timeout(operator.truediv, [(1, 0)], workers=1, timeout=30)[0].status == "error"
    outcomes = map_with_timeout(os._exit, [(1,), (1,)], workers=1, timeout=30)
    assert [o.status for o in outcomes] == ["error", "error"]


def test_empty_input():
    assert map_with_timeout(operator.mul, [], workers=4, timeout=1) == []
