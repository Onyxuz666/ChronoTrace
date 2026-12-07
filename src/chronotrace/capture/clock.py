"""Clock domains. Elapsed time always comes from a monotonic source; UTC wall
time is provenance only."""

from __future__ import annotations

import time
from datetime import UTC, datetime


class VirtualClock:
    """Deterministic clock for fixtures: time advances only when told to."""

    domain = "virtual"

    def __init__(self, start_ns: int = 0) -> None:
        self._t = start_ns

    def now_ns(self) -> int:
        return self._t

    def sleep_ns(self, ns: int) -> None:
        if ns < 0:
            raise ValueError("virtual clock cannot go backwards")
        self._t += ns


class MonotonicClock:
    """Real client clock (``time.perf_counter_ns``)."""

    domain = "client-perf_counter"

    def now_ns(self) -> int:
        return time.perf_counter_ns()

    def sleep_ns(self, ns: int) -> None:
        if ns > 0:
            time.sleep(ns / 1e9)


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


def measure_clock(n: int = 20000) -> dict:
    """Resolution and call overhead of perf_counter_ns on this host."""
    info = time.get_clock_info("perf_counter")
    deltas = []
    t0 = time.perf_counter_ns()
    prev = t0
    for _ in range(n):
        t = time.perf_counter_ns()
        if t != prev:
            deltas.append(t - prev)
        prev = t
    total = time.perf_counter_ns() - t0
    deltas.sort()
    return {
        "implementation": info.implementation,
        "declared_resolution_s": info.resolution,
        "monotonic": info.monotonic,
        "mean_call_overhead_ns": total / n,
        "min_observed_tick_ns": deltas[0] if deltas else None,
        "median_observed_tick_ns": deltas[len(deltas) // 2] if deltas else None,
    }
