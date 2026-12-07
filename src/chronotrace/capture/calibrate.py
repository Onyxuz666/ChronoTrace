"""Real-clock replay calibration: emit a known gap schedule with real sleeps and
measure what the runner's timestamping observes. Reports measured error; it does
not assert a tolerance (that is set from these measurements before a pilot)."""

from __future__ import annotations

import numpy as np

from chronotrace.adapters.base import AdapterEvent, AdapterRequest, EventKind
from chronotrace.adapters.fake import ScriptedAdapter
from chronotrace.capture.clock import MonotonicClock, measure_clock


def replay_error(n_events: int = 50, gap_ms: float = 5.0) -> dict:
    clock = MonotonicClock()
    gap_ns = int(gap_ms * 1e6)
    script = [
        (gap_ns, AdapterEvent(EventKind.content_chunk, byte_count=4, token_count=1, source_seq=i))
        for i in range(n_events)
    ]
    adapter = ScriptedAdapter(script)
    req = AdapterRequest("calib", 1, {}, "calib", 0, n_events, 0)
    stamps = [clock.now_ns()]
    for _ in adapter.stream(req, clock):
        stamps.append(clock.now_ns())
    observed = np.diff(np.asarray(stamps)) / 1e6
    err = observed - gap_ms
    return {
        "clock": measure_clock(),
        "replay": {
            "intended_gap_ms": gap_ms,
            "n": n_events,
            "observed_gap_ms_median": float(np.median(observed)),
            "error_ms_median": float(np.median(err)),
            "error_ms_p95": float(np.percentile(err, 95)),
            "error_ms_max": float(err.max()),
            "error_ms_min": float(err.min()),
        },
        "note": "Sleep-scheduler error on this host; set G0 tolerances from repeated runs.",
    }
