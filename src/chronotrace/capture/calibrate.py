"""Real-clock replay calibration: emit a known gap schedule with real sleeps and
measure what the runner's timestamping observes. Reports measured error; it does
not assert a tolerance (that is set from these measurements before a pilot)."""

from __future__ import annotations

import numpy as np

from chronotrace.adapters.base import AdapterEvent, AdapterRequest, EventKind  # noqa: F401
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


def loopback_latency(n_events: int = 100, gap_ms: float = 5.0, repeats: int = 5) -> dict:
    """End-to-end instrument check on loopback: a stub Ollama server flushes NDJSON lines
    at a scripted gap and records the flush time; the real adapter + client clock stamp
    each parsed event. Same process, same perf_counter domain, so latency is exact.
    A bare (unparsed) read of the same stream measures the adapter's parsing overhead."""
    import httpx

    from chronotrace.adapters.ollama import OllamaAdapter
    from chronotrace.adapters.ollama_stub import StubOllama
    from chronotrace.protocol.models import (
        Budget,
        Design,
        Execution,
        Factor,
        Hypothesis,
        Metric,
        OllamaModel,
        OllamaOptions,
        Protocol,
        Splits,
        WorkloadTemplate,
    )

    clock = MonotonicClock()
    inst, bare, gap_err = [], [], []
    with StubOllama(models={"stub:1b": "c" * 64}, gap_ms=gap_ms, ttfc_ms=5.0) as stub:
        p = Protocol(
            protocol_id="calibration",
            research_question="loopback instrument calibration only",
            construct="instrument latency",
            hypotheses=[
                Hypothesis(
                    id="h",
                    null="calibration only, no hypothesis",
                    alternative="calibration only, no alternative",
                    measurable_prediction="latency distribution reported",
                    falsification_rule="not applicable to calibration",
                    primary_endpoint_id="m",
                )
            ],
            population="stub",
            factors=[Factor(id="model", role="target", levels=["s"])],
            workload=WorkloadTemplate(
                registry_id="synthetic_fixed_copy",
                length_bins=[256],
                prompts_per_bin=1,
                max_output_tokens=n_events,
            ),
            design=Design(random_seed=0, blocks=2, repeats=1),
            splits=Splits(policy="leave_block_out", heldout_blocks=[2]),
            metrics=[Metric(id="m", target_factor="model", feature_sets=["T0"])],
            budget=Budget(max_requests=10, max_tokens=10**6, max_wall_seconds=600),
            execution=Execution(
                adapter="ollama",
                ollama=OllamaOptions(
                    base_url=stub.base_url,
                    model_factor="model",
                    models={"s": OllamaModel(tag="stub:1b", digest="c" * 64)},
                ),
            ),
        )
        adapter = OllamaAdapter(p)
        for r in range(repeats):
            req = AdapterRequest("calib", 1, {"model": "s"}, "len256-p0", 256, n_events, r)
            stamps = [
                clock.now_ns() for ev in adapter.stream(req, clock) if ev.kind == EventKind.content_chunk
            ]
            sends = stub.send_log[-1]
            inst += [(a - b) / 1e6 for a, b in zip(stamps, sends, strict=False)]
            gap_err += list(np.diff(np.asarray(stamps)) / 1e6 - np.diff(np.asarray(sends)) / 1e6)
            body, _ = adapter.request_body(req)
            with (
                httpx.Client(base_url=stub.base_url, trust_env=False) as c,
                c.stream("POST", "/api/chat", json=body) as resp,
            ):
                bstamps = [clock.now_ns() for line in resp.iter_lines() if line]
            bare += [(a - b) / 1e6 for a, b in zip(bstamps, stub.send_log[-1], strict=False)]
        adapter.close()

    def summ(x):
        a = np.asarray(x)
        return {
            "n": int(a.size),
            "median_ms": float(np.median(a)),
            "p95_ms": float(np.percentile(a, 95)),
            "max_ms": float(a.max()),
        }

    return {
        "clock": measure_clock(),
        "loopback": {
            "intended_gap_ms": gap_ms,
            "flush_to_stamp_latency_instrumented": summ(inst),
            "flush_to_stamp_latency_bare_read": summ(bare),
            "gap_error_ms_vs_server_flush": summ(np.abs(gap_err)),
        },
        "note": "Stub server, same process. Measures HTTP framing + parsing + stamping on this "
        "host, not Ollama's own scheduling. Set the G0 tolerance from repeated runs.",
    }
