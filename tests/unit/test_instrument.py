"""Instrument fixtures with exact oracles on a virtual clock."""

from __future__ import annotations

import pytest

from chronotrace.adapters.base import AdapterError, AdapterEvent, AttemptStatus, EventKind
from chronotrace.adapters.fake import ScriptedAdapter
from chronotrace.capture.clock import VirtualClock
from chronotrace.capture.runner import CancelToken, _run_attempt
from chronotrace.features.extract import TimingTrace, extract
from chronotrace.protocol.models import Protocol
from tests.conftest import load_cfg

MS = 1_000_000
ROW = {
    "attempt_key": "k1",
    "block": 1,
    "cell": {"model": "synth_m1", "stack": "synth_s1"},
    "prompt_family": "len64-p0",
    "length_bin": 64,
    "order": 0,
    "split": "train",
    "warmup": False,
    "repeat": 1,
}


def chunk(seq, tokens=1, nbytes=4):
    return AdapterEvent(
        EventKind.content_chunk,
        byte_count=nbytes,
        token_count=tokens,
        content_channel="answer",
        source_seq=seq,
    )


def run(script, tpe=True, timeout_s=60.0, cancel=None):
    p = Protocol.model_validate(load_cfg())
    return _run_attempt(
        p,
        "r",
        ROW,
        1,
        ScriptedAdapter(script),
        VirtualClock(),
        int(timeout_s * 1e9),
        cancel or CancelToken(),
        tpe,
    )


def trace_of(events, tpe=True):
    start = next(e["t_ns"] for e in events if e["kind"] == "request_start")
    content = [e for e in events if e["kind"] == "content_chunk" and (e["byte_count"] or 0) > 0]
    toks = sum(e["token_count"] for e in content) if tpe else None
    return TimingTrace(start, tuple(e["t_ns"] for e in content), 64, toks)


def test_constant_gap_exact_oracle():
    script = [(50 * MS, chunk(i)) for i in range(40)] + [(0, AdapterEvent(EventKind.end))]
    rec, ev = run(script)
    assert rec["status"] == "ok"
    ts = [e["t_ns"] for e in ev if e["kind"] == "content_chunk"]
    assert [b - a for a, b in zip(ts, ts[1:], strict=False)] == [50 * MS] * 39
    f, missing = extract(trace_of(ev))
    assert f["icg.ttfc_s"] == pytest.approx(0.05)
    assert f["icg.mean_s"] == pytest.approx(0.05) and f["icg.median_s"] == pytest.approx(0.05)
    assert f["icg.cv"] == pytest.approx(0.0) and f["icg.mad_s"] == 0.0
    assert f["icg.acf1"] is None and missing["icg.acf1"] == "undefined"  # zero variance
    assert f["cov.output_tokens"] == 40.0


def test_alternating_gaps_have_negative_lag1_autocorrelation():
    script = [((10 if i % 2 else 30) * MS, chunk(i)) for i in range(60)]
    script.append((0, AdapterEvent(EventKind.end)))
    _, ev = run(script)
    f, _ = extract(trace_of(ev))
    assert f["icg.acf1"] == pytest.approx(-1.0, abs=0.05)
    assert f["icg.acf2"] == pytest.approx(1.0, abs=0.1)


def test_burst_and_chunk_aggregation_token_semantics():
    script = [(80 * MS if i % 4 else 5 * MS, chunk(i, tokens=3, nbytes=12)) for i in range(40)]
    script.append((0, AdapterEvent(EventKind.end)))
    rec, ev = run(script)
    assert rec["content_tokens_from_events"] == 120
    f, _ = extract(trace_of(ev))
    assert f["cov.output_tokens"] == 120.0
    assert f["icg.burst_frac"] > 0  # short gaps relative to median exist


def test_unknown_chunk_multiplicity_is_never_relabelled_as_tokens():
    script = [(10 * MS, chunk(i, tokens=None)) for i in range(10)] + [(0, AdapterEvent(EventKind.end))]
    rec, ev = run(script, tpe=False)
    assert "chunk_multiplicity_unknown" in rec["qa_flags"]
    assert rec["content_tokens_from_events"] is None
    f, missing = extract(trace_of(ev, tpe=False))
    assert f["cov.output_tokens"] is None and missing["cov.output_tokens"] == "chunk_multiplicity_unknown"


def test_metadata_only_stream():
    script = [
        (5 * MS, AdapterEvent(EventKind.metadata, byte_count=0, source_seq=0)),
        (5 * MS, chunk(1, tokens=0, nbytes=0)),
        (0, AdapterEvent(EventKind.end)),
    ]
    rec, ev = run(script)
    assert "no_content" in rec["qa_flags"]
    f, missing = extract(trace_of(ev))
    assert f["icg.ttfc_s"] is None and missing["icg.ttfc_s"] == "no_content"


def test_zero_gap_retained_and_flagged():
    script = [(10 * MS, chunk(0)), (0, chunk(1)), (10 * MS, chunk(2)), (0, AdapterEvent(EventKind.end))]
    rec, ev = run(script)
    assert "zero_gap_present" in rec["qa_flags"] and "negative_delta" not in rec["qa_flags"]
    assert len([e for e in ev if e["kind"] == "content_chunk"]) == 3


def test_one_event_stream():
    rec, ev = run([(10 * MS, chunk(0)), (0, AdapterEvent(EventKind.end))])
    assert "single_content_event" in rec["qa_flags"]
    f, missing = extract(trace_of(ev))
    assert f["icg.ttfc_s"] == pytest.approx(0.01)
    assert f["icg.mean_s"] is None and missing["icg.mean_s"].startswith("n_gaps=0")


def test_duplicate_and_out_of_order_source_events_flagged():
    rec, _ = run(
        [(1 * MS, chunk(1)), (1 * MS, chunk(1)), (1 * MS, chunk(0)), (0, AdapterEvent(EventKind.end))]
    )
    assert {"duplicate_source_seq", "out_of_order_source_seq"} <= set(rec["qa_flags"])


@pytest.mark.parametrize("status", [AttemptStatus.disconnect, AttemptStatus.malformed])
def test_adapter_failures_recorded_not_raised(status):
    rec, ev = run([(1 * MS, chunk(0)), (1 * MS, AdapterError(status))])
    assert rec["status"] == status.value
    assert ev[-1]["kind"] == "error" and ev[-1]["status"] == status.value


def test_timeout_boundary():
    rec, ev = run([(1 * MS, chunk(0)), (2_000 * MS, chunk(1))], timeout_s=1.0)
    assert rec["status"] == "timeout"
    assert [e["kind"] for e in ev][-1] == "error"
    assert sum(1 for e in ev if e["kind"] == "content_chunk") == 1  # late chunk not recorded


def test_missing_end_flagged():
    rec, _ = run([(1 * MS, chunk(0)), (1 * MS, chunk(1))])
    assert "missing_end" in rec["qa_flags"]


def test_mid_attempt_cancel():
    tok = CancelToken()
    tok.cancel("test")
    rec, ev = run([(1 * MS, chunk(0)), (1 * MS, chunk(1))], cancel=tok)
    assert rec["status"] == "cancelled" and ev[-1]["status"] == "cancelled"


def test_adapter_bug_is_recorded():
    class Broken(ScriptedAdapter):
        def stream(self, request, clock):
            yield chunk(0)
            raise ZeroDivisionError

    p = Protocol.model_validate(load_cfg())
    rec, ev = _run_attempt(p, "r", ROW, 1, Broken([]), VirtualClock(), 10**12, CancelToken(), True)
    assert rec["status"] == "error" and "adapter_exception" in ev[-1]["status"]


def test_virtual_clock_cannot_go_backwards():
    with pytest.raises(ValueError):
        VirtualClock().sleep_ns(-1)
