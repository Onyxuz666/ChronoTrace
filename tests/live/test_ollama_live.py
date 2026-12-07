"""Opt-in checks against a REAL local Ollama server. Never run by default.

    CHRONOTRACE_LIVE_MODEL=llama3.2:1b uv run pytest -m live -o addopts=""

Optional: CHRONOTRACE_LIVE_URL (default http://127.0.0.1:11434). These tests make a
couple of tiny local generations; they are instrument checks, not experiments, and
write nothing to data/.
"""

from __future__ import annotations

import os

import pytest

from chronotrace.adapters.base import AdapterRequest, EventKind
from chronotrace.adapters.ollama import OllamaAdapter
from chronotrace.capture.clock import MonotonicClock
from chronotrace.protocol.models import Protocol
from tests.integration.test_ollama import ollama_cfg

MODEL = os.environ.get("CHRONOTRACE_LIVE_MODEL")
URL = os.environ.get("CHRONOTRACE_LIVE_URL", "http://127.0.0.1:11434")

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(not MODEL, reason="set CHRONOTRACE_LIVE_MODEL to run live checks"),
]


def _adapter() -> OllamaAdapter:
    probe = OllamaAdapter(Protocol.model_validate(ollama_cfg(base_url=URL)))
    digest = probe.inventory()["models"][MODEL]["digest"]
    probe.close()
    d = ollama_cfg(base_url=URL, digests=(digest, digest))
    for spec in d["execution"]["ollama"]["models"].values():
        spec["tag"] = MODEL
    return OllamaAdapter(Protocol.model_validate(d))


def test_live_inventory_and_prepare():
    ad = _adapter()
    env = ad.prepare()
    assert env["artifacts"]["ollama_version"] and env["synthetic"] is False
    ad.close()


def test_live_stream_monotonic_and_counts():
    ad = _adapter()
    clock = MonotonicClock()
    req = AdapterRequest("live", 1, {"model": "a"}, "len64-p0", 64, 32, 1)
    stamps = [(clock.now_ns(), ev) for ev in ad.stream(req, clock)]
    ts = [t for t, _ in stamps]
    assert ts == sorted(ts)
    st = ad.final_stats()
    assert st is not None and st.eval_count and st.eval_count <= 32
    n_answer = sum(
        1 for _, e in stamps if e.kind == EventKind.content_chunk and e.content_channel == "answer"
    )
    # Report, don't assume, chunk multiplicity.
    print(f"eval_count={st.eval_count} answer_events={n_answer} extra={st.extra}")
    ad.close()
