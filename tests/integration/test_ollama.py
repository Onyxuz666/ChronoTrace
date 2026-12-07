"""Ollama adapter tests. Offline: httpx.MockTransport (no sockets) or the bundled
stub server bound to 127.0.0.1. Nothing here contacts a real model server."""

from __future__ import annotations

import json

import httpx
import pytest
from typer.testing import CliRunner

from chronotrace.adapters.base import AdapterError, AdapterRequest, AttemptStatus, EventKind
from chronotrace.adapters.ollama import AdapterRefused, OllamaAdapter, is_loopback_url
from chronotrace.adapters.ollama_stub import StubOllama
from chronotrace.analysis.audit import audit_run
from chronotrace.analysis.report import WATERMARK, write_report
from chronotrace.capture.clock import VirtualClock
from chronotrace.capture.runner import ExecutionRefused, execute, init_run
from chronotrace.cli import app
from chronotrace.features.extract import eligible_attempts, featurize_run
from chronotrace.protocol.models import Protocol, ProtocolStatus
from chronotrace.protocol.validate import validate, validate_data
from chronotrace.storage import runio
from tests.conftest import load_cfg

DA, DB = "a" * 64, "b" * 64


def ollama_cfg(base_url="http://127.0.0.1:11434", digests=(DA, DB), **over) -> dict:
    d = load_cfg()
    d["protocol_id"] = "ollama_test"
    d["factors"] = [{"id": "model", "role": "target", "levels": ["a", "b"]}]
    d["metrics"] = [d["metrics"][0]]
    d["workload"].update(prompts_per_bin=1, max_output_tokens=24)
    d["design"].update(blocks=3, repeats=1, warmup_requests_per_block=1, whole_plot_factor="model")
    d["splits"]["heldout_blocks"] = [3]
    d["budget"]["assumed_seconds_per_request"] = 1.0
    d["execution"] = {
        "adapter": "ollama",
        "request_timeout_s": 30,
        "ollama": {
            "base_url": base_url,
            "model_factor": "model",
            "read_timeout_s": 2.0,
            "models": {
                "a": {"tag": "stub-a:1b", "digest": digests[0]},
                "b": {"tag": "stub-b:1b", "digest": digests[1]},
            },
        },
    }
    for k, v in over.items():
        cur = d
        *path, last = k.split(".")
        for part in path:
            cur = cur.setdefault(part, {})
        cur[last] = v
    return d


def approved(data: dict) -> Protocol:
    p = Protocol.model_validate(data)
    return p.model_copy(
        update={
            "review": p.review.model_copy(update={"decision": "approved", "approval_hash": p.content_hash()})
        }
    )


REQ = AdapterRequest("k", 1, {"model": "a"}, "len64-p0", 64, 24, 7)


# ----------------------------------------------------------------- validation


def test_valid_ollama_protocol_needs_approval_to_run(tmp_path):
    res = validate_data(ollama_cfg())
    assert res.status == ProtocolStatus.ready_for_review, [i.code for i in res.issues]
    with pytest.raises(ExecutionRefused, match="approval"):
        init_run(Protocol.model_validate(ollama_cfg()), tmp_path)
    assert validate(approved(ollama_cfg())).status == ProtocolStatus.approved


@pytest.mark.parametrize(
    "changes,code",
    [
        ({"execution.ollama.base_url": "http://192.168.1.5:11434"}, "non_loopback_host"),
        ({"execution.ollama.base_url": "http://api.example.com"}, "non_loopback_host"),
        ({"execution.ollama.model_factor": "nope"}, "model_factor_unknown"),
        ({"privacy.allowed_hosts": ["localhost"]}, "host_not_allowed"),
    ],
)
def test_ollama_blockers(changes, code):
    res = validate_data(ollama_cfg(**changes))
    assert res.status == ProtocolStatus.invalid and code in {i.code for i in res.issues}


def test_unpinned_digest_and_unrealizable_factor_block():
    res = validate_data(ollama_cfg(digests=(None, DB)))
    assert "model_digest_unpinned" in {i.code for i in res.issues}
    d = ollama_cfg()
    d["factors"].append({"id": "stack", "role": "nuisance", "levels": ["x", "y"]})
    assert "factor_unrealizable" in {i.code for i in validate_data(d).issues}
    d = ollama_cfg()
    del d["execution"]["ollama"]["models"]["b"]
    assert "model_map_mismatch" in {i.code for i in validate_data(d).issues}


def test_ollama_warnings():
    d = ollama_cfg(digests=(DA, DA))
    d["execution"]["ollama"]["models"]["b"]["tag"] = "stub-a:1b"
    d["design"]["whole_plot_factor"] = None
    codes = {i.code for i in validate_data(d).issues}
    assert {"same_artifact_multiple_levels", "model_switch_interleaved"} <= codes


def test_split_plot_groups_models_with_their_own_warmups():
    from chronotrace.design.factorial import build_plan
    from chronotrace.design.split import make_assigner

    p = Protocol.model_validate(ollama_cfg(**{"design.repeats": 2}))
    rows = build_plan(p, make_assigner(p))
    for b in (1, 2, 3):
        seq = [(r.cell["model"], r.warmup) for r in rows if r.block == b]
        models = [m for m, _ in seq]
        switches = sum(1 for x, y in zip(models, models[1:], strict=False) if x != y)
        assert switches == 1  # one contiguous sub-block per model
        firsts = [seq[0], seq[len(seq) // 2]]
        assert all(w for _, w in firsts)  # each sub-block starts with a warm-up
    assert len(rows) == 3 * (2 * 2 * 2 + 2)


# ----------------------------------------------------------------- adapter (no sockets)


def mock_adapter(handler, **over) -> OllamaAdapter:
    return OllamaAdapter(Protocol.model_validate(ollama_cfg(**over)), transport=httpx.MockTransport(handler))


def ndjson(*objs) -> bytes:
    return b"".join((o if isinstance(o, bytes) else json.dumps(o).encode()) + b"\n" for o in objs)


DONE = {
    "done": True,
    "done_reason": "length",
    "eval_count": 2,
    "prompt_eval_count": 50,
    "eval_duration": 10,
    "load_duration": 1000,
    "total_duration": 99,
}


def chat(*lines, status=200):
    def handler(req: httpx.Request):
        if req.url.path == "/api/chat":
            handler.bodies.append(json.loads(req.content))
            return httpx.Response(status, content=ndjson(*lines))
        return httpx.Response(404)

    handler.bodies = []
    return handler


def collect(ad):
    return list(ad.stream(REQ, VirtualClock()))


def test_parses_stream_and_b1_aggregates():
    h = chat(
        {"message": {"content": "walnut"}, "done": False},
        {"message": {"content": ""}, "done": False},
        {"message": {"content": " river"}, "done": False},
        DONE,
    )
    ad = mock_adapter(h)
    evs = collect(ad)
    kinds = [e.kind for e in evs]
    assert kinds == [
        EventKind.headers,
        EventKind.content_chunk,
        EventKind.metadata,
        EventKind.content_chunk,
        EventKind.end,
    ]
    assert all(e.token_count is None for e in evs)  # never relabel chunks as tokens
    st = ad.final_stats()
    assert st.eval_count == 2 and st.prompt_eval_count == 50
    assert st.extra["answer_events"] == 2 and "eval_count_eq_answer_events" in st.extra["qa_flags"]
    assert st.extra["copy_match_frac"] == 1.0 and "output_sha256" not in st.extra
    body = h.bodies[0]
    assert body["options"] == {"temperature": 0.0, "seed": 0, "num_predict": 24, "num_ctx": 2048}
    assert body["stream"] is True and body["messages"][0]["content"].startswith("Request ")


def test_reasoning_channel_is_separate_and_flagged():
    ad = mock_adapter(
        chat({"message": {"thinking": "hmm"}, "done": False}, {"message": {"content": "x"}}, DONE)
    )
    evs = collect(ad)
    chans = [e.content_channel for e in evs if e.kind == EventKind.content_chunk]
    assert chans == ["reasoning", "answer"]
    assert "reasoning_channel_present" in ad.final_stats().extra["qa_flags"]


def test_nonce_unique_per_seed_and_optional():
    ad = mock_adapter(chat(DONE))
    b1, _ = ad.request_body(REQ)
    b2, _ = ad.request_body(AdapterRequest("k", 2, {"model": "a"}, "len64-p0", 64, 24, 8))
    assert b1["messages"] != b2["messages"]
    ad2 = mock_adapter(chat(DONE), **{"workload.cache_bust_nonce": False})
    assert ad2.request_body(REQ)[0]["messages"][0]["content"].startswith("Repeat")


@pytest.mark.parametrize(
    "lines,status,expect",
    [
        ((b"{not json",), 200, AttemptStatus.malformed),
        (([1, 2],), 200, AttemptStatus.malformed),
        (({"error": "boom"},), 200, AttemptStatus.error),
        (({"message": {"content": "x"}, "done": False},), 200, AttemptStatus.disconnect),
        (({"error": "model not found"},), 404, AttemptStatus.error),
    ],
)
def test_stream_failures_map_to_statuses(lines, status, expect):
    ad = mock_adapter(chat(*lines, status=status))
    with pytest.raises(AdapterError) as ei:
        collect(ad)
    assert ei.value.status == expect


@pytest.mark.parametrize(
    "exc,expect",
    [
        (httpx.ReadTimeout("t"), AttemptStatus.timeout),
        (httpx.ConnectTimeout("t"), AttemptStatus.timeout),
        (httpx.RemoteProtocolError("x"), AttemptStatus.disconnect),
        (httpx.ConnectError("refused"), AttemptStatus.error),
    ],
)
def test_transport_errors_map_to_statuses(exc, expect):
    def handler(req):
        raise exc

    with pytest.raises(AdapterError) as ei:
        collect(mock_adapter(handler))
    assert ei.value.status == expect


def test_client_hardening():
    ad = mock_adapter(chat(DONE))
    assert ad.client.trust_env is False and ad.client.follow_redirects is False
    assert ad.client.timeout.read == 2.0
    for url in ("http://10.0.0.1:1", "http://example.com", "file:///etc/passwd", "http://127.0.0.1.evil.com"):
        assert not is_loopback_url(url)
    assert is_loopback_url("http://[::1]:11434") and is_loopback_url("http://localhost:1")
    with pytest.raises(AdapterRefused):
        OllamaAdapter(
            Protocol.model_validate(ollama_cfg(**{"execution.ollama.base_url": "http://10.0.0.1:1"}))
        )


def test_prepare_refuses_missing_or_mismatched_artifacts():
    def tags(models):
        def handler(req):
            if req.url.path == "/api/version":
                return httpx.Response(200, json={"version": "0.9.0"})
            if req.url.path == "/api/tags":
                return httpx.Response(200, json={"models": models})
            if req.url.path == "/api/show":
                return httpx.Response(200, json={"template": "t", "details": {}})
            return httpx.Response(404)

        return handler

    both = [{"name": "stub-a:1b", "digest": DA}, {"name": "stub-b:1b", "digest": DB}]
    env = mock_adapter(tags(both)).prepare()
    assert env["artifacts"]["models"]["a"]["digest"] == DA and env["synthetic"] is False
    with pytest.raises(AdapterRefused, match="not present"):
        mock_adapter(tags(both[:1])).prepare()
    with pytest.raises(AdapterRefused, match="digest"):
        mock_adapter(tags([both[0], {"name": "stub-b:1b", "digest": "c" * 64}])).prepare()


# ----------------------------------------------------------------- loopback stub end-to-end


def _run(stub, tmp_path, run_id="r", **over):
    p = approved(ollama_cfg(base_url=stub.base_url, **over))
    rd = init_run(p, tmp_path, run_id=run_id)
    return rd, execute(rd, clock_mode="real")


def test_end_to_end_run_against_loopback_stub(tmp_path):
    with StubOllama(gap_ms=2.0, ttfc_ms=5.0) as stub:
        rd, res = _run(stub, tmp_path)
    assert res.status == "complete", res.reason
    man = runio.read_json(rd / runio.MANIFEST)
    assert man["environment"]["artifacts"]["ollama_version"] == "0.0.0-stub"
    assert man["synthetic"] is True and "stub" in man["data_label"]
    atts = runio.read_jsonl(rd / runio.ATTEMPTS)
    ok = [a for a in atts if not a["warmup"]]
    assert all(a["status"] == "ok" for a in atts)
    for a in ok:
        ss = a["server_stats"]
        assert ss["eval_count"] == 24 and ss["copy_match_frac"] == 1.0 and ss["done_reason"] == "length"
        assert "eval_count_eq_answer_events" in a["qa_flags"]
        assert "chunk_multiplicity_unknown" in a["qa_flags"]
        assert a["content_tokens_from_events"] is None and a["clock_domain"] == "client-perf_counter"
    rows = featurize_run(rd)
    assert all(r["features"]["cov.output_tokens"] == 24.0 for r in rows)  # from B1, not chunk count
    audit = audit_run(rd)
    assert audit["ok"]
    assert audit["b1_vs_b0"]["eval_count_equals_answer_events_frac"] == 1.0
    assert audit["b1_vs_b0"]["client_span_minus_server_eval_ms"]["n"] == len(atts)
    _, mp, rep = write_report(rd)
    assert "## G0 diagnostics" in mp.read_text() and "0.0.0-stub" in mp.read_text()
    assert rep["watermark"] == WATERMARK and mp.read_text().startswith("> **SYNTHETIC")
    # Stub-recorded flush times vs client stamps: same process, same clock.
    assert len(stub.send_log) == len(atts)


def test_virtual_clock_refused_for_real_stack(tmp_path):
    with StubOllama() as stub:
        rd = init_run(approved(ollama_cfg(base_url=stub.base_url)), tmp_path)
        with pytest.raises(ExecutionRefused, match="real clock"):
            execute(rd, clock_mode="virtual")


def test_model_load_flagged_and_excluded(tmp_path):
    with StubOllama(gap_ms=1.0, ttfc_ms=1.0, load_ms=80) as stub:
        rd, res = _run(stub, tmp_path, **{"execution.ollama.load_flag_ms": 50.0})
    assert res.status == "complete"
    atts = runio.read_jsonl(rd / runio.ATTEMPTS)
    assert all("model_load_in_request" in a["qa_flags"] for a in atts)
    assert eligible_attempts(rd) == []
    a = audit_run(rd)
    assert a["qa_flag_counts"]["model_load_in_request"] == len(atts)


def test_read_timeout_records_attempt_and_retries(tmp_path):
    with StubOllama(gap_ms=1.0, fault="stall", stall_s=1.5) as stub:
        rd, res = _run(
            stub,
            tmp_path,
            **{"execution.ollama.read_timeout_s": 0.3, "design.blocks": 2, "splits.heldout_blocks": [2]},
        )
    atts = runio.read_jsonl(rd / runio.ATTEMPTS)
    assert {a["status"] for a in atts} == {"timeout"}
    first = atts[0]
    assert [a["attempt"] for a in atts if a["attempt_key"] == first["attempt_key"]] == [1, 2]
    assert res.status in ("complete", "stopped")


@pytest.mark.parametrize(
    "fault,status",
    [
        ("malformed", "malformed"),
        ("error_line", "error"),
        ("drop", "disconnect"),
        ("no_done", "disconnect"),
        ("http_500", "error"),
    ],
)
def test_stub_faults_end_to_end(tmp_path, fault, status):
    with StubOllama(gap_ms=0.5, fault=fault) as stub:
        rd, _ = _run(stub, tmp_path, **{"design.blocks": 2, "splits.heldout_blocks": [2]})
    atts = runio.read_jsonl(rd / runio.ATTEMPTS)
    assert atts[0]["status"] == status
    assert audit_run(rd)["events"] > 0


def test_resume_refused_when_stack_changes(tmp_path):
    with StubOllama(gap_ms=0.5) as stub:
        rd, res = _run_partial(stub, tmp_path)
        stub.version = "0.0.1-stub"
        with pytest.raises(ExecutionRefused, match="changed"):
            execute(rd, clock_mode="real")
        stub.version = "0.0.0-stub"
        stub.models["stub-b:1b"] = "e" * 64
        with pytest.raises(ExecutionRefused, match="digest"):
            execute(rd, clock_mode="real")
        stub.models["stub-b:1b"] = DB
        assert execute(rd, clock_mode="real").status == "complete"


def _run_partial(stub, tmp_path):
    p = approved(ollama_cfg(base_url=stub.base_url))
    rd = init_run(p, tmp_path)
    return rd, execute(rd, clock_mode="real", stop_after=2)


def test_loopback_calibration_runs():
    from chronotrace.capture.calibrate import loopback_latency

    res = loopback_latency(n_events=20, gap_ms=1.0, repeats=2)["loopback"]
    lat = res["flush_to_stamp_latency_instrumented"]
    assert lat["n"] == 40 and 0 <= lat["median_ms"] < 50


# ----------------------------------------------------------------- CLI pin / approve


def test_cli_pin_then_approve(tmp_path):
    import yaml

    runner = CliRunner()
    with StubOllama() as stub:
        cfg = tmp_path / "p.yaml"
        cfg.write_text(yaml.safe_dump(ollama_cfg(base_url=stub.base_url, digests=(None, None))))
        assert runner.invoke(app, ["validate", str(cfg)]).exit_code == 1
        r = runner.invoke(app, ["pin", str(cfg)])
        assert r.exit_code == 0, r.output
        assert (tmp_path / "p.yaml.bak").exists()
        p = Protocol.model_validate(yaml.safe_load(cfg.read_text()))
        assert p.execution.ollama.models["a"].digest == DA
        r = runner.invoke(app, ["approve", str(cfg)], input="yes\n")
        assert r.exit_code == 1 and validate(p).status == ProtocolStatus.ready_for_review
        r = runner.invoke(app, ["approve", str(cfg)], input=f"approve {p.content_hash()[:8]}\n")
        assert r.exit_code == 0, r.output
        p2 = Protocol.model_validate(yaml.safe_load(cfg.read_text()))
        assert validate(p2).status == ProtocolStatus.approved
        inv = runner.invoke(app, ["inventory", str(cfg)])
        assert inv.exit_code == 0 and DA in inv.output
        r = runner.invoke(app, ["run", str(cfg), "--adapter", "ollama", "--out", str(tmp_path / "runs")])
        assert r.exit_code == 0, r.output
        # Re-pinning resets approval: a changed protocol needs a new human decision.
        assert runner.invoke(app, ["pin", str(cfg)]).exit_code == 0
        p3 = Protocol.model_validate(yaml.safe_load(cfg.read_text()))
        assert validate(p3).status == ProtocolStatus.ready_for_review


def test_live_marker_is_excluded_by_default(pytestconfig):
    assert "not live" in pytestconfig.getoption("markexpr")


def test_phase0_protocol_only_needs_pinning():
    import yaml

    from tests.conftest import ROOT

    data = yaml.safe_load((ROOT / "docs/protocols/phase0_local.yaml").read_text())
    res = validate_data(data)
    assert {i.code for i in res.issues if i.severity == "blocker"} == {"model_digest_unpinned"}
    for i, spec in enumerate(data["execution"]["ollama"]["models"].values()):
        spec["digest"] = str(i) * 64
    res = validate_data(data)
    assert res.status == ProtocolStatus.ready_for_review, [i.code for i in res.issues]
    from chronotrace.protocol.budget import estimate

    est = estimate(Protocol.model_validate(data))
    assert est["total_planned_attempts"] == 40 and est["warmup_attempts"] == 8


# ----------------------------------------------------------------- data-quality additions (group 1)


def test_provenance_recorded_and_resume_refused_on_code_change(tmp_path, monkeypatch):
    import chronotrace.capture.runner as runner_mod

    with StubOllama(gap_ms=0.5) as stub:
        rd, _ = _run_partial(stub, tmp_path)
        code = runio.read_json(rd / runio.MANIFEST)["software"]["code"]
        assert len(code["source_sha256"]) == 64 and "git_commit" in code
        monkeypatch.setattr(runner_mod, "code_provenance", lambda: {**code, "source_sha256": "0" * 64})
        with pytest.raises(ExecutionRefused, match="source"):
            execute(rd, clock_mode="real")


@pytest.mark.parametrize(
    "vram,flag,excluded",
    [(0.5, "gpu_residency_violation", True), (None, "gpu_residency_unknown", False)],
)
def test_gpu_residency_checked_after_each_request(tmp_path, vram, flag, excluded):
    with StubOllama(gap_ms=0.5, vram_frac=vram) as stub:
        rd, res = _run(stub, tmp_path)
    assert res.status == "complete"
    atts = runio.read_jsonl(rd / runio.ATTEMPTS)
    assert all(flag in a["qa_flags"] for a in atts)
    assert all(a["server_stats"]["vram_frac"] == vram for a in atts)
    assert (eligible_attempts(rd) == []) is excluded


def test_partial_offload_only_flagged_when_not_required(tmp_path):
    with StubOllama(gap_ms=0.5, vram_frac=0.5) as stub:
        rd, _ = _run(stub, tmp_path, **{"execution.ollama.require_full_gpu": False})
    atts = runio.read_jsonl(rd / runio.ATTEMPTS)
    assert all("partial_gpu_offload" in a["qa_flags"] for a in atts)
    assert eligible_attempts(rd)


def test_full_residency_not_flagged(tmp_path):
    with StubOllama(gap_ms=0.5) as stub:
        rd, _ = _run(stub, tmp_path)
    atts = runio.read_jsonl(rd / runio.ATTEMPTS)
    assert all(a["server_stats"]["vram_frac"] == 1.0 for a in atts)
    assert not any(f.startswith("gpu_residency") for a in atts for f in a["qa_flags"])


def test_output_hash_determinism_measured_input_and_host_state(tmp_path):
    with StubOllama(gap_ms=0.5) as stub:
        rd, _ = _run(stub, tmp_path, **{"privacy.content_retention": "hash"})
    atts = runio.read_jsonl(rd / runio.ATTEMPTS)
    assert all(len(a["server_stats"]["output_sha256"]) == 64 for a in atts)
    assert all(a["host_state"] is not None and "cpu_pct" in a["host_state"] for a in atts)
    audit = audit_run(rd)
    assert audit["output_determinism"]["modal_output_frac"] == 1.0
    assert audit["host_state"]["n_attempts"] == len(atts)
    rows = featurize_run(rd)
    assert all(r["features"]["cov.input_tokens_measured"] > 0 for r in rows)
    assert all(r["features"]["nui.cpu_pct"] is not None for r in rows)
    _, mp, rep = write_report(rd)
    text = mp.read_text()
    assert "Output determinism: 100.0%" in text and "## Code provenance" in text
    ctrls = rep["results"]["controls"]
    x1 = next(v for k, v in ctrls.items() if k.endswith(":nuisance_x1"))
    assert "nui.cpu_pct" in x1["columns"] and x1["flag"] in ("ok", "nuisance_predicts_target")
    assert any(k.endswith(":measured_length_baseline") for k in ctrls)


def test_output_hash_absent_without_retention(tmp_path):
    with StubOllama(gap_ms=0.5) as stub:
        rd, _ = _run(stub, tmp_path)
    assert all("output_sha256" not in a["server_stats"] for a in runio.read_jsonl(rd / runio.ATTEMPTS))
    assert audit_run(rd)["output_determinism"] is None
