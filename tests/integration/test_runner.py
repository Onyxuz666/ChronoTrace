from __future__ import annotations

import json
import socket

import pytest
from typer.testing import CliRunner

from chronotrace.analysis.audit import audit_run
from chronotrace.analysis.report import WATERMARK, write_report
from chronotrace.capture.runner import CancelToken, ExecutionRefused, execute, init_run
from chronotrace.cli import app
from chronotrace.hashing import sha256_file
from chronotrace.protocol.models import Protocol
from chronotrace.storage import runio
from chronotrace.storage.schemas import SCHEMAS, AttemptRecord, EventRecord, schema_json
from tests.conftest import ROOT, load_cfg, patch


def _p(cfg, **ch):
    return Protocol.model_validate(patch(cfg, **ch))


def _strip_wall(path):
    return [{k: v for k, v in r.items() if k != "wall_utc"} for r in runio.read_jsonl(path)]


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refuse(*a, **k):
        raise AssertionError("network access attempted during an offline test")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)


def test_fake_runs_are_reproducible(tmp_path, small_cfg):
    p = _p(small_cfg)
    a = init_run(p, tmp_path / "a", run_id="fixed")
    b = init_run(p, tmp_path / "b", run_id="fixed")
    execute(a), execute(b)
    assert sha256_file(a / runio.EVENTS) == sha256_file(b / runio.EVENTS)
    assert _strip_wall(a / runio.ATTEMPTS) == _strip_wall(b / runio.ATTEMPTS)
    for rec in runio.read_jsonl(a / runio.EVENTS):
        EventRecord.model_validate(rec)
    for rec in runio.read_jsonl(a / runio.ATTEMPTS):
        AttemptRecord.model_validate(rec)


def test_stop_and_resume_equals_uninterrupted(tmp_path, small_cfg):
    p = _p(small_cfg)
    ref = init_run(p, tmp_path / "ref", run_id="x")
    execute(ref)
    rd = init_run(p, tmp_path / "res", run_id="x")
    r1 = execute(rd, stop_after=5)
    assert r1.status == "paused" and r1.attempts_written == 5
    assert runio.read_json(rd / runio.MANIFEST)["status"] == "paused"
    r2 = execute(rd)
    assert r2.status == "complete"
    assert sha256_file(rd / runio.EVENTS) == sha256_file(ref / runio.EVENTS)
    assert _strip_wall(rd / runio.ATTEMPTS) == _strip_wall(ref / runio.ATTEMPTS)
    assert execute(rd).attempts_written == 0  # idempotent: nothing left to do
    assert audit_run(rd)["ok"]


def test_cancel_token_and_cancel_file(tmp_path, small_cfg):
    rd = init_run(_p(small_cfg), tmp_path)
    tok = CancelToken()
    seen = []

    def cb(rec):
        seen.append(rec)
        if len(seen) == 3:
            tok.cancel("test")

    res = execute(rd, cancel=tok, on_attempt=cb)
    assert res.status == "paused" and res.attempts_written == 3
    (rd / runio.CANCEL).write_text("x")
    assert execute(rd).attempts_written == 0
    (rd / runio.CANCEL).unlink()
    assert execute(rd).status == "complete"


def test_budget_guard_counts_in_flight_reservations(small_cfg):
    from chronotrace.protocol.budget import BudgetExceeded, BudgetGuard, per_attempt_token_bound

    per = per_attempt_token_bound(_p(small_cfg))
    g = BudgetGuard(max_attempts=3, max_tokens=10**9, max_wall_seconds=1e9)
    for _ in range(3):
        g.reserve(per)
        g.settle(per, 0, 0.0)  # unreported usage is charged at the full reservation
    assert g.tokens_used == 3 * per
    with pytest.raises(BudgetExceeded, match="attempt cap"):
        g.reserve(per)
    cap = per * 4 + per // 2
    g2 = BudgetGuard(max_attempts=99, max_tokens=cap, max_wall_seconds=1e9)
    with pytest.raises(BudgetExceeded, match="token cap"):
        for _ in range(5):
            g2.reserve(per)  # never settled: still in flight
    assert g2.tokens_used + g2.reserved_tokens <= cap


def test_tampered_tighter_protocol_is_refused(tmp_path, small_cfg):
    rd = init_run(_p(small_cfg), tmp_path)
    data = runio.read_json(rd / runio.PROTOCOL)
    data["budget"]["max_tokens"] = 100
    runio.write_json_atomic(rd / runio.PROTOCOL, data)
    man = runio.read_json(rd / runio.MANIFEST)
    man["protocol_hash"] = Protocol.model_validate(data).content_hash()
    runio.write_json_atomic(rd / runio.MANIFEST, man)
    with pytest.raises(ExecutionRefused, match="invalid"):
        execute(rd)


def test_runtime_budget_stop_is_recorded(tmp_path, small_cfg):
    p = _p(small_cfg)
    rd = init_run(p, tmp_path)
    man = runio.read_json(rd / runio.MANIFEST)
    from chronotrace.protocol.budget import BudgetGuard

    g = BudgetGuard.from_protocol(p)
    man["budget"] = {"attempts_used": g.max_attempts - 2, "tokens_used": 0, "wall_seconds_used": 0}
    runio.write_json_atomic(rd / runio.MANIFEST, man)
    res = execute(rd)
    assert res.status == "stopped" and "budget" in res.reason and res.attempts_written == 2
    a = audit_run(rd)
    assert a["completion_rate"] < 1.0  # partial data retained and labelled incomplete


def test_crash_recovery_drops_only_uncommitted_tail(tmp_path, small_cfg):
    rd = init_run(_p(small_cfg), tmp_path, run_id="crash")
    execute(rd, stop_after=4)
    committed = runio.read_jsonl(rd / runio.EVENTS)
    orphan = dict(committed[-1], request_id="orphan", attempt=1)
    runio.append_jsonl(rd / runio.EVENTS, [orphan])
    with (rd / runio.EVENTS).open("a") as fh:
        fh.write('{"partial": tr')  # torn write
    with (rd / runio.ATTEMPTS).open("a") as fh:
        fh.write('{"attempt_key": "tor')
    res = execute(rd)
    assert res.status == "complete"
    events = runio.read_jsonl(rd / runio.EVENTS)
    assert events[: len(committed)] == committed
    assert not any(e["request_id"] == "orphan" for e in events)
    rec = runio.read_json(rd / runio.MANIFEST)["recovery"]
    assert rec and rec[0]["uncommitted_events_dropped"] == 1
    assert audit_run(rd)["ok"]


def test_faults_retry_with_new_attempt_ids_and_denominators(tmp_path, small_cfg):
    p = _p(small_cfg, **{"execution.fake.fault_rate": 0.5, "budget.max_retry": 1})
    rd = init_run(p, tmp_path)
    assert execute(rd).status == "complete"
    atts = runio.read_jsonl(rd / runio.ATTEMPTS)
    fails = [a for a in atts if a["status"] != "ok"]
    assert fails, "fixture should inject failures"
    keys = [(a["attempt_key"], a["attempt"]) for a in atts]
    assert len(keys) == len(set(keys))
    for k in {a["attempt_key"] for a in atts}:
        mine = [a for a in atts if a["attempt_key"] == k]
        assert [a["attempt"] for a in mine] == list(range(1, len(mine) + 1))
        assert len(mine) <= 2 and sum(a["final"] for a in mine) == 1
    audit = audit_run(rd)
    assert audit["ok"]
    assert sum(audit["attempt_status_counts"].values()) == len(atts)
    assert set(audit["attempt_status_counts"]) - {"ok"} <= {"timeout", "disconnect", "malformed"}


def test_refusals(tmp_path, small_cfg):
    with pytest.raises(ExecutionRefused):
        init_run(_p(small_cfg, **{"execution.adapter": "ollama"}), tmp_path)
    with pytest.raises(ExecutionRefused):
        init_run(_p(small_cfg, **{"budget.max_requests": 3}), tmp_path)
    rd = init_run(_p(small_cfg), tmp_path, run_id="t")
    data = runio.read_json(rd / runio.PROTOCOL)
    data["workload"]["max_output_tokens"] = 4000
    runio.write_json_atomic(rd / runio.PROTOCOL, data)
    with pytest.raises(ExecutionRefused, match="hash"):
        execute(rd)
    with pytest.raises(ExecutionRefused, match="exists"):
        init_run(_p(small_cfg), tmp_path, run_id="t")


def test_report_watermarks_synthetic_and_audits_leakage(tmp_path, small_cfg):
    cfg = patch(small_cfg, **{"factors.0.levels": ["CANARYm1", "CANARYm2"]})
    rd = init_run(_p(cfg), tmp_path)
    execute(rd)
    jp, mp, rep = write_report(rd)
    assert rep["synthetic"] and rep["watermark"] == WATERMARK
    md = mp.read_text()
    assert md.startswith(f"> **{WATERMARK}") and md.rstrip().endswith(f"{WATERMARK}**")
    assert "NOT inter-token times" in md
    assert rep["leakage_audit"]["ok"] and rep["audit"]["ok"]
    feats = (rd / runio.FEATURES).read_text()
    assert "CANARY" not in feats and "synth_s" not in feats
    assert json.loads(jp.read_text())["evidence_status"] == "exploratory / synthetic"


def test_features_ignore_manifest_labels(tmp_path, small_cfg):
    """Identical traces with rewritten labels must give identical features."""
    from chronotrace.features.extract import featurize_run

    rd = init_run(_p(small_cfg), tmp_path)
    execute(rd)
    before = featurize_run(rd)
    atts = runio.read_jsonl(rd / runio.ATTEMPTS)
    for a in atts:
        a["cell"] = {k: "RELABELLED" for k in a["cell"]}
    (rd / runio.ATTEMPTS).write_text("")
    runio.append_jsonl(rd / runio.ATTEMPTS, atts)
    assert featurize_run(rd) == before


def test_sealed_confirmation_never_analyzed(tmp_path, small_cfg):
    from chronotrace.features.extract import eligible_attempts

    p = _p(small_cfg, **{"design.blocks": 4, "splits.confirmation_blocks": [4]})
    rd = init_run(p, tmp_path)
    execute(rd)
    assert all(a["split"] != "confirm" for a in eligible_attempts(rd))
    assert audit_run(rd)["sealed_confirmation_attempts"] > 0


def test_committed_schemas_are_current():
    for name in SCHEMAS:
        path = ROOT / "schemas" / f"{name}.schema.json"
        assert path.read_text() == schema_json(name), f"run: chronotrace export-schemas ({name})"


def test_cli_smoke_and_exit_codes(tmp_path):
    runner = CliRunner()
    cfg = str(ROOT / "configs" / "smoke.yaml")
    r = runner.invoke(app, ["validate", cfg])
    assert r.exit_code == 0 and "ready_for_review" in r.output
    bad = tmp_path / "bad.yaml"
    bad.write_text(
        (ROOT / "configs" / "smoke.yaml").read_text().replace("max_requests: 200", "max_requests: 2")
    )
    r = runner.invoke(app, ["validate", str(bad), "--json"])
    assert r.exit_code == 1 and json.loads(r.output)["status"] == "invalid"
    r = runner.invoke(app, ["run", str(bad), "--out", str(tmp_path / "x")])
    assert r.exit_code == 2
    r = runner.invoke(app, ["run", cfg, "--adapter", "ollama", "--out", str(tmp_path / "x")])
    assert r.exit_code == 2
    r = runner.invoke(app, ["smoke", "--config", cfg, "--out", str(tmp_path / "s")])
    assert r.exit_code == 0, r.output
    run_dir = next((tmp_path / "s").iterdir())
    for f in ("manifest.json", "report.md", "report.json", "events.jsonl", "features.jsonl"):
        assert (run_dir / f).exists()
    assert runner.invoke(app, ["audit", str(run_dir)]).exit_code == 0
    r = runner.invoke(app, ["plan", str(ROOT / "configs" / "phase2_plan.yaml"), "--json"])
    assert r.exit_code == 0 and json.loads(r.output)["budget"]["total_planned_attempts"] == 768


def test_virtual_runs_record_no_host_state(tmp_path):
    rd = init_run(Protocol.model_validate(load_cfg()), tmp_path)
    execute(rd)
    atts = runio.read_jsonl(rd / runio.ATTEMPTS)
    assert all(a["host_state"] is None for a in atts)
    assert audit_run(rd)["host_state"] is None
