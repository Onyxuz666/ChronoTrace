"""Run audit: integrity, completeness, QA flags and split isolation on actual data."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np

from chronotrace.design.factorial import cell_key
from chronotrace.design.split import audit_isolation
from chronotrace.features.extract import EXCLUSION_FLAGS
from chronotrace.hashing import sha256_file
from chronotrace.protocol.models import Protocol
from chronotrace.storage import runio

EVENT_KEYS = {
    "schema_version",
    "run_id",
    "session_id",
    "request_id",
    "attempt",
    "seq",
    "clock_domain",
    "boundary",
    "kind",
    "t_ns",
    "content_channel",
    "byte_count",
    "token_count",
    "source_seq",
    "status",
}


def _summ(x: list[float]) -> dict | None:
    if not x:
        return None
    a = np.asarray(x, dtype=float)
    return {
        "n": int(a.size),
        "median": float(np.median(a)),
        "p05": float(np.percentile(a, 5)),
        "p95": float(np.percentile(a, 95)),
        "min": float(a.min()),
        "max": float(a.max()),
    }


def b1_vs_b0(attempts: list[dict], by_attempt: dict) -> dict | None:
    """G0 diagnostics for adapters with server aggregates (descriptive only):
    agreement of server eval_count with client answer events, and server decode time
    vs the client-observed first-to-last answer span."""
    rows = [
        a
        for a in attempts
        if a["status"] == "ok" and (a.get("server_stats") or {}).get("eval_count") is not None
    ]
    if not rows:
        return None
    agree, diff_ms, ratio = 0, [], []
    for a in rows:
        ss = a["server_stats"]
        evs = sorted(by_attempt.get((a["attempt_key"], a["attempt"]), []), key=lambda e: e["seq"])
        ans = [
            e["t_ns"]
            for e in evs
            if e["kind"] == "content_chunk"
            and (e["byte_count"] or 0) > 0
            and e["content_channel"] in (None, "answer")
        ]
        if ss["eval_count"] == len(ans):
            agree += 1
        if ss.get("eval_duration_ns") and len(ans) >= 2:
            span = ans[-1] - ans[0]
            diff_ms.append((span - ss["eval_duration_ns"]) / 1e6)
            ratio.append(span / ss["eval_duration_ns"])
    return {
        "n_attempts": len(rows),
        "eval_count_equals_answer_events_frac": agree / len(rows),
        "client_span_minus_server_eval_ms": _summ(diff_ms),
        "client_span_over_server_eval_ratio": _summ(ratio),
        "note": "descriptive; a 1:1 count does not by itself prove one token per event",
    }


def output_determinism(attempts: list[dict]) -> dict | None:
    """Fraction of successful measured attempts whose output hash equals the modal output
    of their cell x prompt-family group (requires content_retention: hash). With
    temperature 0 and a copy task the expected value is 1.0; lower values mean the
    'same condition' did not produce the same computation, which inflates timing variance.
    The cache-bust nonce makes prompts differ slightly, so this is a check, not a proof."""
    groups: dict[tuple, list[str]] = {}
    for a in attempts:
        h = (a.get("server_stats") or {}).get("output_sha256")
        if a["final"] and a["status"] == "ok" and not a["warmup"] and h:
            groups.setdefault((cell_key(a["cell"]), a["prompt_family"]), []).append(h)
    if not groups:
        return None
    n = sum(len(v) for v in groups.values())
    modal = sum(Counter(v).most_common(1)[0][1] for v in groups.values())
    return {
        "n_attempts": n,
        "n_groups": len(groups),
        "groups_single_output": sum(1 for v in groups.values() if len(set(v)) == 1),
        "modal_output_frac": modal / n,
    }


def host_state_summary(attempts: list[dict]) -> dict | None:
    rows = [a["host_state"] for a in attempts if a.get("host_state")]
    if not rows:
        return None
    keys = ("cpu_pct", "mem_pct", "gpu_temp_c", "gpu_sm_clock_mhz", "gpu_power_w")
    return {
        "n_attempts": len(rows),
        "on_battery_attempts": sum(1 for r in rows if r.get("on_battery")),
        **{k: _summ([r[k] for r in rows if isinstance(r.get(k), int | float)]) for k in keys},
    }


def audit_run(run_dir: Path) -> dict:
    run_dir = Path(run_dir)
    protocol = Protocol.model_validate(runio.read_json(run_dir / runio.PROTOCOL))
    manifest = runio.read_json(run_dir / runio.MANIFEST)
    plan = runio.read_jsonl(run_dir / runio.PLAN)
    attempts = runio.read_jsonl(run_dir / runio.ATTEMPTS)
    events = runio.read_jsonl(run_dir / runio.EVENTS)
    problems: list[str] = []

    if protocol.content_hash() != manifest["protocol_hash"]:
        problems.append("protocol hash mismatch")
    if sha256_file(run_dir / runio.PLAN) != manifest["plan_sha256"]:
        problems.append("plan checksum mismatch")
    for name, digest in (manifest.get("checksums") or {}).items():
        p = run_dir / name
        if digest and p.exists() and sha256_file(p) != digest:
            problems.append(f"{name} changed after last manifest commit")

    # Event schema and within-attempt monotonicity.
    committed = {(a["attempt_key"], a["attempt"]) for a in attempts}
    by_attempt: dict[tuple, list[dict]] = {}
    schema_errors = 0
    for e in events:
        if set(e) != EVENT_KEYS or not isinstance(e["t_ns"], int):
            schema_errors += 1
        by_attempt.setdefault((e["request_id"], e["attempt"]), []).append(e)
    if schema_errors:
        problems.append(f"{schema_errors} events violate the event schema")
    orphans = [k for k in by_attempt if k not in committed]
    if orphans:
        problems.append(f"{len(orphans)} event groups without a committed attempt record")
    negative = 0
    for evs in by_attempt.values():
        evs.sort(key=lambda e: e["seq"])
        if [e["seq"] for e in evs] != list(range(len(evs))):
            problems.append("event seq gap or duplicate (lost events)")
            break
        negative += sum(1 for a, b in zip(evs, evs[1:], strict=False) if b["t_ns"] < a["t_ns"])
    if negative:
        problems.append(f"{negative} negative within-attempt deltas")

    # Completeness against plan.
    planned = {r["attempt_key"]: r for r in plan}
    final = {a["attempt_key"]: a for a in attempts if a["final"]}
    status_counts = Counter(a["status"] for a in attempts)
    final_status = Counter(a["status"] for a in final.values())
    measured_planned = [r for r in plan if not r["warmup"]]
    by_cell: dict[str, Counter] = {}
    for r in measured_planned:
        c = by_cell.setdefault(cell_key(r["cell"]), Counter())
        c["planned"] += 1
        a = final.get(r["attempt_key"])
        c["ok" if a and a["status"] == "ok" else ("failed" if a else "not_run")] += 1
    unknown = set(final) - set(planned)
    if unknown:
        problems.append(f"{len(unknown)} attempts not in plan")
    qa = Counter(f for a in attempts for f in a["qa_flags"])

    # Split isolation recomputed from what actually ran.
    ran_rows = [planned[k] for k in final if k in planned]
    split_audit = audit_isolation(protocol, ran_rows) if ran_rows else {"ok": True, "problems": []}
    if not split_audit["ok"]:
        problems.extend(f"split: {p}" for p in split_audit["problems"])

    measured_final = [a for a in final.values() if not a["warmup"]]
    b1 = b1_vs_b0(attempts, by_attempt)
    ok = sum(1 for a in measured_final if a["status"] == "ok")
    return {
        "ok": not problems,
        "run_id": manifest["run_id"],
        "synthetic": manifest["synthetic"],
        "run_status": manifest["status"],
        "planned_measured": len(measured_planned),
        "planned_warmup": len(plan) - len(measured_planned),
        "final_measured": len(measured_final),
        "final_ok": ok,
        "completion_rate": len(measured_final) / max(len(measured_planned), 1),
        "success_rate_of_final": ok / max(len(measured_final), 1),
        "attempt_records": len(attempts),
        "attempt_status_counts": dict(status_counts),
        "final_status_counts": dict(final_status),
        "qa_flag_counts": dict(qa),
        "by_cell": {k: dict(v) for k, v in sorted(by_cell.items())},
        "sealed_confirmation_attempts": sum(1 for a in measured_final if a["split"] == "confirm"),
        "split_audit": split_audit,
        "events": len(events),
        "excluded_by_rule": {
            f: sum(1 for a in measured_final if a["status"] == "ok" and f in a["qa_flags"])
            for f in EXCLUSION_FLAGS
        },
        "b1_vs_b0": b1,
        "output_determinism": output_determinism(attempts),
        "host_state": host_state_summary(attempts),
        "problems": problems,
    }
