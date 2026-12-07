"""Sequential execution runner: budget guard, deadlines, retries, cancellation,
resume, append-only raw records and per-attempt QA."""

from __future__ import annotations

import platform
import sys
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from chronotrace import SCHEMA_VERSION, __version__
from chronotrace.adapters.base import (
    Adapter,
    AdapterError,
    AdapterRequest,
    AttemptStatus,
    Clock,
    EventKind,
)
from chronotrace.capture.clock import MonotonicClock, VirtualClock, utc_now
from chronotrace.capture.hoststate import HostSampler
from chronotrace.design.factorial import build_plan
from chronotrace.design.split import audit_isolation, make_assigner
from chronotrace.hashing import sha256_file, stable_int
from chronotrace.protocol.budget import BudgetExceeded, BudgetGuard, per_attempt_token_bound
from chronotrace.protocol.models import AdapterId, Protocol
from chronotrace.protocol.validate import may_execute, validate
from chronotrace.provenance import code_provenance
from chronotrace.storage import runio


class ExecutionRefused(Exception):
    pass


@dataclass
class CancelToken:
    cancelled: bool = False
    reason: str = ""

    def cancel(self, reason: str = "user") -> None:
        self.cancelled, self.reason = True, reason


@dataclass
class RunResult:
    run_dir: Path
    status: str  # complete | paused | stopped
    reason: str
    attempts_written: int
    budget: dict = field(default_factory=dict)


def qa_attempt(events: list[dict], token_count_per_event: bool) -> list[str]:
    """Per-attempt quality flags. Never imputes or repairs timestamps."""
    flags: list[str] = []
    ts = [e["t_ns"] for e in events]
    if any(b < a for a, b in zip(ts, ts[1:], strict=False)):
        flags.append("negative_delta")
    if any(b == a for a, b in zip(ts, ts[1:], strict=False)):
        flags.append("zero_gap_present")  # legitimate; retained, just flagged
    seqs = [e["source_seq"] for e in events if e.get("source_seq") is not None]
    if len(seqs) != len(set(seqs)):
        flags.append("duplicate_source_seq")
    if any(b < a for a, b in zip(seqs, seqs[1:], strict=False)):
        flags.append("out_of_order_source_seq")
    kinds = [e["kind"] for e in events]
    if "end" not in kinds and "error" not in kinds:
        flags.append("missing_end")
    content = [e for e in events if e["kind"] == "content_chunk" and (e.get("byte_count") or 0) > 0]
    if not content:
        flags.append("no_content")
    elif len(content) == 1:
        flags.append("single_content_event")
    if not token_count_per_event:
        flags.append("chunk_multiplicity_unknown")
    return flags


def default_adapter(protocol: Protocol) -> Adapter:
    if protocol.execution.adapter == AdapterId.fake:
        from chronotrace.adapters.fake import FakeStreamAdapter

        return FakeStreamAdapter(protocol.factors, protocol.execution.fake)
    if protocol.execution.adapter == AdapterId.ollama:
        from chronotrace.adapters.ollama import AdapterRefused, OllamaAdapter

        try:
            return OllamaAdapter(protocol)
        except AdapterRefused as e:
            raise ExecutionRefused(str(e)) from None
    raise ExecutionRefused(f"adapter {protocol.execution.adapter.value} not available")


def init_run(protocol: Protocol, out_root: Path, run_id: str | None = None) -> Path:
    result = validate(protocol)
    ok, why = may_execute(protocol, result)
    if not ok:
        raise ExecutionRefused(why)
    phash = protocol.content_hash()
    run_id = run_id or f"{phash[:12]}-{uuid.uuid4().hex[:8]}"
    run_dir = Path(out_root) / run_id
    if run_dir.exists():
        raise ExecutionRefused(f"run directory exists: {run_dir} (use resume)")
    run_dir.mkdir(parents=True)
    rows = build_plan(protocol, make_assigner(protocol))
    audit = audit_isolation(protocol, rows)
    if not audit["ok"]:
        raise ExecutionRefused(f"split isolation failed: {audit['problems']}")
    runio.write_json_atomic(run_dir / runio.PROTOCOL, protocol.model_dump(mode="json"))
    runio.write_json_atomic(run_dir / runio.VALIDATION, result.to_json())
    runio.append_jsonl(run_dir / runio.PLAN, [r.to_json() for r in rows])
    synthetic = protocol.execution.adapter == AdapterId.fake
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_id,
        "protocol_id": protocol.protocol_id,
        "protocol_hash": phash,
        "plan_sha256": sha256_file(run_dir / runio.PLAN),
        "split_audit": audit,
        "synthetic": synthetic,
        "data_label": "SYNTHETIC - fake adapter; not a measurement of any AI system"
        if synthetic
        else "REAL - local authorized system",
        "adapter": protocol.execution.adapter.value,
        "observation_boundary": protocol.execution.observation_boundary.value,
        "software": {
            "chronotrace": __version__,
            "code": code_provenance(),
            "python": sys.version.split()[0],
            "platform": platform.platform(terse=True),
        },
        "created_utc": utc_now(),
        "status": "initialized",
        "budget": {},
        "recovery": [],
        "sessions": [],
    }
    runio.write_json_atomic(run_dir / runio.MANIFEST, manifest)
    return run_dir


def execute(
    run_dir: Path,
    *,
    adapter: Adapter | None = None,
    clock_mode: str = "virtual",
    cancel: CancelToken | None = None,
    stop_after: int | None = None,
    on_attempt: Callable[[dict], None] | None = None,
) -> RunResult:
    """Run (or resume) every incomplete plan row. Idempotent: completed attempt
    keys are skipped; raw records are only ever appended."""
    run_dir = Path(run_dir)
    protocol = Protocol.model_validate(runio.read_json(run_dir / runio.PROTOCOL))
    manifest = runio.read_json(run_dir / runio.MANIFEST)
    if manifest["protocol_hash"] != protocol.content_hash():
        raise ExecutionRefused("protocol.json does not match manifest hash")
    if sha256_file(run_dir / runio.PLAN) != manifest["plan_sha256"]:
        raise ExecutionRefused("plan.jsonl checksum mismatch")
    ok, why = may_execute(protocol, validate(protocol))
    if not ok:
        raise ExecutionRefused(why)
    started_code = (manifest.get("software") or {}).get("code") or {}
    if started_code and started_code.get("source_sha256") != code_provenance()["source_sha256"]:
        raise ExecutionRefused(
            "chronotrace source changed since this run started; start a new run instead of resuming"
        )

    cancel = cancel or CancelToken()
    adapter = adapter or default_adapter(protocol)
    caps = adapter.capabilities()
    if caps.network not in ("none", "loopback"):
        raise ExecutionRefused("adapter requests non-loopback network")
    if caps.network != "none" and clock_mode != "real":
        raise ExecutionRefused("a real serving stack must be timed with the real clock")

    # Environment / artifact verification. Resuming against a changed stack is refused.
    prepare = getattr(adapter, "prepare", None)
    if prepare is not None:
        try:
            env = prepare()
        except Exception as e:  # adapter-specific refusal (unreachable, digest mismatch...)
            adapter.close()
            raise ExecutionRefused(f"adapter prepare failed: {e}") from None
        if "environment" not in manifest:
            manifest["environment"] = env
            if env.get("synthetic"):
                manifest["synthetic"] = True
                manifest["data_label"] = "SYNTHETIC - stub server; not a measurement of any AI system"
        elif manifest["environment"].get("artifacts") != env.get("artifacts"):
            adapter.close()
            raise ExecutionRefused(
                "serving stack or model artifacts changed since this run started; "
                "start a new run instead of resuming"
            )

    # Crash recovery: drop partial trailing lines and events of uncommitted attempts.
    recovery = _recover(run_dir)
    if recovery:
        manifest["recovery"].append({"utc": utc_now(), **recovery})

    plan = runio.read_jsonl(run_dir / runio.PLAN)
    attempts = runio.read_jsonl(run_dir / runio.ATTEMPTS)
    done = {a["attempt_key"] for a in attempts if a["final"]}
    last_attempt_no: dict[str, int] = {}
    failures: dict[str, int] = {}
    for a in attempts:
        last_attempt_no[a["attempt_key"]] = max(last_attempt_no.get(a["attempt_key"], 0), a["attempt"])
        if a["status"] not in ("ok", "cancelled"):
            failures[a["attempt_key"]] = failures.get(a["attempt_key"], 0) + 1

    guard = BudgetGuard.from_protocol(protocol, manifest.get("budget"))
    per_attempt = per_attempt_token_bound(protocol)
    timeout_ns = int(protocol.execution.request_timeout_s * 1e9)
    # Host nuisance state is only meaningful (and only recorded) on the real clock; virtual
    # fixture runs stay byte-reproducible.
    sampler = HostSampler() if clock_mode == "real" else None
    real_clock = MonotonicClock()
    session = {"started_utc": utc_now(), "clock_mode": clock_mode}
    manifest["sessions"].append(session)
    manifest["status"] = "running"
    runio.write_json_atomic(run_dir / runio.MANIFEST, manifest)

    written = 0
    status, reason = "complete", "all planned attempts final"
    current_block = None
    consecutive_failures = 0
    for row in plan:
        if row["attempt_key"] in done:
            continue
        if current_block is not None and row["block"] != current_block:
            _snapshot(adapter, manifest, current_block, "block_end")
            _commit_manifest(run_dir, manifest, guard, "running")
        if row["block"] != current_block:
            _snapshot(adapter, manifest, row["block"], "block_start")
        current_block = row["block"]
        while True:
            if (run_dir / runio.CANCEL).exists():
                cancel.cancel("cancel file present")
            if cancel.cancelled:
                status, reason = "paused", f"cancelled: {cancel.reason}"
                break
            if stop_after is not None and written >= stop_after:
                status, reason = "paused", f"stop_after={stop_after}"
                break
            try:
                guard.reserve(per_attempt)
            except BudgetExceeded as e:
                status, reason = "stopped", f"budget: {e}"
                break
            attempt_no = last_attempt_no.get(row["attempt_key"], 0) + 1
            clock: Clock = VirtualClock() if clock_mode == "virtual" else real_clock
            wall0 = time.monotonic()
            if sampler:
                sampler.begin()
            record, events = _run_attempt(
                protocol,
                manifest["run_id"],
                row,
                attempt_no,
                adapter,
                clock,
                timeout_ns,
                cancel,
                caps.token_count_per_event,
            )
            wall = time.monotonic() - wall0
            record["host_state"] = sampler.end() if sampler else None
            guard.settle(per_attempt, record["tokens_charged"], wall)
            last_attempt_no[row["attempt_key"]] = attempt_no
            if record["status"] not in ("ok", "cancelled"):
                failures[row["attempt_key"]] = failures.get(row["attempt_key"], 0) + 1
            final = record["status"] == "ok" or (
                record["status"] != "cancelled"
                and failures.get(row["attempt_key"], 0) > protocol.budget.max_retry
            )
            record["final"] = final
            # Events first, then the committing attempt record.
            runio.append_jsonl(run_dir / runio.EVENTS, events)
            runio.append_jsonl(run_dir / runio.ATTEMPTS, [record])
            written += 1
            if on_attempt:
                on_attempt(record)
            consecutive_failures = 0 if record["status"] == "ok" else consecutive_failures + 1
            if consecutive_failures >= 10:
                status, reason = "stopped", "10 consecutive failed attempts"
                break
            if final or record["status"] == "cancelled":
                break
        if status != "complete":
            break

    if current_block is not None:
        _snapshot(adapter, manifest, current_block, "session_end")
    session["ended_utc"] = utc_now()
    session["attempts_written"] = written
    session["outcome"] = f"{status}: {reason}"
    _commit_manifest(run_dir, manifest, guard, status)
    adapter.close()
    return RunResult(run_dir, status, reason, written, guard.snapshot())


def _run_attempt(protocol, run_id, row, attempt_no, adapter, clock, timeout_ns, cancel, tpe):
    req = AdapterRequest(
        attempt_key=row["attempt_key"],
        attempt=attempt_no,
        cell=row["cell"],
        prompt_family=row["prompt_family"],
        length_bin=row["length_bin"],
        max_output_tokens=protocol.workload.max_output_tokens,
        seed=stable_int(protocol.design.random_seed, row["attempt_key"], attempt_no),
    )
    base = {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_id,
        "session_id": f"{run_id}-b{row['block']}",
        "request_id": row["attempt_key"],
        "attempt": attempt_no,
        "clock_domain": clock.domain,
        "boundary": protocol.execution.observation_boundary.value,
    }
    events: list[dict] = []

    def emit(kind, t_ns, **kw):
        events.append(
            {
                **base,
                "seq": len(events),
                "kind": kind,
                "t_ns": t_ns,
                "content_channel": kw.get("content_channel"),
                "byte_count": kw.get("byte_count"),
                "token_count": kw.get("token_count"),
                "source_seq": kw.get("source_seq"),
                "status": kw.get("status"),
            }
        )

    t0 = clock.now_ns()
    emit(EventKind.request_start.value, t0)
    status = AttemptStatus.ok
    try:
        for ev in adapter.stream(req, clock):
            t = clock.now_ns()  # stamp at the read/parse boundary
            if t - t0 > timeout_ns:
                status = AttemptStatus.timeout
                emit(EventKind.error.value, t, status="timeout")
                break
            emit(
                ev.kind.value,
                t,
                content_channel=ev.content_channel,
                byte_count=ev.byte_count,
                token_count=ev.token_count,
                source_seq=ev.source_seq,
                status=ev.status,
            )
            if len(events) > protocol.execution.max_events_per_attempt:
                status = AttemptStatus.error
                emit(EventKind.error.value, clock.now_ns(), status="event_overflow")
                break
            if cancel.cancelled:
                status = AttemptStatus.cancelled
                emit(EventKind.error.value, clock.now_ns(), status="cancelled")
                break
    except AdapterError as e:
        status = e.status
        emit(EventKind.error.value, clock.now_ns(), status=e.status.value)
    except Exception as e:  # adapter bug: record, never crash the run silently
        status = AttemptStatus.error
        emit(EventKind.error.value, clock.now_ns(), status=f"adapter_exception:{type(e).__name__}")

    stats = adapter.final_stats() if status == AttemptStatus.ok else None
    content_tokens = sum((e["token_count"] or 0) for e in events if e["kind"] == "content_chunk")
    reported = None
    if stats and stats.eval_count is not None:
        reported = (stats.prompt_eval_count or 0) + stats.eval_count
    record = {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_id,
        "attempt_key": row["attempt_key"],
        "attempt": attempt_no,
        "order": row["order"],
        "block": row["block"],
        "split": row["split"],
        "warmup": row["warmup"],
        "cell": row["cell"],
        "prompt_family": row["prompt_family"],
        "length_bin": row["length_bin"],
        "repeat": row["repeat"],
        "status": status.value,
        "qa_flags": qa_attempt(events, tpe),
        "n_events": len(events),
        "n_content_events": sum(1 for e in events if e["kind"] == "content_chunk"),
        "content_tokens_from_events": content_tokens if tpe else None,
        "server_stats": None
        if stats is None
        else {
            "prompt_eval_count": stats.prompt_eval_count,
            "eval_count": stats.eval_count,
            "eval_duration_ns": stats.eval_duration_ns,
            **{k: v for k, v in stats.extra.items() if k != "qa_flags"},
        },
        "tokens_charged": reported or 0,
        "clock_domain": clock.domain,
        "wall_utc": utc_now(),
    }
    if stats and stats.eval_count is not None and tpe and stats.eval_count != content_tokens:
        record["qa_flags"].append("token_count_mismatch")
    if stats:
        record["qa_flags"].extend(stats.extra.get("qa_flags", []))
    return record, events


def _recover(run_dir: Path) -> dict:
    cut_e = runio.truncate_partial_tail(run_dir / runio.EVENTS)
    cut_a = runio.truncate_partial_tail(run_dir / runio.ATTEMPTS)
    committed = {(a["attempt_key"], a["attempt"]) for a in runio.read_jsonl(run_dir / runio.ATTEMPTS)}
    events = runio.read_jsonl(run_dir / runio.EVENTS)
    keep = len(events)
    while keep and (events[keep - 1]["request_id"], events[keep - 1]["attempt"]) not in committed:
        keep -= 1
    orphans = len(events) - keep
    if orphans:
        # Rewrite only the uncommitted tail (never touches committed records).
        tmp = run_dir / (runio.EVENTS + ".tmp")
        tmp.write_text("", encoding="utf-8")
        runio.append_jsonl(tmp, events[:keep])
        tmp.replace(run_dir / runio.EVENTS)
    if cut_e or cut_a or orphans:
        return {
            "partial_bytes_events": cut_e,
            "partial_bytes_attempts": cut_a,
            "uncommitted_events_dropped": orphans,
        }
    return {}


def _snapshot(adapter, manifest: dict, block: int, when: str) -> None:
    snap = getattr(adapter, "resource_snapshot", None)
    data = snap() if snap else None
    if data:
        manifest.setdefault("resources", []).append({"block": block, "when": when, "utc": utc_now(), **data})


def _commit_manifest(run_dir: Path, manifest: dict, guard: BudgetGuard, status: str) -> None:
    manifest["status"] = status
    manifest["budget"] = guard.snapshot()
    manifest["updated_utc"] = utc_now()
    for name in (runio.EVENTS, runio.ATTEMPTS):
        p = run_dir / name
        manifest.setdefault("checksums", {})[name] = sha256_file(p) if p.exists() else None
    runio.write_json_atomic(run_dir / runio.MANIFEST, manifest)
