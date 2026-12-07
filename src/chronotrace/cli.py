"""ChronoTrace command line. JSON to stdout with --json; nonzero exit on invalid
or incomplete results."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import typer
import yaml

from chronotrace.protocol.models import Protocol

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="ChronoTrace M0 - offline synthetic benchmark laboratory.",
)

DEFAULT_OUT = Path("data/runs")


def _load(path: Path) -> dict:
    text = Path(path).read_text(encoding="utf-8")
    data = yaml.safe_load(text) if path.suffix in (".yaml", ".yml") else json.loads(text)
    if not isinstance(data, dict):
        raise typer.BadParameter("protocol file must contain a mapping")
    return data


def _emit(obj, as_json: bool, human: str | None = None) -> None:
    if as_json or human is None:
        typer.echo(json.dumps(obj, indent=2, sort_keys=True, default=str))
    else:
        typer.echo(human)


@app.command()
def validate(config: Path, json_out: bool = typer.Option(False, "--json")) -> None:
    """Validate a protocol file; exit 1 unless ready_for_review/approved."""
    from chronotrace.protocol.validate import validate_data

    res = validate_data(_load(config))
    lines = [f"status: {res.status.value}", f"protocol_hash: {res.protocol_hash}"]
    lines += [f"  [{i.severity}] {i.code}: {i.message}" for i in res.issues]
    _emit(res.to_json(), json_out, "\n".join(lines))
    raise typer.Exit(0 if res.ok else 1)


@app.command()
def plan(
    config: Path,
    dry_run: bool = typer.Option(True, "--dry-run/--write"),
    out: Path = typer.Option(None, help="write plan.jsonl here (with --write)"),
    json_out: bool = typer.Option(False, "--json"),
) -> None:
    """Expand the design and estimate budget without executing anything."""
    from chronotrace.design.factorial import build_plan
    from chronotrace.design.split import audit_isolation, make_assigner
    from chronotrace.protocol.budget import estimate
    from chronotrace.protocol.validate import validate

    p = Protocol.model_validate(_load(config))
    res = validate(p)
    rows = build_plan(p, make_assigner(p))
    audit = audit_isolation(p, rows)
    est = estimate(p)
    summary = {
        "status": res.status.value,
        "protocol_hash": res.protocol_hash,
        "budget": est,
        "split_audit": {k: audit[k] for k in ("ok", "counts", "problems")},
    }
    if not dry_run:
        if out is None:
            raise typer.BadParameter("--out is required with --write")
        out.write_text("".join(json.dumps(r.to_json(), sort_keys=True) + "\n" for r in rows))
        summary["written"] = str(out)
    human = (
        f"status {res.status.value}; {est['total_planned_attempts']} planned attempts "
        f"({est['measured_attempts']} measured + {est['warmup_attempts']} warm-up) over "
        f"{est['valid_cells']} cells; token upper bound {est['nominal_token_upper_bound']} "
        f"(worst case w/ retries {est['worst_case_token_upper_bound']}); est. wall "
        f"{est['estimated_wall_seconds']:.0f}s at {est['assumed_seconds_per_request']}s/request; "
        f"split counts {audit['counts']}"
    )
    _emit(summary, json_out, human)
    raise typer.Exit(0 if res.ok and audit["ok"] else 1)


@app.command()
def run(
    config: Path,
    out: Path = typer.Option(DEFAULT_OUT),
    run_id: str = typer.Option(None),
    adapter: str = typer.Option("fake", help="must match protocol; only 'fake' in M0"),
    clock: str = typer.Option("auto", help="auto | virtual (deterministic, fake only) | real"),
    stop_after: int = typer.Option(None, help="pause after N attempts (resume later)"),
    json_out: bool = typer.Option(False, "--json"),
) -> None:
    """Initialize and execute a run. Refuses anything but validated offline protocols."""
    from chronotrace.capture.runner import ExecutionRefused, execute, init_run

    p = Protocol.model_validate(_load(config))
    if adapter != p.execution.adapter.value:
        typer.echo(
            f"refused: --adapter {adapter} does not match protocol ({p.execution.adapter.value})", err=True
        )
        raise typer.Exit(2)
    try:
        run_dir = init_run(p, out, run_id)
        res = execute(run_dir, clock_mode=_clock(clock, run_dir), stop_after=stop_after)
    except ExecutionRefused as e:
        typer.echo(f"refused: {e}", err=True)
        raise typer.Exit(2) from None
    obj = {
        "run_dir": str(res.run_dir),
        "status": res.status,
        "reason": res.reason,
        "attempts_written": res.attempts_written,
        "budget": res.budget,
    }
    _emit(obj, json_out, f"{res.status}: {res.reason}; {res.attempts_written} attempts -> {res.run_dir}")
    raise typer.Exit(0 if res.status == "complete" else 3)


@app.command()
def resume(
    run_dir: Path,
    clock: str = typer.Option("auto"),
    stop_after: int = typer.Option(None),
    json_out: bool = typer.Option(False, "--json"),
) -> None:
    """Resume a paused/stopped run from its manifest (never rewrites committed data)."""
    from chronotrace.capture.runner import ExecutionRefused, execute
    from chronotrace.storage import runio

    (run_dir / runio.CANCEL).unlink(missing_ok=True)
    try:
        res = execute(run_dir, clock_mode=_clock(clock, run_dir), stop_after=stop_after)
    except ExecutionRefused as e:
        typer.echo(f"refused: {e}", err=True)
        raise typer.Exit(2) from None
    obj = {
        "run_dir": str(res.run_dir),
        "status": res.status,
        "reason": res.reason,
        "attempts_written": res.attempts_written,
        "budget": res.budget,
    }
    _emit(obj, json_out, f"{res.status}: {res.reason}; {res.attempts_written} attempts")
    raise typer.Exit(0 if res.status == "complete" else 3)


@app.command()
def cancel(run_dir: Path) -> None:
    """Request cancellation of a running run (checked between events/attempts)."""
    from chronotrace.storage import runio

    (run_dir / runio.CANCEL).write_text("cancel requested\n")
    typer.echo(f"cancel requested for {run_dir}")


@app.command()
def audit(run_dir: Path, json_out: bool = typer.Option(False, "--json")) -> None:
    """Integrity, completeness, QA and split-isolation audit of a run."""
    from chronotrace.analysis.audit import audit_run

    a = audit_run(run_dir)
    human = (
        f"audit ok={a['ok']} status={a['run_status']} final ok {a['final_ok']}/"
        f"{a['planned_measured']} problems={a['problems']}"
    )
    _emit(a, json_out, human)
    raise typer.Exit(0 if a["ok"] else 1)


@app.command()
def analyze(run_dir: Path) -> None:
    """Grouped baseline analysis (JSON)."""
    from chronotrace.analysis.evaluate import analyze as _analyze

    _emit(_analyze(run_dir), True)


@app.command()
def report(run_dir: Path) -> None:
    """Write report.json and report.md into the run directory."""
    from chronotrace.analysis.report import write_report

    jp, mp, rep = write_report(run_dir)
    typer.echo(
        f"wrote {jp} and {mp} (audit ok={rep['audit']['ok']}, leakage ok={rep['leakage_audit']['ok']})"
    )
    raise typer.Exit(0 if rep["audit"]["ok"] and rep["leakage_audit"]["ok"] else 1)


@app.command()
def smoke(
    config: Path = typer.Option(Path("configs/smoke.yaml")),
    out: Path = typer.Option(None, help="default: a fresh temp directory"),
) -> None:
    """End-to-end offline demo: validate -> plan -> run(fake) -> audit -> report."""
    from chronotrace.analysis.report import write_report
    from chronotrace.capture.runner import execute, init_run
    from chronotrace.protocol.validate import validate as _validate

    p = Protocol.model_validate(_load(config))
    v = _validate(p)
    typer.echo(f"[1/4] validate: {v.status.value}")
    if not v.ok:
        raise typer.Exit(1)
    out = out or Path(tempfile.mkdtemp(prefix="chronotrace-smoke-"))
    run_dir = init_run(p, out)
    typer.echo(f"[2/4] plan: {sum(1 for _ in (run_dir / 'plan.jsonl').open())} rows -> {run_dir}")
    res = execute(run_dir)
    typer.echo(f"[3/4] run: {res.status} ({res.attempts_written} attempts)")
    jp, mp, rep = write_report(run_dir)
    typer.echo(f"[4/4] report: {mp}  audit ok={rep['audit']['ok']} leakage ok={rep['leakage_audit']['ok']}")
    typer.echo("NOTE: synthetic data; validates the pipeline, not any research hypothesis.")
    raise typer.Exit(
        0 if res.status == "complete" and rep["audit"]["ok"] and rep["leakage_audit"]["ok"] else 1
    )


@app.command("export-schemas")
def export_schemas(out: Path = typer.Option(Path("schemas"))) -> None:
    """Export JSON Schemas for protocol, event, attempt and manifest records."""
    from chronotrace.storage.schemas import write_schemas

    for p in write_schemas(out):
        typer.echo(str(p))


@app.command()
def calibrate(
    n_replay: int = typer.Option(50),
    gap_ms: float = typer.Option(5.0),
    loopback: bool = typer.Option(False, help="also run the loopback HTTP stub check"),
    repeats: int = typer.Option(5),
    out: Path = typer.Option(None, help="also save the JSON here"),
) -> None:
    """Measure clock resolution/overhead, real-sleep replay error and (with --loopback)
    end-to-end HTTP stream timestamping latency on this host."""
    from chronotrace.capture.calibrate import loopback_latency, replay_error

    res = replay_error(n_replay, gap_ms)
    if loopback:
        res["loopback"] = loopback_latency(max(n_replay, 20), gap_ms, repeats)["loopback"]
    if out:
        out.write_text(json.dumps(res, indent=2, sort_keys=True))
    _emit(res, True)


def _clock(mode: str, run_dir: Path) -> str:
    if mode != "auto":
        return mode
    from chronotrace.storage import runio

    adapter = runio.read_json(Path(run_dir) / runio.MANIFEST)["adapter"]
    return "virtual" if adapter == "fake" else "real"


def _ollama_from(config: Path):
    from chronotrace.adapters.ollama import AdapterRefused, OllamaAdapter

    p = Protocol.model_validate(_load(config))
    if p.execution.ollama is None:
        raise typer.BadParameter("protocol has no execution.ollama section")
    try:
        return p, OllamaAdapter(p)
    except AdapterRefused as e:
        typer.echo(f"refused: {e}", err=True)
        raise typer.Exit(2) from None


@app.command()
def inventory(config: Path) -> None:
    """List the local Ollama server's version, models and digests, plus host/GPU info."""
    from chronotrace.adapters.env import gpu_snapshot, host_info
    from chronotrace.adapters.ollama import AdapterRefused

    _, ad = _ollama_from(config)
    try:
        inv = ad.inventory()
    except AdapterRefused as e:
        typer.echo(f"refused: {e}", err=True)
        raise typer.Exit(2) from None
    finally:
        ad.close()
    _emit({**inv, "host": host_info(), "gpu": gpu_snapshot()}, True)


def _write_protocol(config: Path, data: dict) -> None:
    backup = config.with_name(config.name + ".bak")
    backup.write_text(config.read_text(encoding="utf-8"), encoding="utf-8")
    config.write_text(
        "# Written by chronotrace (pin/approve). Previous version: "
        f"{backup.name}\n" + yaml.safe_dump(data, sort_keys=False, width=100),
        encoding="utf-8",
    )


@app.command()
def pin(config: Path) -> None:
    """Record the exact digest of every mapped model from the local Ollama server.
    Changing digests changes the protocol hash, so any earlier approval lapses."""
    from chronotrace.adapters.ollama import AdapterRefused

    _, ad = _ollama_from(config)
    try:
        inv = ad.inventory()
    except AdapterRefused as e:
        typer.echo(f"refused: {e}", err=True)
        raise typer.Exit(2) from None
    finally:
        ad.close()
    data = _load(config)
    missing = []
    for level, spec in data["execution"]["ollama"]["models"].items():
        found = inv["models"].get(spec["tag"])
        if found is None or not found.get("digest"):
            missing.append(spec["tag"])
            continue
        old = spec.get("digest")
        spec["digest"] = found["digest"]
        typer.echo(
            f"{level}: {spec['tag']} -> {found['digest']}"
            + ("" if old in (None, found["digest"]) else f" (was {old})")
        )
    if missing:
        typer.echo(f"not on this server (run `ollama pull`): {missing}", err=True)
        raise typer.Exit(1)
    data.setdefault("review", {})
    data["review"].update({"decision": "pending", "approval_hash": None})
    _write_protocol(config, data)
    typer.echo(f"pinned; Ollama {inv['ollama_version']}. Next: chronotrace approve {config}")


@app.command()
def approve(config: Path) -> None:
    """Human approval of this exact protocol version (binds to its content hash).
    Interactive by design: an automated agent must not run this on the user's behalf."""
    from chronotrace.protocol.budget import estimate
    from chronotrace.protocol.validate import validate as _validate

    p = Protocol.model_validate(_load(config))
    res = _validate(p)
    if res.status.value not in ("ready_for_review", "approved"):
        for i in res.issues:
            typer.echo(f"  [{i.severity}] {i.code}: {i.message}")
        typer.echo(f"cannot approve: status {res.status.value}", err=True)
        raise typer.Exit(1)
    est = estimate(p)
    typer.echo(f"protocol   {p.protocol_id}\nhash       {res.protocol_hash}")
    typer.echo(f"adapter    {p.execution.adapter.value}  boundary {p.execution.observation_boundary.value}")
    if p.execution.ollama:
        typer.echo(f"server     {p.execution.ollama.base_url}")
        for lvl, m in p.execution.ollama.models.items():
            typer.echo(f"model      {lvl}: {m.tag} @ {m.digest}")
    typer.echo(
        f"requests   {est['total_planned_attempts']} ({est['measured_attempts']} measured + "
        f"{est['warmup_attempts']} warm-up); caps: {p.budget.max_requests} requests, "
        f"{p.budget.max_tokens} tokens, {p.budget.max_wall_seconds:.0f}s, paid ${p.budget.paid_cap_usd:.2f}"
    )
    for i in res.issues:
        typer.echo(f"  [{i.severity}] {i.code}: {i.message}")
    phrase = f"approve {res.protocol_hash[:8]}"
    answer = typer.prompt(f'Type "{phrase}" to approve this exact version (anything else aborts)')
    if answer.strip() != phrase:
        typer.echo("not approved")
        raise typer.Exit(1)
    data = _load(config)
    data["review"] = {
        "decision": "approved",
        "approval_hash": res.protocol_hash,
        "issues": [f"acknowledged:{i.code}" for i in res.issues],
    }
    _write_protocol(config, data)
    typer.echo(f"approved {res.protocol_hash}. Next: chronotrace run {config} --adapter ollama")


if __name__ == "__main__":
    app()
