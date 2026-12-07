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
    clock: str = typer.Option("virtual", help="virtual (deterministic) | real"),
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
        res = execute(run_dir, clock_mode=clock, stop_after=stop_after)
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
    clock: str = typer.Option("virtual"),
    stop_after: int = typer.Option(None),
    json_out: bool = typer.Option(False, "--json"),
) -> None:
    """Resume a paused/stopped run from its manifest (never rewrites committed data)."""
    from chronotrace.capture.runner import ExecutionRefused, execute
    from chronotrace.storage import runio

    (run_dir / runio.CANCEL).unlink(missing_ok=True)
    try:
        res = execute(run_dir, clock_mode=clock, stop_after=stop_after)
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
def calibrate(n_replay: int = typer.Option(50), gap_ms: float = typer.Option(5.0)) -> None:
    """Measure clock resolution/overhead and real-sleep replay error on this host."""
    from chronotrace.capture.calibrate import replay_error

    _emit(replay_error(n_replay, gap_ms), True)


if __name__ == "__main__":
    app()
