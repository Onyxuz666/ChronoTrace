# ChronoTrace

Local-first laboratory for **authorized** temporal-trace benchmarking of AI inference
systems, plus (later) a constrained benchmark architect. The research and build
specification is [`RESEARCH_AND_BUILD.md`](RESEARCH_AND_BUILD.md); engineering rules are
in [`CLAUDE.md`](CLAUDE.md).

> **Status: milestone M0 — offline synthetic scaffold.** Nothing here has measured a
> real AI system. All bundled results come from a fake adapter with *planted* effects
> and are evidence about the pipeline only, never about the research hypotheses.

## What M0 does

- Typed protocol schema (Pydantic → JSON Schema in `schemas/`) and a deterministic
  validator that returns `invalid`, `not_identifiable`, `needs_evidence`,
  `ready_for_review` or `approved`, with coded issues and remedies.
- Constraint-aware full-factorial, blocked, seeded-randomized planner (exact 192 / 768
  attempt cardinalities for spec Phases 1 / 2), with main-effects rank and aliasing checks.
- Split assignment fixed before data exist (leave-block-out, held-out prompt family,
  held-out factor tuple, sealed confirmation blocks) and exact intersection audits.
- Fake streaming adapter (deterministic virtual clock or real sleeps) and a scripted
  adapter for exact-oracle fixtures; sequential runner with budget reservation, hard
  caps, deadlines, bounded retries (new attempt IDs), cancellation, idempotent resume and
  crash recovery; append-only raw records with checksums.
- Timing-only feature extraction (B0 inter-chunk gaps; sets P0–T3, X2) behind an
  allowlist; leakage audits and canaries.
- Grouped evaluation (log-loss gain in bits vs prior / length baselines, balanced
  accuracy, macro F1, Brier, confusion), cluster bootstrap only with ≥5 groups,
  label-permutation and gap-order-shuffle controls, exploratory leave-one-block-out.
- JSON + Markdown reports with hashes, denominators, limitations and a SYNTHETIC watermark.

## Install and run (no API keys, GPU, internet or spend needed)

Requires [uv](https://docs.astral.sh/uv/). On Windows use PowerShell; commands are identical.

```bash
uv sync --locked
uv run pytest
uv run chronotrace smoke
```

Step by step:

```bash
uv run chronotrace validate configs/smoke.yaml
uv run chronotrace plan configs/phase2_plan.yaml          # dry run: counts, budget, splits
uv run chronotrace run configs/smoke.yaml --adapter fake  # writes data/runs/<run-id>/
uv run chronotrace audit data/runs/<run-id>
uv run chronotrace report data/runs/<run-id>              # report.md + report.json
uv run chronotrace resume data/runs/<run-id>              # after a pause/stop
uv run chronotrace calibrate                              # host clock + replay error
```

Exit codes: `0` ok, `1` invalid/failed audit, `2` execution refused, `3` run paused/stopped.

## Layout

```
configs/            smoke.yaml (runnable), phase1_plan.yaml / phase2_plan.yaml (planning fixtures)
schemas/            exported JSON Schemas (protocol, event, attempt, manifest)
src/chronotrace/    protocol/ design/ adapters/ capture/ features/ analysis/ storage/ cli.py
tests/              unit/ integration/ science/   (offline; network calls fail the tests)
docs/decisions/     gap analysis, architecture decisions, phased checklist, departures
docs/protocols/     Phase 0 local proposal (awaiting approval)
data/               gitignored run outputs
```

## Run directory contents

`protocol.json` (frozen), `validation.json`, `plan.jsonl` (with sealed split per row),
`events.jsonl` (append-only B0 events), `attempts.jsonl` (append-only attempt records =
label table), `manifest.json` (atomic; hashes, budget, sessions, recovery log),
`features.jsonl`, `report.json`, `report.md`.
