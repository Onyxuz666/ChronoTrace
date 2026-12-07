# ChronoTrace

Local-first laboratory for **authorized** temporal-trace benchmarking of AI inference
systems, plus (later) a constrained benchmark architect. The research and build
specification is [`RESEARCH_AND_BUILD.md`](RESEARCH_AND_BUILD.md); engineering rules are
in [`CLAUDE.md`](CLAUDE.md).

> **Status: M0 (offline synthetic scaffold) + M1 (local Ollama adapter) implemented.**
> Nothing here has measured a real AI system yet. All bundled results come from a fake
> adapter or a loopback stub server with *planted* behaviour and are evidence about the
> pipeline only. Phase 0 (first real local measurement) awaits the user's approval:
> see [`docs/protocols/phase0_local_proposal.md`](docs/protocols/phase0_local_proposal.md).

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

## What M1 adds

- Local Ollama adapter (loopback only, proxies ignored, read timeouts, digest-pinned
  artifacts), B1 server aggregates beside B0 events, environment/GPU manifest, refusal to
  resume against a changed stack, split-plot ordering so model loads stay out of timing,
  synthetic copy-task prompts with compliance scoring, G0 diagnostics in reports.
- `inventory`, `pin`, `approve` (human, interactive) and `calibrate --loopback` commands;
  a bundled Ollama-compatible stub server for offline tests; opt-in `live` tests.

## Data-quality additions (decision 0003)

- Code provenance (git commit, dirty flag, package source hash) in every manifest and
  report; resume refuses changed code.
- GPU residency checked via `/api/ps` after every request (`gpu_residency_violation`
  is a predeclared exclusion).
- Output fingerprints (`content_retention: hash`) and an output-determinism audit.
- Server-measured prompt length as an extra length baseline (`P1M`).
- Per-request host state (CPU, memory, battery, GPU temperature/clock) and an X1
  nuisance audit that flags runs where conditions, not timing, predict the target.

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

Real local stack (only after `pin` + your own `approve`):

```bash
uv run chronotrace inventory docs/protocols/phase0_local.yaml
uv run chronotrace pin docs/protocols/phase0_local.yaml
uv run chronotrace approve docs/protocols/phase0_local.yaml
uv run chronotrace run docs/protocols/phase0_local.yaml --adapter ollama
CHRONOTRACE_LIVE_MODEL=llama3.2:1b uv run pytest -m live -o addopts=""   # opt-in checks
```

Exit codes: `0` ok, `1` invalid/failed audit, `2` execution refused, `3` run paused/stopped.

## Layout

```
configs/            smoke.yaml (runnable), phase1_plan.yaml / phase2_plan.yaml (planning fixtures)
schemas/            exported JSON Schemas (protocol, event, attempt, manifest)
src/chronotrace/    protocol/ design/ adapters/ capture/ features/ analysis/ storage/ cli.py
tests/              unit/ integration/ science/   (offline; network calls fail the tests)
docs/decisions/     gap analysis, architecture decisions, phased checklist, departures
docs/protocols/     Phase 0 protocol YAML + proposal/runbook (awaiting approval)
data/               gitignored run outputs
```

## Run directory contents

`protocol.json` (frozen), `validation.json`, `plan.jsonl` (with sealed split per row),
`events.jsonl` (append-only B0 events), `attempts.jsonl` (append-only attempt records =
label table), `manifest.json` (atomic; hashes, budget, sessions, recovery log),
`features.jsonl`, `report.json`, `report.md`.
