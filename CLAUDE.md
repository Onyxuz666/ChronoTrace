# ChronoTrace — Claude engineering handover
**Research specification v0.1 | 2026-12-07 | Status: proposed; no empirical results claimed**

Read `RESEARCH_AND_BUILD.md` in full before changing code. It is the scientific and implementation authority for this handover. Inspect any existing repository before scaffolding; preserve existing work, avoid destructive changes, and do not publish or transmit data. If no repository exists, create a private/local repository. This package is a specification, not a working implementation.

## Mission
Build an authorized, local-first benchmark laboratory for testing whether observable timing traces contain reproducible information about the components and interactions of an AI inference system, and a constrained benchmark architect that can design and validate experiments from research questions. Do not assume unique fingerprints, causal identifiability, or universal attribution.

## Non-negotiable rules
- Separate true server-side token timestamps, server aggregate durations, and client-observed stream-event timestamps. Never relabel a chunk gap as a token gap unless instrumentation verifies one token per event.
- Run only owned/authorized systems and consenting human studies. No covert packet capture, third-party stack probing, identity inference about individuals, or bypassing access controls. Local synthetic data only for CI.
- Experimental units are requests nested in sessions, blocks, prompts and configurations; overlapping windows are not independent samples. Split before featurization and preprocessing. Keep confirmatory data sealed from adaptive design and training.
- Treat hardware and software identifiability as conditional on crossed configurations. Never infer a hardware label from a model or provider proxy. If the design cannot identify a factor, return `not_identifiable`.
- Ground-truth attribution labels come from deployment manifests; labels/IDs/paths/errors/provider-specific metadata must not enter timing-only features. Never invent labels for proprietary APIs.
- Every result includes scope, units, baselines, uncertainty, split identifiers, failure/missingness rates, data hashes and budget. Distinguish exploratory from confirmatory results. Do not report synthetic results as measured AI behavior.
- No automatic paid execution. Budget dry-run, hard stop, user approval, concurrency ceiling, cancellation and resume are mandatory. No direct execution of LLM-generated code, shell strings or unvalidated configs.

## First implementation sequence
1. Build typed protocol schema, config validation, trace writer, fake-stream adapter and deterministic fixture tests.
2. Implement local Ollama adapter and measurement validation. Add second compatible local serving stack only after checking artifact compatibility. Record exact versions and digests.
3. Build blocked randomized experiment planner, manifest and sealed split assignment; run the tiny smoke protocol.
4. Implement feature extraction, audit baselines, grouped scoring, reports, and leakage tests. Run the pilot only after explicit user approval.
5. Add compositional split experiments, independent confirmation, and optional server instrumentation. Do not expand to human data or hosted systems until gates pass.
6. Build the benchmark architect as a structured planner/compiler/critic with approved template registry. Add adaptive design only after deterministic experiments are valid.

## Definition of done for first pull request
`pytest` passes offline; install instructions work; fake adapter produces reproducible event traces; protocol schema rejects infeasible/over-budget/invalid proposals; feature allowlist passes leakage tests; grouped splits preserve isolation; report explicitly labels synthetic data; budget/cancel/resume tested; CLI smoke demo produces a trace manifest and report without API keys, GPU, internet, or paid calls. See detailed phase acceptance criteria in the build document. Never represent this PR as proof of the research hypothesis.

## Repository state and working commands (added at M0)
Status: **M0 + M1 implemented** (offline scaffold; local Ollama adapter) plus the
data-quality additions in `docs/decisions/0003-*.md`. No real stack has been measured.
Decisions/departures: `docs/decisions/0001-*.md` (M0), `0002-*.md` (M1), `0003-*.md`, `0004-*.md` (parked
H6 design note; no code). `docs/protocols/phase0_local.yaml` is unpinned and
unapproved: never run `chronotrace approve` on the user's behalf — approval is theirs.

```bash
uv sync --locked                 # Python 3.12 (3.11-3.13 supported)
uv run pytest                    # offline; opt-in live tests are marked `live` and skipped
uv run ruff check src tests && uv run ruff format --check src tests
uv run chronotrace smoke         # validate -> plan -> fake run -> audit -> report
uv run chronotrace export-schemas  # after changing record models; a test enforces this
```

Invariants enforced by tests (do not weaken them to make a change pass):
- `features.extract` only ever receives a `TimingTrace`; labels live in `attempts.jsonl`.
- `ALLOWLIST` in `features/registry.py` is the only path into a model.
- Raw `events.jsonl` / `attempts.jsonl` are append-only; recovery may only drop an
  uncommitted tail. Resume must reproduce the uninterrupted run byte-for-byte (virtual clock).
- Non-`fake` adapters require `review.approval_hash == protocol.content_hash()`.
- Sealed `confirm` split is never loaded by `eligible_attempts`.
- Every synthetic report carries the watermark at top and bottom (stub-served runs too).
- Ollama adapter: loopback only, `trust_env=False`, no redirects, digests pinned; a real
  stack is never timed with the virtual clock; resume refuses a changed stack.
- Chunk gaps stay chunk gaps even when B1 `eval_count` equals the answer-event count.
- `nui.*` host-state features exist only for the X1 audit; never add them to T*/X2/P1.
  Host state is recorded on the real clock only (virtual runs stay byte-reproducible).
- Resume refuses if the package `source_sha256` changed since the run started.
