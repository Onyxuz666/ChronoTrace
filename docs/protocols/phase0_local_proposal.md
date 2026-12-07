# Phase 0 — local instrument validation: proposal for approval

Status: **PROPOSED, not approved.** Requires M1 (Ollama adapter) to be implemented and
merged first. Nothing in this document has been run. No science claim follows from
Phase 0 under any outcome; it decides only whether the instrument is fit for Phase 1.

## Purpose

Establish that ChronoTrace records client-boundary (B0) stream events and server
aggregates (B1) from a local Ollama server completely, monotonically and with measured
observer overhead — gate G0 in `RESEARCH_AND_BUILD.md` §9.

## Scope and authorization

- Host: the user's own machine only. Loopback (`127.0.0.1:11434`) only; the adapter
  refuses any other host. No packet capture, no third-party services, no human data.
- Cost: local compute only; paid spend cap 0.
- Content: synthetic neutral prompts generated from a fixed seed; generated text is not
  retained (hash only).

## Fixed environment (recorded in the manifest, not varied)

One OS path (Windows-native **or** WSL2 — choose one and keep it), one Ollama version,
GPU offload settings, context length, temperature 0, fixed sampling seed, `keep_alive`
policy, power plan plugged in. Record Ollama version, model digests (`ollama show`),
GPU/driver, RAM, OS build.

## Design

| Factor | Levels |
|---|---|
| model artifact (target, plumbing only) | 2 small quantized instruct models, e.g. a ~1B and a ~1.5–3B Q4 GGUF — exact names, digests and licences chosen on the machine |
| input length bin | ~64 and ~256 tokens |
| prompts per bin | 1 |
| repeats | 2 |
| blocks | 4 (≥2 sessions on different days if practical) |
| warm-up | 1 per block, excluded |

2 × 2 × 1 × 2 × 4 = **32 measured + 4 warm-up = 36 requests** (within the spec's 20–40).
Max output 128 tokens; request timeout 120 s; max 1 retry; caps: 50 requests,
40 000 tokens, 2 wall-hours. Expected wall time is unknown until measured; at an
assumed 10 s/request ≈ 6 minutes plus model loads.

## Pre-run (no model calls)

1. `chronotrace calibrate` ×5 on the host: clock resolution, call overhead, real-sleep
   replay error distribution.
2. Fake-adapter replay with real sleeps through the full runner: observed vs emitted
   gaps; this sets the G0 replay-error tolerance.

## Measurements and G0 pass criteria (proposed; fix before running)

1. ≥99% of planned measured attempts produce complete, schema-valid records; every
   failure has a status and is reported.
2. Zero negative within-attempt deltas; zero seq gaps; zero orphan events.
3. Chunk semantics: compare B1 `eval_count` with the number of B0 content events per
   request. If not 1:1 for every request, label chunk multiplicity **unknown** and
   forbid any per-token interpretation (expected, but must be measured, not assumed).
4. B1 `eval_duration` vs B0 first→last content span: report the distribution of the
   difference (transport + buffering); no pass threshold, descriptive only.
5. Observer overhead: median added latency of instrumented vs bare streaming reads in
   controlled local replay < 5% (spec example threshold), else report and fix.
6. Thermal/drift: report per-block median TTFC and gap; flag monotone drift.

## Explicitly not concluded

Whether the two models are distinguishable. The report will show the analysis tables
(watermarked REAL, exploratory) only to exercise the pipeline; with 8 test requests no
discrimination claim is possible and none will be made.

## What approval means

Approval is given to the exact protocol hash printed by
`chronotrace validate docs/protocols/phase0_local.yaml` once M1 exists and the YAML
names the exact model digests. Any change to the YAML invalidates the approval.

## What the user would need to do (when M1 is ready)

Install Ollama and uv on the machine, pull the two chosen models, and run three
commands that will be supplied with M1. Everything else is automated.
