# 0001 — M0 gap analysis, architecture decisions, phased checklist

Date: 2026-12-07. Status: accepted for M0. Scope: offline synthetic scaffold only.

## 1. Gap analysis (repository vs. specification)

The repository was empty at handover (no commits, no code). Nothing existing had to be
preserved or reconciled; the handover documents were copied in verbatim
(`RESEARCH_AND_BUILD.md`, `CLAUDE.md` + an appended "working commands" section,
`docs/research/HANDOVER_START_HERE.md`).

| Spec area (RESEARCH_AND_BUILD.md) | Before | After M0 |
|---|---|---|
| §10 typed protocol, JSON Schema | none | `protocol/models.py`, `schemas/*.json` (test enforces freshness) |
| §10 validator checks 1–7, statuses | none | `protocol/validate.py`; 21-case flawed-proposal gold suite, 100% detection |
| §7 DOE, blocked randomization, cardinalities | none | `design/factorial.py`; 192 / 768 exact; rank + aliasing checks |
| §9 split policy, sealed confirmation, lineage | none | `design/split.py`; intersection audits; lineage hashes in reports |
| §5 B0 event contract, clocks, QA | none | `adapters/`, `capture/`; virtual + monotonic clocks; per-attempt QA flags |
| §7 budget dry run, hard stop, cancel, resume | none | `protocol/budget.py`, `capture/runner.py` |
| §8 feature sets P0–T3, X2, allowlist, leakage | none | `features/`; allowlist + canary audits |
| §9 metrics, grouped uncertainty, controls | none | `analysis/evaluate.py` |
| §12 reporting | none | `analysis/report.py`; synthetic watermark top and bottom |
| §5 B1/B2, Ollama/llama.cpp adapters | none | **not started (M1)** |
| §10 architect (proposer/critic/compiler) | none | **not started (M5)** — validator is the deterministic core it will call |
| §10 adaptive allocation, §3 H5 human data | none | **not started (M6), gated** |

## 2. Architecture decisions

1. **Sequential, synchronous M0 runner.** `Adapter.stream()` is a sync iterator and
   `max_concurrency` must be 1. Rationale: determinism and simple resume semantics before
   any concurrency factor exists. Concurrency (Phase 2 load factor) will need an async
   runner and episode-level units; the validator blocks `max_concurrency > 1` until then.
2. **Runner owns the clock.** Adapters never timestamp; the runner stamps at the
   read/parse boundary. Fixtures use a per-attempt `VirtualClock` (exact oracles,
   byte-identical reruns); real runs use `perf_counter_ns`. UTC is provenance only.
3. **Labels and timing are physically separate.** `events.jsonl` holds timing;
   `attempts.jsonl` holds the label table. Feature extraction accepts only a
   `TimingTrace` (timestamps + permitted length covariates), so labels/IDs/errors cannot
   reach it by construction; the allowlist and canary tests are the second line.
4. **Append-only raw data + atomic manifest.** Events are written before the committing
   attempt record, each in one fsynced write. Recovery may only truncate a torn line or an
   uncommitted tail; this is logged in `manifest.recovery`.
5. **Approval binds to a content hash.** `Protocol.content_hash()` excludes the review
   block; non-fake adapters require `review.approval_hash` to equal it. Fake runs need
   only a valid protocol (offline, synthetic, zero cost).
6. **Undefined beats fake numbers.** Single-class train, unseen test classes, empty
   eligible sets, <5 groups for a CI and one-class test splits return explicit
   `undefined`/`None` with a reason.
7. **Dependencies kept minimal**: pydantic, typer, pyyaml, numpy, scikit-learn
   (+ pytest, ruff). JSONL instead of Parquet/DuckDB until data volume warrants it.

## 3. Departures from the specification (all deliberate, all revisitable)

| # | Spec says | M0 does | Why / when to revisit |
|---|---|---|---|
| D1 | `stream() -> AsyncIterator` | sync iterator, concurrency 1 | determinism first; async with load factor (M3) |
| D2 | background bounded writer | per-attempt in-memory buffer flushed after the attempt; `max_events_per_attempt` overflow → error status | equivalent guarantee at concurrency 1; revisit with async |
| D3 | deadline/timeout boundary | deadline checked on event arrival (post hoc) | **resolved in M1** for Ollama via HTTP read timeout; still post hoc for the fake adapter |
| D4 | sealed confirmation data | logically sealed (loader refuses `confirm`), same files | move to a separate `sealed/` store before any confirmatory run |
| D5 | Polars/pyarrow/DuckDB, hypothesis | JSONL only; no property-based tests | add when data volume / test surface justify |
| D6 | prompt families with paraphrase descendants | one family = one prompt seed | needed for H4 prompt-shift work (M3) |
| D7 | blocks as a factor role | `design.blocks`; `role: block` is rejected | simpler; session == block in M0 |
| D8 | covering arrays, D-optimal, mixed-effects inference | full factorial + rank/aliasing checks; logistic regression; group bootstrap | M3 / M4 |
| D9 | gates G0–G4 | margins carried in protocol; gates not auto-evaluated | needs real data (M1+) |
| D10 | T1 = "timing distribution" | implemented as listed, **but two listed T1 features (robust jitter, first/last ratio) are order-sensitive**; added order-invariant `M1` control set | T1-vs-T2 is therefore not a clean marginal-vs-order contrast; use the gap-order-shuffle control or `M1` for that claim |
| D11 | worst-case budget over cap | warning, not blocker (nominal over cap is a blocker) | runner hard-stops on actual reservations; caps include in-flight work |

## 4. Findings from synthetic runs (pipeline behaviour, not science)

- **Noise floor exceeds the provisional G2 margin at pilot scale.** Under the `null`
  process (identical timing for all labels), one of three seeds gave +0.10 bits/request
  gain on a single held-out block of 32 requests (20-permutation p = 0.048, the minimum
  possible). The spec's candidate G2 margin is 0.05 bits. Implication: G2 cannot be judged
  from one held-out block; the confirmation sample needs many independent blocks, and the
  margin and block count should be set by simulation from Phase 1 variance before freezing.
- **Irrelevant features cost log loss.** For the speed-only planted factor, scale-free
  T3 scored −0.3 bits vs prior (overfitting with n_train = 96). Negative gains are reported
  unclipped, as the spec requires; small-sample shape analyses will look worse than prior
  even when harmless.
- **Controls behave as designed.** Positive control recovers planted effects (>0.8 bits);
  speed-only factor is invisible to shape-only T3; ordered features separate
  same-marginal/different-order processes where order-invariant features cannot.

## 5. Phased implementation checklist

- [x] **M0** schemas, validator + gold suite, planner, splits, fake adapter, runner
      (budget/cancel/resume/recovery), features + leakage audit, grouped analysis +
      controls, reports, CLI smoke, 85 offline tests, ruff clean.
- [x] **M1** (see 0002) Ollama adapter (B0 NDJSON events + B1 `eval_count`/`eval_duration`), HTTP read
      timeout (D3), loopback enforcement in the HTTP client, opt-in `live` tests,
      environment manifest (Ollama version, model digests, GPU/driver, OS/WSL path),
      `calibrate` on the target host → **Phase 0 only after approval**
      (`docs/protocols/phase0_local_proposal.md`).
- [x] **Data-quality additions** (see 0003): provenance, GPU residency, output hashes,
  measured input length (P1M), host state + X1 nuisance audit.
- [ ] **M2** Phase 1 one-stack pilot (192); variance → power/precision simulation; freeze
      Phase 2 protocol and gate margins.
- [ ] **M3** second compatible stack (llama.cpp server, same GGUF), async runner + load
      factor, held-out tuples/families, confound/ablation report, decision memo.
- [ ] **M4** independent replication; physical sealed store; data/model cards.
- [ ] **M5** Benchmark Architect: proposer → this validator → critic; gold suite expanded;
      UI only over real run outputs.
- [ ] **M6** adaptive allocation / human-AI research — separate approval and ethics review.

## 6. Outstanding blockers

- No real serving stack is reachable from this environment; M1 needs the user's machine
  (Windows, RTX 4060 Laptop 8 GB reported — unverified) with Ollama installed.
- Exact model artifacts, licences and digests must be chosen and recorded on that machine.
- Windows-native vs WSL2 path must be fixed for the whole pilot (untracked factor otherwise).
