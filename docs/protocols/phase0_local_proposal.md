# Phase 0 — local instrument validation: proposal and runbook

Status: **PROPOSED, not approved.** Protocol file: `docs/protocols/phase0_local.yaml`.
Its only validation blockers are the two unpinned model digests, which are filled on the
target machine by `chronotrace pin`. Approval is then the user's act (`chronotrace
approve`) and binds to that exact file. Phase 0 decides only whether the instrument is
fit for Phase 1; no scientific claim follows from it under any outcome.

## Scope and authorization

- The user's own machine only; loopback `127.0.0.1:11434`. The adapter refuses any other
  host and ignores proxy settings. No packet capture, no third-party services, no human data.
- Cost: local compute only; paid cap $0. Prompts are synthetic word lists; generated
  text is not stored (a match fraction against the expected words is).

## Design (as encoded in the YAML)

| Item | Value |
|---|---|
| Models (target factor, plumbing only) | `llama3.2:1b`, `qwen2.5:1.5b` (Ollama library defaults; exact quantization and digest recorded by `pin`) |
| Length bins | ~64 and ~256 nominal input tokens (measured: `prompt_eval_count`) |
| Prompts per bin / repeats / blocks | 1 / 2 / 4 |
| Ordering | split plot: per block, models in random order as contiguous sub-blocks, 1 warm-up each |
| Requests | **32 measured + 8 warm-up = 40** |
| Output cap | 128 tokens (`num_predict`), temperature 0, seed 0, `num_ctx` 2048, `keep_alive` 10m |
| Timeouts | read (silence) 90 s; whole request 180 s; 1 retry max |
| Caps | 50 requests, 40 000 tokens, 2 wall-hours |
| Exclusion rule | attempts with `load_duration` > 50 ms are flagged and excluded from timing analysis (counted) |

Model licences: Llama 3.2 is under the Llama 3.2 Community License; Qwen2.5-1.5B is
Apache-2.0. Both are fine for private local measurement; check terms before publishing data.

## G0 pass criteria (fix before running; do not change after seeing data)

1. ≥99% of planned measured attempts complete with schema-valid records; every failure
   has a status and is in the report denominators.
2. Audit ok: zero negative within-attempt deltas, zero sequence gaps, zero orphan events,
   checksums match.
3. Chunk semantics measured: report the fraction of attempts where B1 `eval_count`
   equals the number of answer events. Whatever it is, gaps stay labelled inter-chunk.
4. B1 vs B0: report the distribution of client first→last span minus server
   `eval_duration` (descriptive only).
5. Instrument overhead: `calibrate --loopback` on the same machine — median
   flush-to-stamp latency < 1 ms and instrumented vs bare read within 0.5 ms. (A 5%
   overhead criterion is not computable without a ground-truth uninstrumented Ollama
   timing; this is the measurable substitute.)
6. Drift: per-block GPU snapshots and per-block median TTFC/gap reported; any monotone
   trend is flagged, not corrected.
7. Copy compliance reported per model (noncompliance is an outcome, not a failure).
8. GPU residency: `/api/ps` checked after every request; 100% of measured attempts fully
   in VRAM. Attempts flagged `gpu_residency_violation` are excluded and counted; more
   than 5% excluded fails G0 (the declared condition was not held).
9. Output determinism (`content_retention: hash`, only a SHA-256 of the answer is kept):
   ≥95% of attempts match their cell × prompt modal output. Lower means "same condition"
   did not mean "same computation"; report it, do not silently proceed.
10. Nuisance audit (X1): host CPU load, memory, battery, GPU temperature/clock recorded
    per request. X1 gain vs P0 must not exceed the practical margin; if it does, timing
    gains in that run are flagged as possibly confounded.
11. Provenance: the report names the git commit and source hash of the code that
    collected and analysed the data; `git_dirty=false` for any run you intend to cite.

Explicitly not concluded: whether the models are distinguishable. Analysis tables are
produced only to exercise the pipeline; 8 test requests support no such claim.

## Runbook (Windows, PowerShell)

Choose Windows-native **or** WSL2 and use it for the whole of Phase 0. Plug the laptop in.

1. Install Ollama (ollama.com) and uv (docs.astral.sh/uv). Get this repository branch
   onto the machine (GitHub → Code → Download ZIP, or git clone).
2. In a terminal in the repository folder:

```powershell
ollama pull llama3.2:1b
```

```powershell
ollama pull qwen2.5:1.5b
```

```powershell
uv sync --locked
```

```powershell
uv run pytest
```

```powershell
uv run chronotrace calibrate --loopback --out data/calibration.json
```

```powershell
uv run chronotrace pin docs/protocols/phase0_local.yaml
```

```powershell
uv run chronotrace approve docs/protocols/phase0_local.yaml
```

```powershell
uv run chronotrace run docs/protocols/phase0_local.yaml --adapter ollama
```

3. The run prints its folder (`data/runs/<run-id>`). Then:

```powershell
uv run chronotrace report data/runs/<run-id>
```

If interrupted: `uv run chronotrace resume data/runs/<run-id>` (refused if Ollama or a
model changed in between — start a new run instead). Send back `report.md`,
`manifest.json` and `data/calibration.json`; nothing else needs to leave the machine.
