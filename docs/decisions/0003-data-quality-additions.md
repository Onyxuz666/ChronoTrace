# 0003 — Data-quality additions before Phase 0

**Status:** implemented, not yet exercised on a real stack. Synthetic/stub tests only.

## Why

M1 could collect timing traces, but several things that decide whether those traces are
*interpretable* were unrecorded. Each item below closes a specific way a future result
could be wrong without anyone being able to tell.

| Addition | Failure it guards against | Where |
|---|---|---|
| Code provenance: `git_commit`, `git_dirty`, `source_sha256` in manifest + report; resume refused on source change | A run silently assembled from two code versions; results not traceable to code | `provenance.py`, `capture/runner.py`, report "Code provenance" |
| GPU residency via `/api/ps` after every request; `gpu_residency_violation` excluded (or `partial_gpu_offload` flagged when `require_full_gpu: false`); `gpu_residency_unknown` if unavailable | Partial CPU offload changes per-token timing by large factors and would masquerade as a model difference | `adapters/ollama.py` `final_stats` |
| Output fingerprint (`content_retention: hash`, SHA-256 only) and determinism audit | "Same condition" producing different computations (different outputs) inflates variance and can create spurious structure | `analysis/audit.py` `output_determinism` |
| Measured input length (B1 `prompt_eval_count`) → `cov.input_tokens_measured`, extra baseline `P1M` | Tokenizers differ across models; nominal bin length is not the real input length, so a length baseline built on it is too weak | `features/extract.py`, `analysis/evaluate.py` |
| Per-request host state (CPU %, memory %, battery, GPU temperature, SM clock, power, P-state) and X1 nuisance audit | Thermal throttling, background load or power state correlated with run order — and hence with blocked conditions — being read as a system signature | `capture/hoststate.py`, `features/registry.py` `NUISANCE`, controls `:nuisance_x1` |

## Decisions and departures

- **D12. `P1M` is a separate set, not a change to `P1`.** The fake adapter and B0-only
  stacks cannot report `prompt_eval_count`; folding it into `P1` would make the
  protocol's declared baseline undefined there. Analysis adds the `P1M` comparison
  automatically whenever measured input length exists.
- **D13. `nui.*` features enter only the X1 audit model.** They are in `ALLOWLIST` so
  they pass the leakage audit, but no protocol feature set contains them. X1 uses only
  the host metrics present on every eligible row (a machine without GPU sensors gets a
  CPU/memory/battery-only X1, reported by column name).
- **D14. Host state only on the real clock.** Virtual-clock fixture runs must stay
  byte-reproducible across resume; sampling the host there would break that and measure
  nothing about the synthetic process.
- **D15. Host sampling is outside the timed window** (before request start / after the
  stream ends), but it is not free: `psutil` and one `nvidia-smi` call per request add
  wall time between requests. This changes inter-request spacing, not within-request
  timestamps.
- **D16. Output determinism is a check, not a proof.** The cache-bust nonce makes prompts
  differ by a 12-hex prefix, so identical outputs are expected for a copy task at
  temperature 0 but are not guaranteed by construction.

## Phase 0 impact

`docs/protocols/phase0_local.yaml` now sets `content_retention: hash` (content hash
changes, so any approval must be given after this commit). G0 criteria 8–11 added in
`docs/protocols/phase0_local_proposal.md`.

## Not done here (proposed, not approved)

Groups 2 and 3 from the post-M1 review are not implemented; group 2 is intended for the
Phase 1 protocol.
