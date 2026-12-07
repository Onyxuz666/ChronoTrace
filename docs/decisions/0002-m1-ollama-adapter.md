# 0002 — M1: local Ollama adapter and measurement validation tooling

Date: 2026-12-07. Status: accepted for M1. No real serving stack has been contacted from
this repository's CI or development environment; every M1 test uses an in-process
mock transport or the bundled loopback stub server.

## What M1 adds

- `adapters/ollama.py`: streams `/api/chat` NDJSON; emits B0 events (headers, answer /
  reasoning content chunks, metadata, end) with `token_count=None`; captures B1
  aggregates (`prompt_eval_count`, `eval_count`, `eval_duration`, `load_duration`,
  `prompt_eval_duration`, `total_duration`, `done_reason`) and copy-task compliance.
- `prepare()`: verifies server version and that every mapped model is present with the
  **pinned digest**; records version, digests, model details, chat-template hash, request
  options, host OS/WSL and NVIDIA GPU state (`nvidia-smi` fixed query, no shell).
- Runner: refuses a real stack with the virtual clock; refuses to resume if the Ollama
  version or any digest changed; GPU snapshots at block start/end; B1 stats and adapter
  QA flags stored on each attempt record.
- `tasks/fixed_copy.py`: neutral word-list copy task. Asks for three repetitions so both
  length bins hit the shared `num_predict` cap; compliance scored without keeping text.
- Planner: optional split-plot ordering (`design.whole_plot_factor`) — each model forms
  one contiguous sub-block per block, randomized order, with its own warm-ups.
- Predeclared exclusion: attempts flagged `model_load_in_request` (B1 `load_duration` >
  `load_flag_ms`) are counted and excluded from timing analysis.
- Audit/report: B1-vs-B0 diagnostics (eval_count vs answer-event agreement; client
  first→last span vs server `eval_duration`) and an environment section.
- CLI: `inventory`, `pin`, `approve` (interactive; types a hash-bound phrase),
  `calibrate --loopback`; `run`/`resume` pick the clock automatically.
- `adapters/ollama_stub.py`: Ollama-compatible loopback server recording flush times,
  used by tests and by `calibrate --loopback`. Runs served by it are labelled SYNTHETIC.

## Decisions

1. **B0 is the timing record; B1 is captured alongside.** `observation_boundary` stays
   `client_event`. Gaps remain inter-chunk gaps even when B1 `eval_count` equals the
   number of answer events — a 1:1 count is reported, not promoted to "token timing".
2. **Output-length covariate (P1) uses B1 `eval_count`** when per-event token counts are
   unverified. It is a server-measured length, never derived from the chunk count.
3. **Labels come only from the manifest.** The validator blocks any non-model factor with
   more than one level under the Ollama adapter (`factor_unrealizable`): the adapter
   cannot realize it, so its labels would be fiction.
4. **Pinning and approval are separate human steps.** `pin` changes the protocol hash and
   resets any approval; `approve` requires typing `approve <first 8 hash chars>`. The
   agent building this software does not run `approve`.
5. **HTTP client hardening.** `trust_env=False` (environment proxies ignored),
   `follow_redirects=False`, loopback host checked against `privacy.allowed_hosts`,
   explicit connect/read timeouts. This resolves departure D3 for the Ollama adapter
   (a silent stream now ends in `timeout` after `read_timeout_s`).
6. **Prefix cache.** A per-attempt nonce prefix (`cache_bust_nonce`) prevents reuse of a
   cached prompt prefix across attempts; the chat template's own prefix may still be
   cached, so cache state is reported as unverified.

## Measured on this development container (stub server, not Ollama)

`calibrate --loopback`: flush-to-stamp latency median ≈ 0.05 ms, p95 ≈ 0.13 ms; the
instrumented path (JSON parsing + event construction) was indistinguishable from a bare
line read. This characterizes HTTP framing + parsing + stamping on Linux loopback only;
it must be re-measured on the target Windows machine before Phase 0.

## Still open

- Real-Ollama behaviour (chunk multiplicity, `eval_duration` semantics, load behaviour on
  Windows/RTX 4060) is unmeasured until the opt-in live tests and Phase 0 run.
- llama.cpp server adapter (second stack) remains M3.
- Concurrency/load factor remains blocked (sequential runner).
