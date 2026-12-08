# 0004 — Parked track: multi-boundary interaction timing ("chronological triangulation")

**Status:** parked. Design note only; no code, schema or protocol changes. Nothing here is
approved for data collection. Unpark only through the gates in §6.

## 1. Why this exists

Huntress, *Detecting ARTEX intrusions* (7 Dec 2026,
https://www.huntress.com/blog/detecting-artex-intrusions), describes intrusions run by an
LLM-driven offensive agent framework. Detection there rests on host artifacts (file and job
names, leaked LLM delimiters, intent IDs); command tempo is supporting evidence only (one
incident logged 270+ commands in under an hour, 82 of them in a single 10-minute window).
The post publishes no dataset or controlled comparison.

Two consequences for ChronoTrace:

- **It does not touch the current scope.** ChronoTrace times inference at boundaries of a
  stack we own. A defender never sees an attacker's token stream, only what executes on
  their own hosts.
- **It is an uncontrolled instance of the central question at a new boundary.** The formal
  model already contains actor mode `A` (spec §3, §7). Tempo-based suspicion is a
  rate-only claim, which H2 treats as the baseline to beat, not as a finding.

## 2. Principle: every timed interaction is a candidate signal

Any interaction that can be timestamped may carry information about the process that
produced it. It becomes *evidence* only when it beats its own rate and length baselines on
held-out data. More angles are better only under four conditions:

1. **Separate tiers.** Each boundary is recorded, featurized and scored on its own before
   any fusion (extends spec §5: tiers are never silently pooled). Otherwise a fused result
   cannot say where the information lives.
2. **Pre-declared angles.** Every added boundary or feature set is another chance of a
   spurious win. Boundaries, targets and baselines are fixed in the protocol before data
   exist; confirmation blocks stay sealed.
3. **Calibrated clocks.** Detail finer than a clock's calibrated error is noise. Resolution
   is reported per boundary, and no cross-domain subtraction happens without a documented
   offset/drift estimate (spec §5).
4. **Measured observer cost.** Every instrument perturbs what it times (cf. D15). Each
   collector's overhead is measured and a collector-off control block is run.

So the best model is not the one with the *most* chronological detail but the one with the
most *accurate and aligned* detail: every boundary calibrated, cross-checked, and shown to
add information beyond the boundaries already present.

## 3. Chronological triangulation

Several fields locate a hidden source from timing observed at multiple receivers:
time-difference-of-arrival in GPS and seismology, interaural time difference in hearing,
network tomography (inferring internal link delays from end-to-end paths), and forensic
super-timelines that cross-check timestamps from independent logs to expose tampering. The
shared requirement is clocks with known offset and drift.

Applied here: record **one session at several boundaries at once**. Differences between
the same event's times at inner and outer boundaries isolate each layer's contribution
(inference, tool execution, orchestration, transport), and agreement between boundaries is
itself an audit.

### Boundary ladder for an agent session (inner → outer)

| Boundary | What is timed | Status | Clock domain |
|---|---|---|---|
| B2 server token | token production / enqueue | spec §5, optional | server |
| B1 server aggregate | prompt/decode durations and counts | implemented (Ollama) | server-reported |
| B0 client stream | request send, content chunks, end | implemented | client `perf_counter_ns` |
| B3 agent loop (new) | LLM call sent / first chunk / last chunk; tool call issued / started / returned; next call | proposed | same process as B0 |
| B4 host process (new) | process create/exit for commands run in the sandbox VM (what an EDR sees) | proposed | VM; needs calibration |
| B5 VM network flows (new, optional) | flow start/end and byte counts on the VM's own interface; no payloads | proposed; needs explicit approval (spec §5 bars packet capture beyond the owned client) | VM |
| B6 human input (new) | key/click intervals, no key content | Phase 4 rules only | input device |

## 4. Hypotheses (draft H6 family; exploratory until a confirmation block is sealed)

- **H6a — actor mode beyond rate.** At B4, actor mode (LLM agent / human operator /
  deterministic script) on identical tasks is predictable beyond rate-only baselines
  (command count, mean and median inter-command gap, session duration). Null: rate explains
  the gain, so report a rate characterization and make no shape claim (spec §12 pivot rule).
- **H6b — decomposition.** Agent inter-command gaps at B4 decompose into inference time
  (B0/B1), tool runtime (B4 process durations) and orchestration residual (B3). Report the
  share of gap variance per component with intervals. Null: tool runtime dominates and
  inference timing is not recoverable at B4.
- **H6c — attenuation.** For the same sessions and a fixed target, measure held-out gain
  (bits) at every boundary. Where an outer boundary only re-observes events an inner one
  already saw (e.g. B2→B0), information about the target cannot increase
  (data-processing inequality). A measured gain *increase* there flags leakage, a bug, an
  unmodelled extra source or an estimator artifact, and counts as an audit failure until
  explained. Boundaries that observe different processes have no assumed order.
- **H6d — parallel interleaving (exploratory).** Orchestration `O` manipulated: one vs two
  concurrent task branches. Does the actor-mode signal survive interleaving, and can
  branches be separated from timing alone?

## 5. Controls and leakage rules

| Control | Confound it removes |
|---|---|
| Same task set for every actor; held-out task family in test | task content standing in for actor |
| Timing-replay script: the agent's exact command sequence replayed with (a) its own gaps shuffled, (b) fixed gaps | order/content vs timing (generalizes the gap-order-shuffle control) |
| Rate-matched script | speed vs shape, directly |
| Human working from a fixed command list vs free-form | planning time vs typing time |
| Timing-only features at B3/B4: event kinds and timestamps only; command strings, paths, delimiters and IDs never enter features | the model rediscovering content artifacts (the article's actual detector), a separate and already-solved problem |
| Cross-boundary consistency audit: an event seen at two boundaries must agree within calibrated error | clock drift, dropped events, tampered logs |
| X1 nuisance audit and collector-off blocks | host state and observer cost |
| Local backend only in the first pass; any hosted backend is a separate approved condition | transfer shift (expected to be large; H4) |

## 6. Scope, safety, decisions and gates

- **D17. Benign tasks on an owned, disposable VM.** Tasks are ordinary administration
  (inventory, log rotation, service configuration, file search). No offensive frameworks,
  exploit payloads or third-party systems. The label is actor mode, never "attack"; timing
  is not evidence of intent.
- **D18. No raw LLM shell strings.** The agent acts only through an allowlisted,
  parameterized tool layer inside the VM (CLAUDE.md non-negotiable). This limits external
  validity against free-shell agents; a free-shell sandbox mode would be a recorded
  departure needing explicit approval.
- **D19. Human data.** The first human sessions are the owner's own, self-consented; anyone
  else only under Phase 4 rules. With one participant, "human" means *this person*: no
  claim about humans in general.
- **D20. Tiers before fusion.** A fused multi-boundary model is reported only beside every
  single-boundary result, and its gain is stated over the best single boundary.

### Gates to unpark

1. Phase 0 G0 passes on the real local stack.
2. B3/B4 instruments validated against planted fixtures with known spawn times, to the same
   standard as B0; VM↔host clock offset and drift measured.
3. A written protocol for this track, pinned and approved by the owner via
   `chronotrace approve`.

### Pilot sizing sketch (not approved)

3 actor modes × 6 tasks × 3 repeats × 2 days = 108 sessions, 36 of them human (about 6 h
at ~10 min each). The session is the unit; commands within a session are not independent
samples. Size any confirmatory run from pilot between-session variance, not from this
sketch.

## 7. Build list when unparked (not started)

Schema event kinds (`tool_call_issued`, `tool_started`, `tool_returned`, `proc_start`,
`proc_exit`, `flow_start`, `flow_end`); an agent-harness adapter emitting B3 on the B0
clock; a VM-side B4 collector; VM↔host calibration (extend `calibrate`); B4 timing features
and a rate-only baseline `R0`; the consistency audit; a per-boundary attenuation report.
