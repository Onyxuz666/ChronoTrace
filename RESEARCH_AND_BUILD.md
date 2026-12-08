# ChronoTrace
## Compositional Temporal Fingerprinting & Benchmark Architect
**Research and engineering specification | v0.1 | 7 December 2026**

Prepared for Claude as an implementation handover. This document is a proposed protocol, not a validated scientific result. It is grounded in a targeted literature review; novelty is provisional, not a patentability or exhaustive systematic-review claim. All numerical thresholds and sample allocations below are proposed starting values, not published performance or power guarantees. No existing ChronoTrace code was inspected; integrate with the actual repository if available.

## 1. Executive decision

ChronoTrace is two connected systems, not one classifier or a general reasoning test:

- **ChronoTrace Lab:** collect high-quality, authorized temporal traces; estimate repeatability, discriminability, component attribution, generalization and uncertainty. The first research object is local LLM inference.
- **Benchmark Architect:** translate a natural-language research question into a constrained, versioned experiment protocol; propose competing hypotheses, validate feasibility, estimate costs, generate tasks/configurations, execute approved experiments, and analyze evidence. ChronoTrace Lab is its first supported domain.

Do not conflate a model reasoning *about* time with the timing of a model's *execution*. The former is a possible future independent evaluation track. Likewise, training a classifier on traces is not the same as training a foundation model. Do not claim a cognitive or security capability from inference speed alone.

The central research question is: **Under a defined observation boundary and population of compatible systems, how much information about the constituent processes and their interactions survives in observed temporal event sequences, and under what shifts does it cease to be recoverable?**

First deliver a useful null-result-capable laboratory. Do not build a universal detector or a large neural model before collecting valid data. Scope: local, first-party, consented evaluation only. No external target discovery, covert fingerprinting or collection of other people's traffic. Possible legitimate downstream uses include first-party performance regression diagnosis, monitoring of an approved deployment, and research into observability limitations. Timing is not cryptographic attestation, proof of identity, evidence of malicious intent, or proof of consciousness.

## 2. Literature review and novelty boundaries

| Prior work | What it establishes / motivates | What it does not establish for us |
|---|---|---|
| [1] Alhazbi et al., LLMs Have Rhythm (2025; IEEE OJCOMS / arXiv) | Timing-derived model fingerprints can work across selected models and deployments. Paper studies 16 small models and 10 proprietary models, including network variation; uses time-series features and a neural classifier; tests on newly collected traces. | Universal, stable, independent attribution of all component identities; human-AI composition; timing-only isolation from throughput, packet sizes, and other correlated variables. Replicate a first-party subset rather than assume published scores transfer. |
| [2] Wimbauer et al., Fingerprinting Inference Systems (2026 preprint) | Same model can produce stack-dependent textual differences; engine/backend/hardware identification demonstrated in finite known reference configurations. | This is **output-based numerical fingerprinting**, not evidence that timing alone identifies each component. Explicit limits include access to reference systems and finite configurations. |
| [3–5] PagedAttention, Sarathi-Serve, MLPerf Inference | Memory management, prefill/decode scheduling, batching and serving load matter. Standard performance metrics provide baselines. | Performance measurements do not uniquely recover the stack. |
| [6] vLLM benchmark documentation; [7] Ollama API; [8] OpenTelemetry | Existing metrics, server aggregates and streaming instrumentation are useful integration points. | API events are not automatically token-generation events; aggregate duration cannot reconstruct an event sequence. |
| [9] NIST ACTS; [10] NIST DOE | Constraint-aware covering arrays and blocked factorial designs reduce wasted experiments and help measure interactions. | Pairwise coverage is not proof of estimability, statistical power or higher-order generalization. |
| [11] WILDS; [12] grouped CV | Evaluation must distinguish deployment shifts and keep correlated observations together. | IID holdout accuracy is not OOD performance. |
| [13] catch22 | Established time-series feature families; useful optional baseline. | Generic features are not necessarily appropriate for irregular event arrivals; check assumptions. |
| [14] CMU keystroke benchmark | Human timing can be statistically structured; repeated sessions matter. | Does not validate human-AI joint inference, person identification or typing generalization to every device. |
| [15] AutoBencher; [16] BenchAgents; [17] Inspect AI | Declarative, agent-supported benchmark creation and reusable execution interfaces exist. | Automated proposals are not automatically valid scientific protocols. |
| [18] Bayesian experimental design; [19] adaptive holdout research | Adaptive allocation may improve expected information gain; reuse of evaluation data can invalidate confirmation. | A planner cannot promise true information gain without a justified predictive model. |
| [20] TimeBench; [21] LiveBench | Objective scoring and temporal reasoning are relevant adjacent benchmark ideas. | Temporal reasoning is a separate construct from execution fingerprints. |
| [22] USENIX token-length side-channel study | Timing/length-related telemetry can raise privacy issues. | No authorization for extracting others' data; not needed for ChronoTrace. |
| [23] Sequential Isolation Methodology (2026 preprint) | Controlled sequential inference benchmarking and explicit workload variation are relevant to repeatability. | Does not establish the ChronoTrace inference hypothesis. |

Proposed contribution: a **factor-aware, explicitly observation-tiered benchmark** that tests timing-only attribution under crossed interventions and disjoint component combinations, with simple baselines, nuisance controls, uncertainty and abstention, plus an adaptive protocol authoring layer. Individual ideas overlap existing work. The exact integrated contribution, performance and novelty remain to be tested. Search follow-up before a publication: citation graph for [1,2], proceedings in ML systems, time-series classification, side-channel privacy, system identification, fractional factorial design and automated eval generation; log query, date, inclusion/exclusion and primary source. Do not claim 'first' without that review.

## 3. Formal model and hypotheses

Let C=(A,M,S,H,O,E,Q) be actor/process mode, model artifact, serving stack, hardware, orchestration, environment and workload/prompt. Let Z denote nuisance state (thermal, queue, cache, operating system, background load), and B observation boundary. The observed marked event process is

`T_B ~ P(T | C, Z, B)`.

Think of an execution as a sequence `(event kind, local timestamp, optional mark)` rather than a fixed waveform. At client boundary, buffering and transport transform the underlying process; they can erase or add temporal structure. The mapping need not be injective. Two configurations may induce indistinguishable distributions. A single trace cannot in general uniquely invert a many-to-one observation map. Use conditional claims, e.g. prediction of a known label given a known measurement setting.

For a target component Y and permitted observable context W, the conceptual quantity is `I(Y; T_B | W)`. Direct mutual-information estimation in high dimensions is difficult. Use held-out proper scoring-rule gains as an operational measure of predictive information: `gain_bits = (CE_baseline - CE_trace)/ln(2)`, where CE is multiclass natural-log loss and both models are fitted without test labels. This is a model-dependent estimate, not proof of exact mutual information. Include confidence intervals and negative gains; no clipping into success.

**H1 (repeatability/discrimination):** within an observation boundary, repeated blocks of controlled known configurations contain timing information about model/stack beyond a prior predictor. Null: out-of-block predictive improvement is absent or practically negligible.

**H2 (shape beyond speed):** sequence/distribution features improve on length-aware summary timing (TTFC, total duration, mean chunk interval, output length). Null: summary timing explains available signal; this is informative, not failure of H1.

**H3 (component composition):** factorized prediction of known component levels generalizes to valid held-out tuples of those levels, while nuisance factors are varied. Null: predictions collapse on unseen tuples; learned associations are configuration-specific. Entirely unseen levels require abstention/open-set methods, not forced classification.

**H4 (robustness):** information retained under held-out prompt family, day, host, workload/cache state and first-party transport perturbation can be estimated; degradation is expected and should be quantified rather than hidden.

**H5 (future human-AI composition):** consented mixed human/system workflows may have measurable interaction-level timing structure beyond either isolated process. Null: aggregate signal is explained by task, UI, individual timing or machine pipeline. Do not start H5 until an ethics/privacy protocol and an adequately crossed pilot exist.

**H6 (parked; multi-boundary interaction timing, see `docs/decisions/0004-parked-multi-boundary-timing.md`):** one agent session recorded at several boundaries at once (B0–B2 plus agent-loop, host-process, VM-flow and, under Phase 4 rules, human-input events) on benign tasks in an owned VM. H6a: actor mode (LLM agent / human / script) is predictable at the host-process boundary beyond rate-only baselines. H6b: agent inter-command gaps decompose into inference, tool-runtime and orchestration components. H6c: held-out gain is measured per boundary; for nested boundaries it cannot rise outward, so a rise is an audit failure. H6d: signal under parallel task branches. Null for H6a: rate explains the gain. Do not start until the gates in that note pass.

**Optional separate cognitive track:** generate temporal ordering, interval arithmetic, periodic synchronization, or causal temporal-reasoning tasks with deterministic solvers. Measure answer quality separately from runtime. Never interpret slow/fast as intelligence without controlled evidence.

## 4. Architecture and trust boundaries

```mermaid
flowchart TD
 U[Research question + constraints] --> P[Protocol proposer / template registry]
 P --> V[Deterministic schema + feasibility / budget validator]
 V --> K[Scientific critic + independent review]
 K --> A[Human approval and protocol hash]
 A --> D[DOE planner and locked split assignment]
 D --> X[Authorized local execution runner]
 X --> R[Append-only raw events + manifests]
 R --> F[Allowlisted timing feature pipeline]
 F --> S[Grouped analysis / baselines / report]
 S --> E[Exploratory adaptive allocation]
 E --> V
 R --> H[Sealed confirmation data]
 H --> C[One-time frozen confirmation]
```

Use Python 3.11+ (select and lock a supported interpreter); Pydantic, Typer, httpx, numpy, scipy, pandas/Polars, pyarrow, DuckDB, scikit-learn, statsmodels, pytest, hypothesis, ruff. Optional: pynvml/NVML adapter, PyTorch, OR-Tools, Inspect AI, OpenTelemetry. Pin versions in lockfile; don't blindly install latest. Local Parquet/JSONL and SQLite or DuckDB metadata suffice; no SaaS, Redis, Kubernetes, or external DB for MVP. Streamlit or a small FastAPI UI only after CLI works. All endpoints loopback by default; remote requires explicit auth/allowlist. No arbitrary URL, shell, generated Python, or unrestricted tool execution from the planner.

Suggested repository:

```
CLAUDE.md
README.md
pyproject.toml
uv.lock
configs/{smoke,pilot,crossed,confirm}.yaml
schemas/{protocol,manifest,event,report}.json
src/chronotrace/
  cli.py
  protocol/{models,validate,templates,critic,budget,compiler}.py
  design/{factorial,covering,split,adaptive}.py
  adapters/{base,fake,ollama,llamacpp,server_events}.py
  capture/{clock,writer,runner,resources}.py
  features/{extract,registry,leakage}.py
  analysis/{baselines,split_eval,uncertainty,ood,report}.py
  storage/{manifest,paths,privacy}.py
  architect/{propose,review,plan}.py
  tasks/{fixed_copy,controlled_generation,reasoning_optional}.py
  ui/ # optional later
 tests/{unit,integration,fixtures,science}/
 docs/{research,protocols,decisions,data_card,model_card}/
 data/ # gitignored; raw, derived, manifests, reports, sealed
```

## 5. Observation and instrumentation contract

Three evidence tiers must not be silently pooled:

- **B0 client event boundary:** timestamp local request-send initiation, headers received if accessible, each complete parsed content event, first nonempty content event, last content event, end/error. Optionally timestamp raw HTTP read arrival in the *owned client* as a separate event type; no external packet capture. Client time includes buffering and scheduling; SSE/NDJSON event can represent zero, one or many model tokens. Name gaps inter-chunk/event gaps (ICG), time-to-first-content (TTFC). Distinguish visible reasoning vs answer channel if API provides both; never fabricate hidden reasoning data.
- **B1 server aggregate:** trusted local backend-reported prompt/decode token counts and durations, loading/queue fields when available; exact units and definitions recorded. For Ollama, official response includes `eval_count`, `eval_duration` (ns), `prompt_eval_count`, etc. This permits aggregate rate, not per-token reconstruction.
- **B2 server event:** instrument owned inference engine at a documented token-production/enqueue boundary; actual emitted token identifiers or counts and monotonic timestamps as permitted. B2 required for claims about true inter-token times. Separate scheduler, token production and transmission where available. Do not claim token computation timestamps when only emission/enqueue observed. No cross-host subtraction of monotonic timestamps. For cross-host analysis, correlate request IDs and compare durations locally; synchronized wall-clock measurements require documented calibration/error.

Use `time.perf_counter_ns()` for elapsed time (monotonic), UTC wall time only for provenance; clock resolution and timestamp overhead measured. Buffer writing outside the time-critical read loop; avoid printing/serializing content synchronously. Measure event loop lag, client CPU, dropped events and writer backlog. Keep client clock domain, run, process and event sequence IDs. Capture failures, cancellations, timeout boundaries, retry attempt IDs (each separate) and completeness. Do not silently impute timestamps. Negative within-domain deltas fail QA; legitimate equal timestamps retained. B0 accuracy limited by buffering; record parsing/transport versions. Compare aggregate token count with emitted event count and label chunk multiplicity unknown if not measured.

Example event (JSONL; relative time omitted here, derive from origin):

```json
{"schema_version":"1.0","run_id":"r-0001","session_id":"s-0001","request_id":"q-0001","attempt":1,"seq":3,"clock_domain":"client-c1","boundary":"client_event","kind":"content_chunk","t_ns":1234567890,"content_channel":"answer","byte_count":12,"token_count":null,"status":null}
```

Manifest separate from features: experiment/protocol hashes; software artifact, executable/container digest, model weights and tokenizer digests, chat template/version, quantization, model parameters, hardware/host pseudonym, driver/OS/runtime, thread/GPU offload, context length, sampling seed/temperature, prompt ID and family/hash, measured input/output token count, max tokens, concurrency/arrival policy, cache policy/actual observability, warm-up, block/day, resource snapshots (GPU load/memory/temp/clocks when available), budget, adapter and measurement tier, randomization seed, split, error/status, consent provenance if applicable. Do not store secrets, raw keys or identifying hostnames in released artifacts. Default to synthetic prompts and no raw generated text retention; optionally store hashed content or explicitly approved synthetic text for correctness checks, encrypted/restricted as appropriate. Use atomic writes and checksums, schema version, append-only attempt records, committed manifest after each block. Maintain raw and derived data separation.

## 6. Workloads and controls

Use two types of workload, separately reported.

1. **Controlled reproduction:** ask models to reproduce generated neutral synthetic sequences, matching intended output content; precompute reference. Verify actual output text/termination and actual tokenizer counts, record noncompliance. Identical text across tokenizers does not imply identical tokenization. Prefer a within-model shared tokenizer condition for stack/hardware attribution. If enforcing exact token count with an engine-specific mechanism, apply it to all compared stacks or report as separate condition. Avoid cherry-picking only compliant samples; report intention-to-test and a prespecified compliant subset.
2. **Natural controlled generation:** fixed synthetic prompts with different workload lengths and domains, matched by family across configs; use deterministic objective score when possible, separate free generation and quality. Cap output length consistently, report finish reason/actual count. No AI judge required for primary timing endpoints.

Pilot input-length bins: nominal ~64 and ~256 tokens, tolerance documented; output cap ~128 tokens for timing shape, actual counts recorded. Provide 4 distinct prompt seeds per length (8 base prompts), predeclare train/test family splits or independent confirmation family. Increase sequence length only when required; insufficient sequence length flagged rather than padded with fabricated timing. Prompt family and content are never primary timing-only features; permitted length context is reported in a separate variant. For longer contexts/concurrency, benchmark throughput and latency separately. Warm-up policy is explicit; warm-up excluded from inference. Caching `disabled/verified`, `warm/verified`, `unknown` distinguished; do not claim cold cache from a new request. Model load/startup separate from warm serving. Fixed timeouts, retry cap and request ordering balanced across configs. No target-specific prompts designed to extract private information.

## 7. Experimental design and realistic dataset sizing

Start on one machine. Existing user hardware is reported as Windows, RTX 4060 Laptop GPU 8 GB VRAM, 16 GB RAM; verify actual resources at run time. Select two or three small open-weight model artifacts that fit comfortably (e.g., quantized 1–3B models initially, exact names/revisions/licences verified locally); a 12B model is not required. Use same compatible GGUF artifact and tokenizer across Ollama and llama.cpp server where possible. Ollama and llama.cpp may share core inference implementation: label this a **serving-stack/wrapper comparison**, not independent engine proof. Windows native or WSL2 paths differ; record them and avoid mixing as an untracked factor. An independent engine (e.g., vLLM) is optional on suitable Linux/GPU hardware and only comparable on verified model/precision/tokenizer; cannot promise it fits this laptop. No GPU access is assumed in this handover.

| Factor | MVP levels | Later expansion / constraints |
|---|---|---|
| model artifact M | 2 compatible small models | 3+, same artifact across stacks for comparisons; family/size/quantization separable only if crossed |
| serving stack S | one first, then 2 compatible | independent inference engines if same weights/precision; never confuse wrapper with engine |
| hardware H | one fixed host | two+ distinct hosts/configs, preferably replicated physical machines per hardware class; crossed model/stack; otherwise host-level claim only |
| workload Q | 2 length bins; 4 prompts per bin | held-out prompt families, controlled vs natural, longer lengths |
| load E | idle vs bounded concurrent load (e.g., 2 requests) | actual arrival timestamps, queue/load; randomized blocks |
| cache/orchestration O | fixed verified state or unknown | cache, parallel tools, scheduling explicitly manipulated later |
| actor A | automated runner only | consented human, machine, hybrid crossover later |

**Phase 0 — instrument validation:** fake stream with known delays, deterministic virtual clock plus real local replay; ~20–40 real requests only after approval; compare observed versus emitted fixture times; no science claim.

**Phase 1 — one-stack feasibility:** 2 models × 2 input-length bins × 4 prompts per bin × 3 repeat attempts per prompt × 4 blocks = **192 attempted requests**. Each block includes all feasible cells, randomized/balanced model order subject to load/warm-up constraints. Blocks spread across at least two days when practical. Measure drift and runtime; use estimated variance to refine Phase 2. The 192 requests are not 192 independent deployment replications.

**Phase 2 — crossed pilot:** 2 models × 2 compatible stacks × 2 load levels × 2 length bins × 4 prompts per bin × 3 repetitions × 4 blocks = **768 attempted requests**. Here the factor-cell count is 16, with 48 attempts per cell across blocks. Concurrency load generators may generate additional workload requests; log and budget them separately; analysis unit for simultaneous requests may be a workload episode. For large model switches use split-plot/block design: randomize order of model/stack block and prompt order within; record actual nesting, use correct cluster level. Balance time-of-day/order. Do not pretend repeated calls on one loaded server are independent stack changes. Use matched prompt seeds across cells. Do not add hardware until crossed pilot demonstrates measurable signal and adequate QA.

**Phase 3 — composition and environment:** prefer 3 models × 2 stacks × 2 hardware environments where compatible; declare target factor tuples to hold out before recording/training. Ensure each held-out tuple uses constituent levels represented in training and check each target class support in test. If hardware resources are limited, use 3×2 on one host and reserve a tuple, not a hardware claim. Leave-one-tuple-out rotations are exploratory; lock one or more final independently acquired held-out tuples for confirmation. Additional unseen days, prompt families and environments recorded independently. A covering array can reduce nuisance-grid size but preserve all primary crossings and explicit replication. Use valid candidate set enumerated under compatibility predicates; greedy pairwise coverage then selected triples (M,S,H or M,S,load). Verify coverage, design-matrix rank/condition, aliasing and balance for predeclared main effects/interactions. If unidentifiable, report or add crossings; do not hide with a classifier. If candidate set huge, use constraint solver. D-optimal design (`log det(X'WX + λI)`) optional for prespecified effect model and valid candidates; not synonymous with information gain for a classifier. Estimate sample size from pilot block-level variance/desired interval precision via simulation and learning curves; do not predetermine 24k or 50k as scientifically necessary. Earlier roadmap scale was aspirational; start with 192/768 instead.

**Phase 4 — human-AI:** only after ethics review/consent, use within-participant randomized task crossover, identical interface/input modalities, multiple days, multiple participants and devices crossed when practical. Separate synthetic human-like processes from real human data and labels. Target workflow mode not personal identity. Record coarse event types (keypress interval or action timestamps with no key content; click/tool/handoff start/end), local clock domains, task IDs, input modality, consent and deletion keys. Group split by person/session/device; independent people in test. Pilot sample based on observed between-person variation, not arbitrary thousands of events. Do not infer intent, clinical condition or identify an individual. No covert logging.

### Cost and runtime model

`tokens = Σ(actual input + actual visible output + billed reasoning + auxiliary calls)`; estimates use worst-case provider-counted caps; local models incur compute rather than API token charges. For nominal 160 mean input + 128 output: Phase 1 ≈55,296 model tokens, Phase 2 ≈221,184, excluding warm-up, chat-template overhead, load-generator calls, retries, planner and optional evaluators. Max nominal 256+128 = 384 per request before template overhead, so 768 × 384 = 294,912 before auxiliary. Never use the nominal estimate as hard billing cap. Set sample protocol default caps 500k model tokens and 12 wall-hours for Phase 2 only as adjustable starting policy; default paid spend zero; cap total attempts, concurrent requests, max output and retries; preflight reservations account for in-flight requests. If cannot determine chargeable upper bound, reject paid run. Stop on budget, thermal policy, repeated failure, or explicit cancel, retain partial data and label incomplete. Report actual utilization. `wall-clock ≈ sum sequential durations + warmups/switches` (parallel workload modeled by episodes); pilot measure p50/p95, no unverified overnight promise. At 10 s average sequential, 768 ~2.13 h before overhead; at 30 s, ~6.4 h. User's device may be unavailable or throttled; no assumption about speed.

## 8. Feature and training protocol

Primary feature table: one row per request or prespecified episode; request key kept in join index only, never model input. Label table inaccessible to featurizer. Version features and units; explicitly record missingness, eligibility and reason. Use numeric float seconds for durations, integer nanoseconds for raw events. Fit scalers/imputers and select features within training folds only. Do not zero-fill unknown intervals. Missingness patterns and event counts can act as proxies; ablate them and report coverage by class.

Feature sets, ordered for nested comparisons:

| ID | Input | Purpose |
|---|---|---|
| P0 | class prior (uniform or train prevalence) | chance/prior |
| P1 | permitted workload covariates, input/output length only | proxy control, not a timing model |
| T0 | TTFC, elapsed, mean ICG, aggregate rate if same B tier | ordinary speed baseline |
| T1 | median, MAD, IQR, p10/p90/p95, CV, robust jitter, tail/gap fractions, first/last segment ratio | timing distribution |
| T2 | lag 1–8 autocorrelation, consecutive-gap differences, burst/run statistics, trend slope, optional entropy with fixed bins | ordered shape |
| T3 | scale-normalized T1/T2 (divide gaps by per-trace median; handle zeros explicitly), no absolute duration | does shape add beyond speed? |
| X1 | controlled transport/client resource covariates (separate audit model) | nuisance predictability |
| X2 | T0+T1+T2+permitted covariates | conditional incremental value |

B2 true token gaps and B0 chunk gaps use distinct feature namespaces. Per-token and per-chunk values never combined as identical features. For p95 etc flag low sample sizes; minimum e.g. 32 gaps for ordered shape and 64 for optional spectral estimates, justified via pilot. Preserve sequence length/mask as eligibility rather than assume it is signal; run fixed-length prefix and full-trace analyses separately. Autocorrelation over event index is not a physical frequency. For spectral work, use methods appropriate for irregular sampling or analyze explicitly binned event counts with known time grid; report resolution. Do not interpret apparent periodicity as cognitive oscillation. Optional catch22 only after assumptions and short-sequence tests. No text embeddings, token IDs, prompt ID, hash, class metadata, time-of-day, request IDs, network endpoint, status/error strings, event type names unique to adapters, or path strings in primary features. Bytes/count and timing+length variants are separately labeled. Use within-length matching and shuffle/control comparisons. Distinguish absolute and shape normalized performance.

Models: majority/prior, regularized multinomial logistic regression, random forest or gradient boosting (locked seeded settings), then optional 1D temporal CNN on masked ordered gaps. Start with modest tabular baselines. A joint config classifier is comparison only; factorized heads predict model and stack separately with calibrated probabilities. Optional shared encoder/multi-task training only if it improves predeclared held-out results; compare to independent heads. Hard compatibility mask may improve predictions but is side information, report constrained and unconstrained separately. Never present joint tuple exact-match as evidence of independent factor inference. For unseen factor levels, use separate open-set detection (distance or max calibrated probability threshold learned on validation pseudo-unknown classes) and report abstention. No confidence guarantee under distribution shift.

Scientific control baselines: shuffle labels within valid exchangeability strata; if permutations cannot preserve design, explicitly decline permutation inference. Shuffle gap order within each trace (preserve marginal distribution), remove absolute speed, jitter/coalesce delays in authorized fixture replay, use identical synthetic traces with different manifest labels to test leakage, test content/length-only covariates, test artificial collection-order confound. Run controlled local known parameter interventions with same model/stack; a change in observed distribution is not proof it identifies the unique source. Test response-quality failures separately.

## 9. Evaluation and statistics

Define estimand, unit and target population per run. Primary default: held-out block performance gain of X2 over P1 and over T0+permitted covariates; secondary T3 shape-only gain. Score separately by target label and boundary, on same test requests. Report balanced accuracy, macro F1, confusion matrix, multiclass cross-entropy and Brier score; report class counts and calibration/reliability plots (bin counts). Joint exact match and per-head metrics; per-domain/worst-group accuracy only for adequately supported groups. Quantify coverage and selective risk for abstention, unknown false acceptance and known false rejection. AUROC optional for open-set ranking; PR-AUC with base rates. Raw confidence is not calibration.

**Split policy** (all partitions fixed before feature training; distinct report IDs):
- Block/date generalization: no request/session/episode/overlapping windows shared across partitions. Keep entire simultaneous workload episode together. Outer leave-block-out or grouped CV for exploration; independent new blocks for final. Same prompt may appear across blocks by design (explicitly known prompts).
- Prompt generalization: hold out whole prompt families/seeds and paraphrase descendants; no tuning on test families. Separately evaluate combined block+prompt shift, ensuring sufficient support; don't mix with known-prompt performance.
- Composition: hold out full selected M×S (or M×S×H) tuples; validate all constituent levels remain in train. When tuple held out, all associated requests withheld even across days. Evaluate each head only on its supported test labels; pooled metric can be misleading if held-out tuples contain one class, so use multiple balanced held-out tuples and class-specific metrics. No joint config label classifier expected to predict unseen joint class. If no feasible disjoint balanced split, mark insufficiency.
- Hardware/day/environment: held-out physical host/day/load/cache levels as predeclared. Unseen host with known hardware class only if independent devices per class exist. Holdout model identities are unknown classes, not in-class prediction targets.

Split intersection tests use exact request/group/config/prompt lineage hashes; separate leakage audits per split type. Nested tuning grouped inside training only. Never reuse a frozen confirmation holdout to select features, weights, prompts, threshold or experiment. If iterative access happens, invalidate confirmatory status and obtain new independent data. Keep train/validation/test manifest hashes; record data exclusions before examining outcomes.

Uncertainty: report paired difference in log loss and balanced accuracy on identical eligible observations; bootstrap independent blocks/sessions at highest relevant replication level (resample groups, not overlapping chunks), and stratify if defensible. If few independent groups, report per-group estimates, ranges and instability; do not fabricate narrow CIs from four blocks. Increase independent blocks for confirmation; pilot four blocks is for engineering and exploratory estimation only. For inferential comparisons use prespecified valid blocked randomization/permutation or mixed effects regression (e.g. log duration ~ M*S + load + length + selected interactions + random intercepts for prompt/block, with appropriate split-plot and dependence structures). Model residuals, heteroskedasticity, censoring and missingness; small clusters may make asymptotic p-values unreliable. Declare primary endpoints, multiplicity (e.g. Holm for predeclared secondary hypotheses), and stopping rules. Use simulation-based power/interval precision with conservative between-block variance rather than token/window counts. No multiple-comparison p-hacking. Timeouts and noncompliance are outcomes; report attempt denominators, status by cell, censoring, and matched eligible subset analyses. Avoid treating failure/adapter errors as fingerprint features.

**Proposed gates; adjust using exploratory data only, then freeze:**
- G0 instrumentation: fake clock exact expected deltas; real replay error distribution documented against sender clock or a common monotonic clock; no negative elapsed, no silently lost events, no schema failures, no confusion between events/tokens. At least 99% complete valid records for planned completed fixture attempts; live failures separately reported. Measure observer overhead and set threshold before pilot (e.g. median added latency <5% in controlled local replay; report limits rather than extrapolate).
- G1 feasibility: complete blocked protocol with each valid cell present, timing features available for >=90% of successful requests, all failures documented, baseline/leakage tests clean. Thresholds engineering targets, not outcome manipulation. If fail, repair instrumentation before advancing.
- G2 existence of incremental information: independent confirmation with predeclared practically meaningful gain, e.g. >0.05 bits/request vs prior/length-only and interval excluding zero; use paired grouped inference and enough independent blocks. Threshold provisional; if inconclusive, report inconclusive rather than pass. H2 requires improvement beyond T0; if H1 passes H2 fails, report speed-driven signal.
- G3 composition: held-out tuple tests improve over prior/length baseline and predefined margin for per-factor balanced accuracy; default candidate margin +0.10 absolute with uncertainty, freeze after pilot. Require support and compare to known tuple performance. If fails, scope claim to known configurations and characterize confounds.
- G4 independent replication: fresh run, preferably another host/experimenter; frozen code, model/config manifests; disclose any deviation. Only after this consider scaled experiments. No universal claims even if gates pass.

## 10. Benchmark Architect (the reusable meta-evaluation system)

The architect is not an autonomous scientist. It produces a **typed proposal**, then a deterministic compiler and feasibility validator enforce what can actually run. Natural language is untrusted. User selects a target, budget and authorized environments. The LLM may suggest hypotheses, confounds, task designs and templates, but cannot fabricate citations, edit labels, override budgets, execute code, or access sealed test labels. Independent critic may be another model or human; not a proof of validity. Each issue has severity, evidence, remedy and disposition; unresolved blocking issues prevent execution. Require source URLs for literature claims and mark `unverified` if unavailable. User approval applies to exact protocol hash, not any future version.

Protocol fields (Pydantic, JSON Schema exported):

```
protocol_id, schema_version, parent_hash, research_question,
construct, hypothesis[] {id, null, alternative, measurable_prediction,
    falsification_rule, primary_endpoint_id},
observation_boundary, population, sampling_unit, cluster_unit,
factors[] {id, role: target|intervention|nuisance|block, levels,
    compatibility_constraints},
workload_templates[] {registry_id, version, seed_range, parameters, oracle_id},
design {method, random_seed, blocks, repeats, primary_crossings,
    selected_interactions, candidate_count, coverage_goal},
splits {policy, group_keys, heldout_tuples, heldout_prompt_families,
    validation, confirmation_seal},
metrics[] {id, unit, direction, baseline, feature_allowlist,
    estimand, practical_margin, uncertainty_method},
confounds[] {description, control, residual_risk},
missingness_policy, failure_policy, multiplicity_policy, stopping_rule,
budget {local_only, max_requests, max_tokens, max_wall_seconds,
    max_concurrency, max_retry, paid_cap, auxiliary_reserve},
privacy {allowed_hosts, content_retention, human_data_allowed},
sources[] {title, url, claim, verification_status},
review {issues, decision, approval_hash}, artifact_version
```

Use enums and registry identifiers, not free-form execution expressions. Constraint DSL limited to whitelisted logical relations on typed factor levels (e.g. `requires`, `excludes`, `allowed_tuple`); never eval(). Unknown factor levels/adapter capabilities block. Budget estimate uses dry-run candidate expansion, actual measured tokenization or conservative bounds, auxiliary requests and overhead; reject unbounded paid prompts/hidden charges. Lock configuration and split before run. Compiler produces ordered manifest rows with seed, expected labels, block, split, adapter, max resource bounds. Validator checks:

1. measurable construct, distinct null/alternative, objective labels/scoring, explicit prediction and falsifier; avoid equating correlation and causality;
2. compatibility, target levels crossed and estimable, no deterministic confounds; design matrix rank and coverage computed;
3. sufficient replication/group support for requested analyses, no invalid split or overlapping groups; holdout sealed;
4. exact planned request count, per-request upper bounds, runtime feasibility estimates from pilot, hard caps;
5. trace boundary and feature compatibility, no unsupported sensor claims, deterministic fixture verification;
6. authorization/privacy, no identity surveillance, no unauthorized services, no unreviewed human data;
7. provenance, baseline/metrics/uncertainty, complete stopping and missingness rules, reviewer approval.

Output statuses: `draft`, `invalid`, `needs_evidence`, `ready_for_review`, `approved`, `running`, `paused`, `stopped`, `complete`, `inconclusive`. `not_identifiable` is a valid scientific design result. Add a plain-language report explaining which constraints could not be satisfied and alternatives. Permit a human to author exact protocols directly with no LLM dependency. Test the architect itself against a gold suite of deliberately flawed proposals (confounded, impossible combinations, false labels, token vs chunk, over-budget, leaking test, underspecified scorer). Measure detection recall and false acceptance per blocker; manually verify generated experiments, not eloquence.

Example research request: 'Does ordered timing reveal which serving stack generated a response beyond average speed, when the same model weights are used and prompt families change?' Compiler maps to H2, target=stack, fixed artifact or crossed models, timing-only T0 vs T0+T2, independent held-out block/family, local-only budget. Critic detects wrapper versus engine ambiguity and requires exact artifact checks. If only one available stack, return invalid and propose within-stack load discrimination as a *different* hypothesis, not a silent substitute.

Adaptive allocation (after Phase 2): define candidate experiments within valid design, posterior/predictive model and decision utility. For hypothesis label H, expected information gain `E_y[ KL(p(H|D,e,y)||p(H|D)) ]`; expected predictive entropy reduction or D-optimality can be surrogate with explicit assumption. For a classifier use uncertainty/expected validation loss reduction under an empirically calibrated model, not raw confidence. Allocate minimum coverage/replication first; batch proposals with cost and uncertainty, account for fixed switching costs; prioritize marginal gain under budget, not unbounded ratio. Compare adaptive policy to equal allocation and random valid selection at equal cost on independent simulated fixtures and real held-out experiments. Reward is decision-relevant accuracy/precision per cost, not more questions. Stop at max budget, predeclared precision or futility; no peeking at confirmation. Adaptive runs exploratory; final confirm on new locked sample.

## 11. Implementation details and acceptance tests

**Adapter interface:** `capabilities() -> Capabilities`; `prepare(config) -> PreparedRun`; `stream(request) -> AsyncIterator[ObservedEvent]`; `final_stats() -> ServerStats|None`; `close()`. Adapter maps native events to canonical enum, preserving B tier and exact count semantics. Runner timestamps at read/parse boundary, records sequence, deadline, cancellation. Network whitelist local loopback default. Use a background bounded writer with explicit overflow error; no silent dropping. No retries on successful response; new attempt ID on transient failure, bounded policy. Resume from manifest by completed request ID, never mutate raw data. Idempotent writes and crash recovery tested. Read config only from registered local manifests; never pass user prompt to shell or tool executor.

**CLI proposal** (commands not yet implemented):

```
uv sync --locked
uv run pytest
uv run chronotrace validate configs/smoke.yaml
uv run chronotrace plan configs/smoke.yaml --dry-run
uv run chronotrace run configs/smoke.yaml --adapter fake
uv run chronotrace audit data/runs/<run-id>
uv run chronotrace analyze data/runs/<run-id> --split block
uv run chronotrace report data/runs/<run-id>
uv run chronotrace propose --question '... ' --budget-tokens 500000 --local-only
```

Use JSON output for automation, readable summary for terminal, nonzero exit on invalid or incomplete when appropriate. Run ID from UUID plus config hash; seed all random sources; store dependency versions. Avoid OS-specific path assumptions; document PowerShell/WSL and POSIX variants. No credentials in CLI logs. Store schemas alongside output for migration.

**Tests:**
- fake deterministic constant gap, alternating gap, burst, jitter, chunk aggregation, metadata-only chunks, zero-gap, one-event stream, timeout/retry/cancel, malformed stream, disconnect, out-of-order and duplicate event; known oracle timing from virtual clock, real loopback smoke tolerances measured not hard-coded to wall clock;
- actual local streaming contract with opt-in integration test, no remote calls default; server aggregate/token counts vs chunk counts; synthetic timestamp replay with clock offset; writer backpressure/corrupt manifest/resume;
- factorial cardinalities exactly 192 and 768 planned attempts; infeasible config excluded; coverage and rank checks; held-out combinations and prompt descendants disjoint; grouped folds; cluster-aware report flags insufficient blocks;
- leakage canary: randomly assigned labels and planted ID/path/provider text must not reach features; deliberately confounded design flagged; identical timing and distinct labels yields no systematic signal over repeated synthetic seeds; positive control separable known synthetic process; speed-only control T0 succeeds but shape-only not expected; same marginals distinct order fixture T2 may help; validate classifiers against known synthetic ground truth only;
- metric tests including single-class, all-fail, empty eligible, missing labels, no unknown samples, zero-length stream, ties, NaN, class imbalance, loss clipping, bootstrap too few groups. No fake numeric output when undefined;
- deterministic protocol compiler, malformed/unsupported template rejects, hard resource cap includes in-flight/warmup/retries, paid disabled, cancellation/resume; prompt-injection payload cannot execute commands; no external network in CI; privacy deletion and log redaction;
- report integrity: protocol/code/data/split hash, synthetic vs real watermark, exact observation boundary, attempts/success/fail/coverage, baselines and confidence limitations. Fixture reports reproducible modulo run ID/wall clock; compare normalized content. Train and test lineage checks mandatory.

**Deliverables by milestone:**
M0: repository, schemas, fake adapter, protocol validator and CLI smoke; README, tests and example synthetic report. M1: local adapter(s), timing QA report and manifest; actual Phase 0 only with permission. M2: one-stack pilot and grouped baseline report; freeze Phase 2 protocol based on pilot. M3: crossed pilot, held-out test suite and confound/ablation report, decision memo. M4: independent replication and composition study only if gates; publish data card/model card with limitations and release only approved non-sensitive artifacts. M5: structured Architect, critic evaluation, UI with factor matrix, coverage map, trace overlay, budget, confusion matrix and uncertainty, all derived from real run output; no demo masquerading as data. M6: optional adaptive optimization/human-AI research subject to separate approval and review.

## 12. Reporting and decisions

Each report answers: what was manipulated? what was actually measured? which ground truth is known? what is the target population? how many distinct artifacts, stacks, hosts, blocks, prompt families, episodes, attempts and valid observations? what is the baseline? what is the effect and uncertainty? which confounds remain? what did not work? what is the next falsifying experiment? what did it cost? Include raw failure denominators and data access rules. No marketing claims of unique fingerprints; no 'AI can identify any model' claim. Results from closed APIs only indicate observed approved service condition unless actual component ground truth is documented. No hidden hardware inference in MVP. Timing alone cannot establish internal causal mechanisms or model reasoning. If predictive benefit is limited to rate, pivot to performance characterization; if shape helps but OOD fails, characterize known-stack monitoring; if composition succeeds under tested shifts, pursue independent replication. Publish null results, code and protocol if approved.

**Open questions to resolve empirically:** stability across day and thermal drift; how much transport buffering destroys temporal information; whether model identity signal survives matching size/tokenization/rate; whether wrapper differences remain after controlling adapter event framing; whether hardware class separable from unique physical host; whether unknown factor levels can be rejected; whether joint interactions are more informative than independent components; whether adaptive allocation beats simple balanced sampling. These are not gaps to fill by speculation. They define experiments.

## 13. Source registry (verified in targeted web review, 7 Dec 2026)

[1] Alhazbi, S. et al. (2025), *LLMs Have Rhythm: Fingerprinting Large Language Models Using Inter-Token Times and Network Traffic Analysis*. IEEE OJCOMS, https://doi.org/10.1109/OJCOMS.2025.3577016 ; full preprint https://arxiv.org/html/2502.20589 . Directly inspected HTML.

[2] Wimbauer, A. et al. (2026), *Fingerprinting Inference Systems of Large Language Models*. arXiv preprint, https://arxiv.org/html/2605.29979 . Directly inspected HTML including limitations. Distinct output-based method.

[3] Kwon, W. et al. (2023), *Efficient Memory Management for Large Language Model Serving with PagedAttention*, https://arxiv.org/abs/2309.06180 .

[4] Agrawal, A. et al. (2024), *Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve*, USENIX OSDI, https://www.usenix.org/conference/osdi24/presentation/agrawal .

[5] MLCommons, *MLPerf Inference: Datacenter*, https://mlcommons.org/benchmarks/inference-datacenter/ .

[6] vLLM, *Benchmark CLI*, https://docs.vllm.ai/en/latest/benchmarking/cli/ ; verify pinned version definitions at implementation.

[7] Ollama, *API documentation*, https://github.com/ollama/ollama/blob/main/docs/api.md ; https://docs.ollama.com/api . Verify version.

[8] OpenTelemetry, *GenAI semantic conventions*, https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/gen-ai/gen-ai-metrics.md .

[9] NIST, *Automated Combinatorial Testing for Software*, https://csrc.nist.gov/projects/automated-combinatorial-testing-for-software/faqs .

[10] NIST/SEMATECH, *Choosing an experimental design*, https://www.itl.nist.gov/div898/handbook/pri/section3/pri3.htm .

[11] Koh, P. W. et al. (2021), *WILDS: A Benchmark of in-the-Wild Distribution Shifts*, ICML, https://proceedings.mlr.press/v139/koh21a.html .

[12] scikit-learn, *Cross-validation: evaluating estimator performance*, https://scikit-learn.org/stable/modules/cross_validation.html ; GroupKFold docs https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GroupKFold.html .

[13] Lubba, C. H. et al. (2019), *catch22: CAnonical Time-series CHaracteristics*, https://doi.org/10.1007/s10618-019-00647-x .

[14] Killourhy, K. S. and Maxion, R. A. (2009), *Keystroke Dynamics Benchmark Data Set*, https://www.cs.cmu.edu/~keystroke/ .

[15] *AutoBencher: Towards Declarative Benchmark Construction*, ICLR 2025, https://proceedings.iclr.cc/paper_files/paper/2025/hash/eb216114f3eaad22506fd1bc7bbff0ca-Abstract-Conference.html .

[16] *BenchAgents: Automated Benchmark Creation with Agent Interaction*, https://mlanthology.org/iclrw/2025/butt2025iclrw-benchagents/ .

[17] UK AI Security Institute / Meridian Labs, *Inspect AI*, https://inspect.aisi.org.uk/ . Optional task/scorer adapter, not replacement for raw timing instrumentation.

[18] Rainforth, T., Foster, A., Ivanova, D. R., Bickford Smith, F. (2024), *Modern Bayesian Experimental Design*, Statistical Science, https://ora.ox.ac.uk/objects/uuid%3A83680674-e825-4818-9375-77246727482a .

[19] Dwork, C. et al. (2015), *Generalization in Adaptive Data Analysis and Holdout Reuse*, NeurIPS, https://proceedings.neurips.cc/paper/2015/hash/bad5f33780c42f2588878a9d07405083-Abstract.html .

[20] *TimeBench: A Comprehensive Evaluation of Temporal Reasoning Abilities in Large Language Models*, ACL 2024, https://aclanthology.org/2024.acl-long.66/ .

[21] *LiveBench: A Challenging, Contamination-Limited LLM Benchmark*, ICLR 2025, https://proceedings.iclr.cc/paper_files/paper/2025/hash/e4a46394ba5378b3f9a186a5b4c650d1-Abstract-Conference.html .

[22] Weiss et al. (2024), *What Was Your Prompt? A Remote Keylogging Attack on AI Assistants*, USENIX Security, https://www.usenix.org/conference/usenixsecurity24/presentation/weiss . Privacy motivation only.

[23] *Reproducible LLM Inference Benchmarking: A Sequential Isolation Protocol for Regression Testing* (2026 preprint), https://arxiv.org/abs/2610.09778 .

Review scope: direct HTML inspection for [1,2], abstracts/official documentation and search records for the other sources. No full systematic search, code replication or experimental run was performed. Claude should verify exact API behavior against pinned versions and expand literature review before publication. This document does not claim to have implemented or tested ChronoTrace.
