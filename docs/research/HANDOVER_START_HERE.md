# Start here

Copy `CLAUDE.md` and `RESEARCH_AND_BUILD.md` into the ChronoTrace repository (merge with existing instructions, do not overwrite blindly). Then provide Claude Code this prompt:

> Read CLAUDE.md and RESEARCH_AND_BUILD.md fully. Inspect the existing repository and compare it to the proposed design. Produce a short gap analysis, architecture decisions, and a phased implementation checklist. Then implement milestone M0 only, offline, with deterministic synthetic fixtures, schema validation, budget enforcement, split/leakage audits and tests. Do not launch paid jobs or real data collection. Run tests and the synthetic smoke pipeline, report exact commands/results and outstanding blockers. Preserve all existing work and identify any departures from the research specification. Once M0 passes, propose the concrete local Phase 0 protocol for approval. Do not claim scientific validation from synthetic tests.

The detailed document includes the scientific literature, instrumentation contract, pilot design, data schema, training/evaluation, meta-benchmark architect, engineering tests, cost estimates and decision gates. It is a build specification; no executable repository or experimental data is included.
