"""Deterministic protocol validator (spec section 10, checks 1-7).

Natural-language fields are never interpreted as instructions. Every check is a
pure function of the typed protocol.
"""

from __future__ import annotations

import ipaddress
from dataclasses import asdict, dataclass

from pydantic import ValidationError

from chronotrace.design.factorial import check_identifiability, enumerate_cells
from chronotrace.design.split import audit_isolation, make_assigner
from chronotrace.protocol import budget as budget_mod
from chronotrace.protocol.models import (
    AdapterId,
    FactorRole,
    FeatureSet,
    GapUnit,
    ObservationBoundary,
    Protocol,
    ProtocolStatus,
)

# Adapters implemented in this milestone and the boundaries they can observe.
IMPLEMENTED_ADAPTERS = {
    AdapterId.fake: {ObservationBoundary.client_event},
    # B0 client events are the timing record; B1 aggregates are captured alongside.
    AdapterId.ollama: {ObservationBoundary.client_event},
}
TIMING_SETS = {FeatureSet.T0, FeatureSet.T1, FeatureSet.T2, FeatureSet.T3, FeatureSet.X2}

SEVERITY_ORDER = ["blocker", "not_identifiable", "needs_evidence", "warning"]


@dataclass
class Issue:
    code: str
    severity: str  # blocker | not_identifiable | needs_evidence | warning
    message: str
    remedy: str = ""


@dataclass
class ValidationResult:
    status: ProtocolStatus
    protocol_hash: str | None
    issues: list[Issue]
    budget: dict | None = None

    @property
    def ok(self) -> bool:
        return self.status in (ProtocolStatus.ready_for_review, ProtocolStatus.approved)

    def to_json(self) -> dict:
        return {
            "status": self.status.value,
            "protocol_hash": self.protocol_hash,
            "issues": [asdict(i) for i in self.issues],
            "budget": self.budget,
        }


def _is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def validate_data(data: dict) -> ValidationResult:
    """Validate raw (untrusted) protocol data, including schema errors."""
    try:
        p = Protocol.model_validate(data)
    except ValidationError as e:
        issues = [
            Issue("schema", "blocker", f"{'.'.join(map(str, err['loc']))}: {err['msg']}")
            for err in e.errors()
        ]
        return ValidationResult(ProtocolStatus.invalid, None, issues)
    return validate(p)


def validate(p: Protocol) -> ValidationResult:  # noqa: C901 - flat list of checks
    issues: list[Issue] = []
    add = lambda *a: issues.append(Issue(*a))  # noqa: E731

    factor_ids = [f.id for f in p.factors]
    metric_ids = {m.id for m in p.metrics}

    # 1. construct / hypotheses ---------------------------------------------------
    for h in p.hypotheses:
        if h.null.strip().lower() == h.alternative.strip().lower():
            add(
                "hypothesis_not_distinct",
                "blocker",
                f"{h.id}: null and alternative are identical",
                "State a falsifiable alternative distinct from the null.",
            )
        if h.primary_endpoint_id not in metric_ids:
            add(
                "endpoint_unknown",
                "blocker",
                f"{h.id}: primary endpoint {h.primary_endpoint_id!r} is not a declared metric",
            )
    if len(set(factor_ids)) != len(factor_ids):
        add("factor_duplicate", "blocker", "factor ids must be unique")
    if len({m.id for m in p.metrics}) != len(p.metrics):
        add("metric_duplicate", "blocker", "metric ids must be unique")
    if len([f for f in p.factors if f.role == FactorRole.block]) > 0:
        add(
            "block_factor_unsupported",
            "blocker",
            "blocks are declared via design.blocks in M0, not as a factor",
        )

    # 2. compatibility / estimability ---------------------------------------------
    levels = {f.id: set(f.levels) for f in p.factors}
    for i, c in enumerate(p.constraints):
        refs = dict(c.when)
        refs.update({k: v for k, vs in c.require.items() for v in vs})
        for k, v in refs.items():
            if k not in levels or v not in levels[k]:
                add(
                    "constraint_unknown_level",
                    "blocker",
                    f"constraint[{i}] references unknown factor/level {k}={v}",
                )
        for t in c.tuples:
            for k, v in zip(c.factors, t, strict=True):
                if k not in levels or v not in levels[k]:
                    add(
                        "constraint_unknown_level",
                        "blocker",
                        f"constraint[{i}] allowed_tuple references unknown {k}={v}",
                    )
    if any(i.code == "constraint_unknown_level" for i in issues):
        return _finish(p, issues, None)

    targets = [f for f in p.factors if f.role == FactorRole.target]
    if not targets:
        add("no_target", "blocker", "at least one factor must have role=target")
    for m in p.metrics:
        f = p.factor(m.target_factor)
        if f is None:
            add("metric_target_unknown", "blocker", f"{m.id}: unknown target {m.target_factor!r}")
        elif f.role != FactorRole.target:
            add("metric_target_role", "blocker", f"{m.id}: {f.id} is not a target factor")

    cells, _excluded = enumerate_cells(p)
    if not cells:
        add("no_valid_cells", "blocker", "constraints exclude every configuration")
        return _finish(p, issues, None)
    ident = check_identifiability(p, cells)
    for t in ident.constant_targets:
        add(
            "target_constant",
            "not_identifiable",
            f"target {t} takes <2 levels among valid cells; nothing to discriminate",
            "Add a second feasible level or drop the target.",
        )
    for t, miss in ident.missing_target_levels.items():
        add(
            "target_level_infeasible",
            "warning",
            f"target {t} levels {miss} are excluded by constraints and will not be studied",
        )
    target_ids = {t.id for t in targets}
    for a, b in ident.aliased_pairs:
        sev = "not_identifiable" if (a in target_ids or b in target_ids) else "warning"
        add(
            "aliased_factors",
            sev,
            f"{a} and {b} are perfectly confounded in the valid design",
            "Cross the factors (add the missing combinations) or report a joint label only.",
        )
    if not ident.full_rank and not ident.aliased_pairs:
        add(
            "design_rank_deficient",
            "not_identifiable",
            f"main-effects design rank {ident.rank} < {ident.n_params}",
        )

    # 3. replication / splits -------------------------------------------------------
    blocks = range(1, p.design.blocks + 1)
    s = p.splits
    for b in s.heldout_blocks + s.confirmation_blocks:
        if b not in blocks:
            add("split_block_unknown", "blocker", f"split references block {b} not in design")
    if set(s.heldout_blocks) & set(s.confirmation_blocks):
        add("split_overlap", "blocker", "a block is both held-out test and sealed confirmation")
    if s.policy == "leave_block_out" and not s.heldout_blocks:
        add("split_empty", "blocker", "leave_block_out needs heldout_blocks")
    if s.policy == "heldout_prompt_family":
        fams = set(p.prompt_families())
        unknown = [f for f in s.heldout_prompt_families if f not in fams]
        if unknown or not s.heldout_prompt_families:
            add("split_family_unknown", "blocker", f"held-out families invalid/empty: {unknown}")
    if s.policy == "heldout_tuple":
        if not s.heldout_tuples:
            add("split_empty", "blocker", "heldout_tuple needs heldout_tuples")
        for t in s.heldout_tuples:
            if not any(all(c.get(k) == v for k, v in t.items()) for c in cells):
                add("heldout_tuple_infeasible", "blocker", f"held-out tuple {t} is not a valid cell")
    if s.policy != "leave_block_out" and s.heldout_blocks:
        add("split_unused_field", "warning", "heldout_blocks ignored under this policy")
    train_blocks = [b for b in blocks if b not in s.confirmation_blocks]
    if len(train_blocks) < 2:
        add("too_few_blocks", "blocker", "need >=2 non-confirmation blocks for out-of-block evaluation")
    elif len(train_blocks) < 4:
        add(
            "few_blocks",
            "warning",
            f"only {len(train_blocks)} exploratory blocks; "
            "uncertainty will be reported per-group, not as a CI",
        )

    # Split isolation is only meaningful for an identifiable, well-formed design.
    if not any(i.severity in ("blocker", "not_identifiable") for i in issues):
        from chronotrace.design.factorial import build_plan

        audit = audit_isolation(p, build_plan(p, make_assigner(p)))
        for prob in audit["problems"]:
            add("split_isolation", "blocker", prob)

    # 4. budget ---------------------------------------------------------------------
    est = budget_mod.estimate(p)
    b = p.budget
    if est["total_planned_attempts"] > b.max_requests:
        add(
            "over_budget_requests",
            "blocker",
            f"{est['total_planned_attempts']} planned attempts > cap {b.max_requests}",
        )
    if est["nominal_token_upper_bound"] > b.max_tokens:
        add(
            "over_budget_tokens",
            "blocker",
            f"token upper bound {est['nominal_token_upper_bound']} > cap {b.max_tokens}",
        )
    elif est["worst_case_token_upper_bound"] > b.max_tokens:
        add(
            "budget_retry_headroom",
            "warning",
            "worst case with retries exceeds token cap; run may stop early on budget",
        )
    if est["estimated_wall_seconds"] > b.max_wall_seconds:
        add(
            "over_budget_wall",
            "blocker",
            f"estimated {est['estimated_wall_seconds']:.0f}s > cap {b.max_wall_seconds:.0f}s",
        )
    if b.paid_cap_usd > 0:
        add("paid_disabled", "blocker", "paid execution is disabled in this milestone")
    if not b.local_only:
        add("not_local", "blocker", "only local execution is permitted")
    if b.max_concurrency > 1:
        add("concurrency_unsupported", "blocker", "M0 runner is sequential (max_concurrency=1)")

    # 5. boundary / feature compatibility -------------------------------------------
    ex = p.execution
    if ex.adapter not in IMPLEMENTED_ADAPTERS:
        add("adapter_unavailable", "blocker", f"adapter {ex.adapter.value!r} not implemented")
    elif ex.observation_boundary not in IMPLEMENTED_ADAPTERS[ex.adapter]:
        add(
            "boundary_unsupported",
            "blocker",
            f"adapter {ex.adapter.value} cannot observe {ex.observation_boundary.value}",
        )
    for m in p.metrics:
        if m.gap_unit == GapUnit.token and ex.observation_boundary != ObservationBoundary.server_event:
            add(
                "token_vs_chunk",
                "blocker",
                f"{m.id}: token gaps require B2 server_event instrumentation; "
                f"{ex.observation_boundary.value} observes chunks/events only",
                "Use gap_unit=chunk (inter-chunk gaps) or add B2 instrumentation.",
            )
        if m.baseline in TIMING_SETS:
            add("baseline_is_timing", "blocker", f"{m.id}: baseline must be P0 or P1")
        if not (set(m.feature_sets) & TIMING_SETS):
            add("no_timing_features", "blocker", f"{m.id}: no timing feature set requested")

    wpf = p.design.whole_plot_factor
    if wpf is not None:
        f = p.factor(wpf)
        if f is None:
            add("whole_plot_unknown", "blocker", f"design.whole_plot_factor {wpf!r} is not a factor")
    if ex.adapter == AdapterId.ollama:
        _check_ollama(p, add)

    # 6. authorization / privacy ----------------------------------------------------
    for h in p.privacy.allowed_hosts:
        if not _is_loopback(h):
            add(
                "non_loopback_host",
                "blocker",
                f"host {h!r} is not loopback; remote targets need "
                "explicit authorization and are out of scope for M0",
            )
    if p.privacy.human_data_allowed:
        add("human_data", "blocker", "human data requires an ethics/consent protocol (Phase 4)")

    # 7. provenance -----------------------------------------------------------------
    for src in p.sources:
        if not src.url:
            add("source_unverifiable", "needs_evidence", f"source {src.title!r} has no URL")
        elif src.verification_status != "verified":
            add("source_unverified", "warning", f"source {src.title!r} marked unverified")

    return _finish(p, issues, est)


def _check_ollama(p: Protocol, add) -> None:
    o = p.execution.ollama
    if o is None:
        add("ollama_options_missing", "blocker", "execution.ollama is required for adapter=ollama")
        return
    from urllib.parse import urlparse

    host = urlparse(o.base_url).hostname or ""
    if urlparse(o.base_url).scheme not in ("http", "https") or not _is_loopback(host):
        add("non_loopback_host", "blocker", f"ollama base_url {o.base_url!r} is not loopback")
    elif host not in p.privacy.allowed_hosts:
        add("host_not_allowed", "blocker", f"ollama host {host!r} not in privacy.allowed_hosts")
    mf = p.factor(o.model_factor)
    if mf is None:
        add("model_factor_unknown", "blocker", f"model_factor {o.model_factor!r} is not a factor")
        return
    if set(o.models) != set(mf.levels):
        add(
            "model_map_mismatch",
            "blocker",
            f"execution.ollama.models keys {sorted(o.models)} must equal {mf.id} levels {mf.levels}",
        )
    for f in p.factors:
        if f.id != mf.id and len(f.levels) > 1:
            add(
                "factor_unrealizable",
                "blocker",
                f"the ollama adapter can only realize {mf.id}; factor {f.id} has "
                f"{len(f.levels)} levels whose labels would not come from a deployment manifest",
                "Fix the factor at one level, or implement an adapter that realizes it.",
            )
    for level, m in o.models.items():
        if m.digest is None:
            add(
                "model_digest_unpinned",
                "blocker",
                f"model {m.tag!r} (level {level}) has no pinned digest",
                "Run `chronotrace pin <protocol>` against the local Ollama server.",
            )
    tags = [m.tag for m in o.models.values()]
    digests = [m.digest for m in o.models.values() if m.digest]
    if len(set(tags)) < len(tags) or len(set(digests)) < len(digests):
        add(
            "same_artifact_multiple_levels",
            "warning",
            "two levels map to the same artifact: any discrimination between them is spurious "
            "(valid only as a deliberate null control)",
        )
    if len(mf.levels) > 1 and p.design.whole_plot_factor != mf.id:
        add(
            "model_switch_interleaved",
            "warning",
            "models are interleaved within blocks; model loads will contaminate time-to-first-"
            "content (affected attempts are flagged and excluded)",
            f"Set design.whole_plot_factor: {mf.id}",
        )
    if p.design.warmup_requests_per_block == 0:
        add("no_warmup", "warning", "no warm-up requests; first requests include model load")


def _finish(p: Protocol, issues: list[Issue], est: dict | None) -> ValidationResult:
    sevs = {i.severity for i in issues}
    h = p.content_hash()
    if "blocker" in sevs:
        status = ProtocolStatus.invalid
    elif "not_identifiable" in sevs:
        status = ProtocolStatus.not_identifiable
    elif "needs_evidence" in sevs:
        status = ProtocolStatus.needs_evidence
    elif p.review.decision == "approved" and p.review.approval_hash == h:
        status = ProtocolStatus.approved
    else:
        if p.review.decision == "approved":
            issues.append(
                Issue(
                    "approval_stale",
                    "warning",
                    "approval hash does not match this protocol version; re-approve",
                )
            )
        status = ProtocolStatus.ready_for_review
    issues.sort(key=lambda i: SEVERITY_ORDER.index(i.severity))
    return ValidationResult(status, h, issues, est)


def may_execute(p: Protocol, result: ValidationResult) -> tuple[bool, str]:
    """Execution gate. Synthetic fake-adapter runs need a valid protocol; anything
    touching a real system additionally needs human approval of this exact hash."""
    if not result.ok:
        return False, f"protocol status is {result.status.value}"
    if p.execution.adapter == AdapterId.fake:
        return True, "synthetic fake adapter; offline"
    if result.status != ProtocolStatus.approved:
        return False, "non-synthetic execution requires approval of this exact protocol hash"
    return True, "approved"
