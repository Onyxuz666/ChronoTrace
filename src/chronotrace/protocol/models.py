"""Typed experiment protocol (spec section 10).

The protocol is data only: enums and registry identifiers, never executable
expressions. Constraint relations are a closed whitelist evaluated by
``chronotrace.design.factorial`` without ``eval``.
"""

from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from chronotrace import SCHEMA_VERSION
from chronotrace.hashing import sha256_obj

IDENT = r"^[a-z][a-z0-9_]{0,47}$"
LEVEL = r"^[A-Za-z0-9][A-Za-z0-9_.:\-]{0,63}$"


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=False)


class FactorRole(str, Enum):
    target = "target"
    intervention = "intervention"
    nuisance = "nuisance"
    block = "block"


class ObservationBoundary(str, Enum):
    client_event = "client_event"  # B0
    server_aggregate = "server_aggregate"  # B1
    server_event = "server_event"  # B2


class AdapterId(str, Enum):
    fake = "fake"
    ollama = "ollama"  # declared so the validator can refuse it explicitly in M0


class GapUnit(str, Enum):
    chunk = "chunk"  # client-observed stream events (ICG)
    token = "token"  # requires B2 instrumentation


class FeatureSet(str, Enum):
    P0 = "P0"
    P1 = "P1"
    T0 = "T0"
    T1 = "T1"
    T2 = "T2"
    T3 = "T3"
    X2 = "X2"


class ProtocolStatus(str, Enum):
    draft = "draft"
    invalid = "invalid"
    not_identifiable = "not_identifiable"
    needs_evidence = "needs_evidence"
    ready_for_review = "ready_for_review"
    approved = "approved"
    running = "running"
    paused = "paused"
    stopped = "stopped"
    complete = "complete"
    inconclusive = "inconclusive"


class Hypothesis(Strict):
    id: str = Field(pattern=IDENT)
    null: str = Field(min_length=10)
    alternative: str = Field(min_length=10)
    measurable_prediction: str = Field(min_length=10)
    falsification_rule: str = Field(min_length=10)
    primary_endpoint_id: str = Field(pattern=IDENT)


class Factor(Strict):
    id: str = Field(pattern=IDENT)
    role: FactorRole
    levels: list[str] = Field(min_length=1)

    @field_validator("levels")
    @classmethod
    def _levels(cls, v: list[str]) -> list[str]:
        import re

        for level in v:
            if not re.match(LEVEL, level):
                raise ValueError(f"invalid level identifier {level!r}")
        if len(set(v)) != len(v):
            raise ValueError("factor levels must be unique")
        return v


class Constraint(Strict):
    """Whitelisted relation on typed factor levels.

    * ``excludes``: the assignments in ``when`` may not all co-occur.
    * ``requires``: if all assignments in ``when`` hold, each factor in
      ``require`` must take one of the listed levels.
    * ``allowed_tuple``: over ``factors``, only the listed ``tuples`` are valid.
    """

    kind: Literal["excludes", "requires", "allowed_tuple"]
    when: dict[str, str] = Field(default_factory=dict)
    require: dict[str, list[str]] = Field(default_factory=dict)
    factors: list[str] = Field(default_factory=list)
    tuples: list[list[str]] = Field(default_factory=list)

    @model_validator(mode="after")
    def _shape(self) -> Constraint:
        if self.kind == "excludes" and len(self.when) < 2:
            raise ValueError("excludes needs >=2 assignments in 'when'")
        if self.kind == "requires" and (not self.when or not self.require):
            raise ValueError("requires needs non-empty 'when' and 'require'")
        if self.kind == "allowed_tuple":
            if len(self.factors) < 2 or not self.tuples:
                raise ValueError("allowed_tuple needs >=2 factors and >=1 tuple")
            if any(len(t) != len(self.factors) for t in self.tuples):
                raise ValueError("allowed_tuple tuple arity must match factors")
        return self


class WorkloadTemplate(Strict):
    registry_id: Literal["synthetic_fixed_copy"]
    version: str = "1"
    length_bins: list[int] = Field(min_length=1, description="nominal input tokens per bin")
    prompts_per_bin: int = Field(ge=1, le=64)
    max_output_tokens: int = Field(ge=1, le=4096)
    template_overhead_tokens: int = Field(default=32, ge=0)
    cache_bust_nonce: bool = Field(
        default=True,
        description="prefix each attempt's prompt with a unique nonce so a serving stack's "
        "prefix cache cannot be reused across attempts (cache state remains unverified)",
    )

    @field_validator("length_bins")
    @classmethod
    def _bins(cls, v: list[int]) -> list[int]:
        if any(b <= 0 for b in v) or len(set(v)) != len(v):
            raise ValueError("length bins must be unique positive integers")
        return v


class Design(Strict):
    method: Literal["full_factorial_blocked"] = "full_factorial_blocked"
    random_seed: int = Field(ge=0)
    blocks: int = Field(ge=1, le=64)
    repeats: int = Field(ge=1, le=64)
    warmup_requests_per_block: int = Field(default=0, ge=0, le=16)
    whole_plot_factor: str | None = Field(
        default=None,
        description="split-plot ordering: within each block, levels of this factor are visited "
        "in a seeded random order as contiguous sub-blocks, each preceded by its own warm-ups "
        "(use for factors that are expensive to switch, e.g. loading a model)",
    )


class Splits(Strict):
    policy: Literal["leave_block_out", "heldout_prompt_family", "heldout_tuple"]
    heldout_blocks: list[int] = Field(default_factory=list)
    heldout_prompt_families: list[str] = Field(default_factory=list)
    heldout_tuples: list[dict[str, str]] = Field(default_factory=list)
    confirmation_blocks: list[int] = Field(
        default_factory=list, description="sealed; never read by exploratory analysis"
    )


class Metric(Strict):
    id: str = Field(pattern=IDENT)
    target_factor: str = Field(pattern=IDENT)
    gap_unit: GapUnit = GapUnit.chunk
    feature_sets: list[FeatureSet] = Field(min_length=1)
    baseline: FeatureSet = FeatureSet.P0
    practical_margin_bits: float = Field(default=0.05, ge=0)
    uncertainty_method: Literal["group_bootstrap"] = "group_bootstrap"


class Confound(Strict):
    description: str
    control: str
    residual_risk: str


class Budget(Strict):
    local_only: bool = True
    max_requests: int = Field(ge=1)
    max_tokens: int = Field(ge=1)
    max_wall_seconds: float = Field(gt=0)
    max_concurrency: int = Field(default=1, ge=1)
    max_retry: int = Field(default=1, ge=0, le=5)
    paid_cap_usd: float = Field(default=0.0, ge=0)
    auxiliary_reserve_tokens: int = Field(default=0, ge=0)
    assumed_seconds_per_request: float = Field(
        default=10.0, gt=0, description="planning assumption until pilot measures p50/p95"
    )


class Privacy(Strict):
    allowed_hosts: list[str] = Field(default_factory=lambda: ["127.0.0.1", "localhost", "::1"])
    content_retention: Literal["none", "hash"] = "none"
    human_data_allowed: bool = False


class Source(Strict):
    title: str
    url: str | None = None
    claim: str
    verification_status: Literal["verified", "unverified"] = "unverified"


class FakeAdapterOptions(Strict):
    """Synthetic process parameters. ``factor_signal`` plants a known effect of
    target factors on timing (positive control); ``null`` makes every
    configuration share the same process (negative control)."""

    scenario: Literal["factor_signal", "null"] = "factor_signal"
    base_gap_ms: float = Field(default=20.0, gt=0)
    effect_size: float = Field(default=0.15, ge=0)
    jitter_frac: float = Field(default=0.25, ge=0)
    chunk_tokens_max: int = Field(default=2, ge=1, le=16)
    fault_rate: float = Field(default=0.0, ge=0, le=1)


SHA256_HEX = r"^[0-9a-f]{64}$"


class OllamaModel(Strict):
    tag: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.:/\-]{0,127}$")
    digest: str | None = Field(
        default=None, pattern=SHA256_HEX, description="pinned from /api/tags by `chronotrace pin`"
    )


class OllamaOptions(Strict):
    base_url: str = "http://127.0.0.1:11434"
    model_factor: str = Field(pattern=IDENT, description="factor whose levels are model artifacts")
    models: dict[str, OllamaModel] = Field(min_length=1, description="factor level -> artifact")
    temperature: float = Field(default=0.0, ge=0, le=2)
    seed: int = Field(default=0, ge=0)
    num_ctx: int = Field(default=2048, ge=256, le=131072)
    keep_alive: str = Field(default="10m", pattern=r"^-?[0-9]+[smh]?$")
    connect_timeout_s: float = Field(default=10.0, gt=0)
    read_timeout_s: float = Field(
        default=60.0, gt=0, description="max silence between stream bytes before timeout"
    )
    load_flag_ms: float = Field(
        default=50.0, ge=0, description="load_duration above this flags model_load_in_request"
    )
    require_full_gpu: bool = Field(
        default=True,
        description="declared condition: model weights fully in GPU memory (checked via /api/ps "
        "after every request); violations are flagged gpu_residency_violation and excluded",
    )


class Execution(Strict):
    adapter: AdapterId = AdapterId.fake
    observation_boundary: ObservationBoundary = ObservationBoundary.client_event
    request_timeout_s: float = Field(default=60.0, gt=0)
    max_events_per_attempt: int = Field(default=100_000, ge=8)
    fake: FakeAdapterOptions = Field(default_factory=FakeAdapterOptions)
    ollama: OllamaOptions | None = None


class Review(Strict):
    decision: Literal["pending", "approved", "rejected"] = "pending"
    approval_hash: str | None = None
    issues: list[str] = Field(default_factory=list)


import warnings  # noqa: E402

# The spec names a field ``construct``, which shadows pydantic's deprecated
# ``BaseModel.construct`` classmethod (use ``model_construct`` instead).
warnings.filterwarnings("ignore", message='Field name "construct"', category=UserWarning)


class Protocol(Strict):
    protocol_id: str = Field(pattern=IDENT)
    schema_version: str = SCHEMA_VERSION
    parent_hash: str | None = None
    artifact_version: str = "0"
    research_question: str = Field(min_length=10)
    construct: str = Field(min_length=3)
    hypotheses: list[Hypothesis] = Field(min_length=1)
    population: str
    sampling_unit: Literal["request", "episode"] = "request"
    cluster_unit: Literal["block", "session", "prompt_family"] = "block"
    factors: list[Factor] = Field(min_length=1)
    constraints: list[Constraint] = Field(default_factory=list)
    workload: WorkloadTemplate
    design: Design
    splits: Splits
    metrics: list[Metric] = Field(min_length=1)
    confounds: list[Confound] = Field(default_factory=list)
    missingness_policy: str = "complete-case per feature set; coverage reported by class"
    failure_policy: str = "failures are outcomes; reported with denominators, never features"
    multiplicity_policy: str = "Holm over predeclared secondary hypotheses"
    stopping_rule: str = "stop on budget, cancel, or repeated adapter failure"
    budget: Budget
    privacy: Privacy = Field(default_factory=Privacy)
    sources: list[Source] = Field(default_factory=list)
    execution: Execution = Field(default_factory=Execution)
    review: Review = Field(default_factory=Review)

    def content_hash(self) -> str:
        """Hash of everything except the review block; approval binds to this."""
        data = self.model_dump(mode="json", exclude={"review"})
        return sha256_obj(data)

    def factor(self, fid: str) -> Factor | None:
        return next((f for f in self.factors if f.id == fid), None)

    def prompt_families(self) -> list[str]:
        return [
            f"len{b}-p{i}" for b in self.workload.length_bins for i in range(self.workload.prompts_per_bin)
        ]
