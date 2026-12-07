"""Budget estimation (dry run) and runtime hard-cap enforcement."""

from __future__ import annotations

from dataclasses import dataclass, field

from chronotrace.design.factorial import planned_counts
from chronotrace.protocol.models import Protocol


def per_attempt_token_bound(protocol: Protocol) -> int:
    w = protocol.workload
    return max(w.length_bins) + w.template_overhead_tokens + w.max_output_tokens


def estimate(protocol: Protocol) -> dict:
    counts = planned_counts(protocol)
    b = protocol.budget
    per = per_attempt_token_bound(protocol)
    planned = counts["total_planned_attempts"]
    worst_attempts = planned * (1 + b.max_retry)
    nominal_tokens = planned * per + b.auxiliary_reserve_tokens
    worst_tokens = worst_attempts * per + b.auxiliary_reserve_tokens
    wall = planned * b.assumed_seconds_per_request
    return {
        **counts,
        "per_attempt_token_upper_bound": per,
        "nominal_token_upper_bound": nominal_tokens,
        "worst_case_attempts_with_retries": worst_attempts,
        "worst_case_token_upper_bound": worst_tokens,
        "assumed_seconds_per_request": b.assumed_seconds_per_request,
        "estimated_wall_seconds": wall,
        "caps": b.model_dump(mode="json"),
        "paid_spend_usd": 0.0,
        "note": "Upper bounds use max length bin + template overhead + max output per "
        "attempt; local models incur compute, not API charges. Wall time is a "
        "planning assumption until measured.",
    }


class BudgetExceeded(Exception):
    pass


@dataclass
class BudgetGuard:
    """Reserve-before-execute guard. A reservation covers the per-attempt upper
    bound so in-flight work can never push usage past the cap."""

    max_attempts: int
    max_tokens: int
    max_wall_seconds: float
    attempts_used: int = 0
    tokens_used: int = 0
    reserved_tokens: int = 0
    wall_seconds_used: float = 0.0
    events: list[str] = field(default_factory=list)

    @classmethod
    def from_protocol(cls, p: Protocol, prior: dict | None = None) -> BudgetGuard:
        g = cls(
            max_attempts=p.budget.max_requests * (1 + p.budget.max_retry),
            max_tokens=p.budget.max_tokens - p.budget.auxiliary_reserve_tokens,
            max_wall_seconds=p.budget.max_wall_seconds,
        )
        if prior:
            g.attempts_used = prior.get("attempts_used", 0)
            g.tokens_used = prior.get("tokens_used", 0)
            g.wall_seconds_used = prior.get("wall_seconds_used", 0.0)
        return g

    def reserve(self, tokens: int) -> None:
        if self.attempts_used + 1 > self.max_attempts:
            raise BudgetExceeded("attempt cap reached")
        if self.tokens_used + self.reserved_tokens + tokens > self.max_tokens:
            raise BudgetExceeded("token cap would be exceeded by this reservation")
        if self.wall_seconds_used >= self.max_wall_seconds:
            raise BudgetExceeded("wall-clock cap reached")
        self.reserved_tokens += tokens

    def settle(self, reserved: int, actual_tokens: int, wall_seconds: float) -> None:
        self.reserved_tokens -= reserved
        self.attempts_used += 1
        # Never trust an under-report: charge at least what the adapter says, and
        # if it reports nothing, charge the full reservation.
        self.tokens_used += actual_tokens if actual_tokens > 0 else reserved
        self.wall_seconds_used += wall_seconds

    def snapshot(self) -> dict:
        return {
            "attempts_used": self.attempts_used,
            "tokens_used": self.tokens_used,
            "wall_seconds_used": round(self.wall_seconds_used, 6),
            "max_attempts": self.max_attempts,
            "max_tokens": self.max_tokens,
            "max_wall_seconds": self.max_wall_seconds,
        }
