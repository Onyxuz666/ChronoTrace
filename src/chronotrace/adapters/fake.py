"""Synthetic adapters. They generate known timing processes for testing the
instrument and the analysis; their output is never evidence about AI systems."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import numpy as np

from chronotrace.adapters.base import (
    AdapterError,
    AdapterEvent,
    AdapterRequest,
    AttemptStatus,
    Capabilities,
    Clock,
    EventKind,
    ServerStats,
)
from chronotrace.protocol.models import Factor, FactorRole, FakeAdapterOptions

MS = 1_000_000


@dataclass(frozen=True)
class ProcessParams:
    speed: float  # multiplies every gap (absolute-speed signal)
    burst: float  # probability of multi-token chunks (chunk framing / burstiness)
    jitter: float  # lognormal sigma


def process_params(
    cell: dict[str, str], factors: Sequence[Factor], opts: FakeAdapterOptions
) -> ProcessParams:
    """Map factor levels to a known synthetic process.

    Target/intervention factors (sorted by id) get mechanisms by position:
    0 -> speed, 1 -> chunk burstiness (per-token rate unchanged; per-chunk
    gaps become larger and more variable),
    2 -> jitter. Nuisance factors slow everything (e.g. load).
    Under ``scenario='null'`` every configuration is identical.
    """
    speed, burst, jitter = 1.0, 0.3, opts.jitter_frac
    if opts.scenario == "null":
        return ProcessParams(speed, burst, jitter)
    active = sorted(
        (f for f in factors if f.role in (FactorRole.target, FactorRole.intervention)),
        key=lambda f: f.id,
    )
    for pos, f in enumerate(active):
        li = f.levels.index(cell[f.id])
        mech = pos % 3
        if mech == 0:
            speed *= 1.0 + opts.effect_size * li
        elif mech == 1:
            burst = min(0.9, burst + 2 * opts.effect_size * li)
        else:
            jitter *= 1.0 + 2 * opts.effect_size * li
    for f in factors:
        if f.role == FactorRole.nuisance:
            li = f.levels.index(cell[f.id])
            speed *= 1.0 + 0.5 * opts.effect_size * li
    return ProcessParams(speed, burst, jitter)


class FakeStreamAdapter:
    """Deterministic synthetic stream (seeded per attempt)."""

    def __init__(self, factors: Sequence[Factor], opts: FakeAdapterOptions) -> None:
        self.factors = list(factors)
        self.opts = opts
        self._stats: ServerStats | None = None

    def capabilities(self) -> Capabilities:
        return Capabilities(
            name="fake",
            boundaries=("client_event",),
            token_count_per_event=True,  # synthetic ground truth is known exactly
            server_aggregate=True,
            network="none",
        )

    def stream(self, request: AdapterRequest, clock: Clock) -> Iterator[AdapterEvent]:
        rng = np.random.default_rng(request.seed)
        pp = process_params(request.cell, self.factors, self.opts)
        o = self.opts
        fault = None
        if o.fault_rate > 0 and rng.random() < o.fault_rate:
            fault = rng.choice(["timeout", "disconnect", "malformed"])

        # Prefill / time-to-first-content grows with input length.
        prefill_ns = int((30 + 0.05 * request.length_bin) * pp.speed * MS * rng.lognormal(0, 0.05))
        clock.sleep_ns(int(2 * MS))
        yield AdapterEvent(EventKind.headers)
        clock.sleep_ns(prefill_ns)
        yield AdapterEvent(EventKind.metadata, byte_count=0, token_count=0, source_seq=0)

        remaining = request.max_output_tokens
        seq = 1
        produced = 0
        fault_at = int(rng.integers(3, 12)) if fault else -1
        while remaining > 0:
            k = 1
            if rng.random() < pp.burst:
                k = int(rng.integers(2, o.chunk_tokens_max + 1)) if o.chunk_tokens_max > 1 else 1
            k = min(k, remaining)
            gap = sum(o.base_gap_ms * pp.speed * MS * rng.lognormal(0, pp.jitter) for _ in range(k))
            if seq == fault_at:
                if fault == "timeout":
                    clock.sleep_ns(int(120_000 * MS))  # stall beyond any sane deadline
                    yield AdapterEvent(
                        EventKind.content_chunk,
                        byte_count=4 * k,
                        token_count=k,
                        content_channel="answer",
                        source_seq=seq,
                    )
                    return
                if fault == "disconnect":
                    clock.sleep_ns(int(gap))
                    raise AdapterError(AttemptStatus.disconnect, "synthetic disconnect")
                if fault == "malformed":
                    clock.sleep_ns(int(gap))
                    raise AdapterError(AttemptStatus.malformed, "synthetic malformed frame")
            clock.sleep_ns(int(gap))
            produced += k
            remaining -= k
            yield AdapterEvent(
                EventKind.content_chunk,
                byte_count=4 * k,
                token_count=k,
                content_channel="answer",
                source_seq=seq,
            )
            seq += 1
        clock.sleep_ns(int(1 * MS))
        self._stats = ServerStats(
            prompt_eval_count=request.length_bin,
            eval_count=produced,
            eval_duration_ns=None,
            extra={"synthetic": True},
        )
        yield AdapterEvent(EventKind.end, status="stop")

    def final_stats(self) -> ServerStats | None:
        return self._stats

    def close(self) -> None:
        return None


class ScriptedAdapter:
    """Replays an explicit fixture: a list of (delay_ns, AdapterEvent) or
    (delay_ns, AdapterError). Used for instrument tests with exact oracles."""

    def __init__(self, script: list[tuple[int, AdapterEvent | AdapterError]]) -> None:
        self.script = script

    def capabilities(self) -> Capabilities:
        return Capabilities("scripted", ("client_event",), False, False, "none")

    def stream(self, request: AdapterRequest, clock: Clock) -> Iterator[AdapterEvent]:
        for delay, item in self.script:
            clock.sleep_ns(delay)
            if isinstance(item, AdapterError):
                raise item
            yield item

    def final_stats(self) -> ServerStats | None:
        return None

    def close(self) -> None:
        return None
