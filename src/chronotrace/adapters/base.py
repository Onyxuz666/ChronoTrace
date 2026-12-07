"""Adapter contract. Adapters translate native stream events into canonical
event kinds without timestamping them; the runner stamps time at the read/parse
boundary so every adapter shares one clock discipline."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from enum import Enum
from typing import Protocol as TypingProtocol


class EventKind(str, Enum):
    request_start = "request_start"
    headers = "headers"
    content_chunk = "content_chunk"
    metadata = "metadata"  # e.g. empty keep-alive / role-only chunk
    end = "end"
    error = "error"


class AttemptStatus(str, Enum):
    ok = "ok"
    timeout = "timeout"
    disconnect = "disconnect"
    malformed = "malformed"
    error = "error"
    cancelled = "cancelled"


@dataclass(frozen=True)
class Capabilities:
    name: str
    boundaries: tuple[str, ...]
    token_count_per_event: bool  # True only if instrumentation verifies counts
    server_aggregate: bool
    network: str  # "none" | "loopback"


@dataclass(frozen=True)
class AdapterRequest:
    attempt_key: str
    attempt: int
    cell: dict[str, str]
    prompt_family: str
    length_bin: int
    max_output_tokens: int
    seed: int


@dataclass(frozen=True)
class AdapterEvent:
    kind: EventKind
    byte_count: int | None = None
    token_count: int | None = None
    content_channel: str | None = None
    source_seq: int | None = None  # sequence number assigned by the source, if any
    status: str | None = None


@dataclass
class ServerStats:
    """B1 server aggregate (units recorded explicitly)."""

    prompt_eval_count: int | None = None
    eval_count: int | None = None
    eval_duration_ns: int | None = None
    extra: dict = field(default_factory=dict)


class AdapterError(Exception):
    def __init__(self, status: AttemptStatus, message: str = "") -> None:
        super().__init__(message or status.value)
        self.status = status


class Clock(TypingProtocol):
    domain: str

    def now_ns(self) -> int: ...
    def sleep_ns(self, ns: int) -> None: ...


class Adapter(TypingProtocol):
    def capabilities(self) -> Capabilities: ...
    def stream(self, request: AdapterRequest, clock: Clock) -> Iterator[AdapterEvent]: ...
    def final_stats(self) -> ServerStats | None: ...
    def close(self) -> None: ...
