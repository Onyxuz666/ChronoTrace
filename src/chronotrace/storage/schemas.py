"""Record schemas (exported as JSON Schema alongside outputs for migration)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

from chronotrace.protocol.models import Protocol


class EventRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")
    schema_version: str
    run_id: str
    session_id: str
    request_id: str
    attempt: int
    seq: int
    clock_domain: str
    boundary: Literal["client_event", "server_aggregate", "server_event"]
    kind: Literal["request_start", "headers", "content_chunk", "metadata", "end", "error"]
    t_ns: int
    content_channel: str | None
    byte_count: int | None
    token_count: int | None
    source_seq: int | None
    status: str | None


class AttemptRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")
    schema_version: str
    run_id: str
    attempt_key: str
    attempt: int
    final: bool
    order: int
    block: int
    split: Literal["train", "test", "confirm", "warmup"]
    warmup: bool
    cell: dict[str, str]
    prompt_family: str
    length_bin: int
    repeat: int
    status: Literal["ok", "timeout", "disconnect", "malformed", "error", "cancelled"]
    qa_flags: list[str]
    n_events: int
    n_content_events: int
    content_tokens_from_events: int | None
    server_stats: dict | None
    tokens_charged: int
    clock_domain: str
    wall_utc: str
    host_state: dict | None = None


class ManifestRecord(BaseModel):
    model_config = ConfigDict(extra="allow")
    schema_version: str
    run_id: str
    protocol_id: str
    protocol_hash: str
    plan_sha256: str
    synthetic: bool
    data_label: str
    adapter: str
    observation_boundary: str
    software: dict
    status: str
    budget: dict


SCHEMAS = {
    "protocol": Protocol,
    "event": EventRecord,
    "attempt": AttemptRecord,
    "manifest": ManifestRecord,
}


def schema_json(name: str) -> str:
    return json.dumps(SCHEMAS[name].model_json_schema(), indent=2, sort_keys=True) + "\n"


def write_schemas(out: Path) -> list[Path]:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for name in SCHEMAS:
        p = out / f"{name}.schema.json"
        p.write_text(schema_json(name), encoding="utf-8")
        paths.append(p)
    return paths
