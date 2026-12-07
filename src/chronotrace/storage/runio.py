"""Run-directory I/O: append-only JSONL with fsync, atomic JSON, crash recovery."""

from __future__ import annotations

import json
import os
from pathlib import Path

from chronotrace.hashing import canonical_json

PROTOCOL = "protocol.json"
VALIDATION = "validation.json"
PLAN = "plan.jsonl"
EVENTS = "events.jsonl"
ATTEMPTS = "attempts.jsonl"
MANIFEST = "manifest.json"
FEATURES = "features.jsonl"
CANCEL = "CANCEL"
SEALED_DIR = "sealed"


def write_json_atomic(path: Path, obj) -> None:
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, sort_keys=True, default=str)
        fh.write("\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def append_jsonl(path: Path, records: list[dict]) -> None:
    """Append records in one write call, then fsync."""
    if not records:
        return
    payload = "".join(canonical_json(r) + "\n" for r in records)
    with Path(path).open("a", encoding="utf-8") as fh:
        fh.write(payload)
        fh.flush()
        os.fsync(fh.fileno())


def read_jsonl(path: Path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    out = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.endswith("\n"):
                out.append(json.loads(line))
    return out


def truncate_partial_tail(path: Path) -> int:
    """Remove an incomplete trailing line left by a crash. Returns bytes removed."""
    path = Path(path)
    if not path.exists():
        return 0
    data = path.read_bytes()
    if not data or data.endswith(b"\n"):
        return 0
    cut = data.rfind(b"\n") + 1
    with path.open("r+b") as fh:
        fh.truncate(cut)
    return len(data) - cut
