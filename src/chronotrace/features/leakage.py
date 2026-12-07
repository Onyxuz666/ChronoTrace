"""Leakage audits for feature tables."""

from __future__ import annotations

import math

from chronotrace.features.registry import ALLOWLIST, FEATURE_SETS

FORBIDDEN_SUBSTRINGS = (
    "model",
    "stack",
    "label",
    "prompt",
    "request",
    "path",
    "host",
    "provider",
    "error",
    "status",
    "adapter",
    "block",
    "split",
    "time_of_day",
    "hash",
    "id",
)


def audit_feature_rows(rows: list[dict], canaries: tuple[str, ...] = ()) -> dict:
    problems: list[str] = []
    for r in rows:
        if set(r) - {"attempt_key", "features", "missing"}:
            problems.append(
                f"unexpected row fields {sorted(set(r) - {'attempt_key', 'features', 'missing'})}"
            )
        extra = set(r["features"]) - ALLOWLIST
        if extra:
            problems.append(f"non-allowlisted features: {sorted(extra)}")
        for k, v in r["features"].items():
            if v is not None and (not isinstance(v, float) or math.isinf(v)):
                problems.append(f"{k} has non-numeric or infinite value {v!r}")
            if v is None and k not in r["missing"]:
                problems.append(f"{k} is missing without a recorded reason")
        blob = repr(r["features"]) + repr(r["missing"])
        for c in canaries:
            if c in blob:
                problems.append(f"canary {c!r} reached feature table")
    for name in ALLOWLIST:
        stem = name.split(".", 1)[1]
        for bad in FORBIDDEN_SUBSTRINGS:
            if bad in stem.replace("_s", "").split("_"):
                problems.append(f"allowlisted feature {name} looks like metadata ({bad})")
    for s, cols in FEATURE_SETS.items():
        if not set(cols) <= ALLOWLIST:
            problems.append(f"feature set {s} references non-allowlisted columns")
    return {"ok": not problems, "problems": sorted(set(problems))[:50], "n_rows": len(rows)}
