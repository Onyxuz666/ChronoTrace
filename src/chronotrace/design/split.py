"""Sealed split assignment (fixed before data exist) and isolation audits."""

from __future__ import annotations

from collections.abc import Iterable

from chronotrace.design.factorial import PlanRow, cell_key
from chronotrace.hashing import sha256_obj
from chronotrace.protocol.models import Protocol

SPLITS = ("train", "test", "confirm")


def make_assigner(protocol: Protocol):
    s = protocol.splits
    confirm = set(s.confirmation_blocks)
    heldout_blocks = set(s.heldout_blocks)
    heldout_fams = set(s.heldout_prompt_families)
    heldout_tuples = [dict(t) for t in s.heldout_tuples]

    def assign(block: int, cell: dict[str, str], fam: str) -> str:
        if block in confirm:
            return "confirm"
        if s.policy == "leave_block_out":
            return "test" if block in heldout_blocks else "train"
        if s.policy == "heldout_prompt_family":
            return "test" if fam in heldout_fams else "train"
        if s.policy == "heldout_tuple":
            hit = any(all(cell.get(k) == v for k, v in t.items()) for t in heldout_tuples)
            return "test" if hit else "train"
        raise ValueError(s.policy)  # unreachable: Literal-validated

    return assign


def group_key(row: PlanRow | dict, policy: str, tuple_factors: Iterable[str] = ()) -> str:
    r = row if isinstance(row, dict) else row.to_json()
    if policy == "leave_block_out":
        return f"block={r['block']}"
    if policy == "heldout_prompt_family":
        return f"family={r['prompt_family']}"
    if policy == "heldout_tuple":
        cell = r["cell"]
        return cell_key({k: cell[k] for k in tuple_factors})
    raise ValueError(policy)


def audit_isolation(protocol: Protocol, rows: list[PlanRow] | list[dict]) -> dict:
    """Exact intersection tests across partitions. Returns a JSON-able report;
    ``ok`` is False on any shared attempt key or shared group."""
    dicts = [r if isinstance(r, dict) else r.to_json() for r in rows]
    measured = [r for r in dicts if not r["warmup"]]
    tuple_factors = sorted({k for t in protocol.splits.heldout_tuples for k in t})
    policy = protocol.splits.policy

    by_split: dict[str, list[dict]] = {k: [] for k in SPLITS}
    for r in measured:
        by_split[r["split"]].append(r)

    problems: list[str] = []
    keys = {k: {r["attempt_key"] for r in v} for k, v in by_split.items()}
    groups = {k: {group_key(r, policy, tuple_factors) for r in v} for k, v in by_split.items()}
    blocks = {k: {r["block"] for r in v} for k, v in by_split.items()}
    for a, b in (("train", "test"), ("train", "confirm"), ("test", "confirm")):
        if keys[a] & keys[b]:
            problems.append(f"attempt keys shared between {a} and {b}")
        if groups[a] & groups[b]:
            problems.append(
                f"{policy} groups shared between {a} and {b}: {sorted(groups[a] & groups[b])[:5]}"
            )
    # Sealed confirmation blocks must be wholly isolated from everything else.
    if blocks["confirm"] & (blocks["train"] | blocks["test"]):
        problems.append("confirmation block also appears in train/test")
    all_keys = [r["attempt_key"] for r in dicts]
    if len(all_keys) != len(set(all_keys)):
        problems.append("duplicate attempt keys in plan")

    # Every target level must be represented in train (composition requirement).
    for m in protocol.metrics:
        f = protocol.factor(m.target_factor)
        if f is None:
            continue
        train_levels = {r["cell"].get(f.id) for r in by_split["train"]}
        test_levels = {r["cell"].get(f.id) for r in by_split["test"]}
        if not test_levels <= train_levels:
            problems.append(f"test has {f.id} levels unseen in train: {sorted(test_levels - train_levels)}")
        if len(train_levels) < 2:
            problems.append(f"train has <2 levels of target {f.id}")
        if not by_split["test"]:
            problems.append("test partition is empty")

    return {
        "ok": not problems,
        "policy": policy,
        "counts": {k: len(v) for k, v in by_split.items()},
        "groups": {k: sorted(v) for k, v in groups.items()},
        "lineage_hash": {k: sha256_obj(sorted(v)) for k, v in keys.items()},
        "problems": problems,
    }
