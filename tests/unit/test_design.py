from __future__ import annotations

from collections import Counter

from chronotrace.design.factorial import build_plan, cell_key, enumerate_cells, planned_counts
from chronotrace.design.split import audit_isolation, make_assigner
from chronotrace.protocol.models import Protocol
from tests.conftest import load_cfg, patch


def _plan(p):
    return build_plan(p, make_assigner(p))


def test_phase1_cardinality_is_exactly_192():
    p = Protocol.model_validate(load_cfg("phase1_plan.yaml"))
    assert planned_counts(p)["total_planned_attempts"] == 192
    assert len(_plan(p)) == 192


def test_phase2_cardinality_is_exactly_768_with_16_cells():
    p = Protocol.model_validate(load_cfg("phase2_plan.yaml"))
    rows = _plan(p)
    assert len(rows) == 768
    # 16 factor cells counting length bins (8 config cells x 2 bins), 48 attempts each.
    per = Counter((cell_key(r.cell), r.length_bin) for r in rows)
    assert len(per) == 16 and set(per.values()) == {48}


def test_infeasible_configs_excluded():
    data = load_cfg("phase2_plan.yaml")
    data["constraints"] = [{"kind": "excludes", "when": {"model": "m2", "stack": "s2"}}]
    p = Protocol.model_validate(data)
    valid, excluded = enumerate_cells(p)
    assert len(valid) == 6 and len(excluded) == 2
    assert all(not (c["model"] == "m2" and c["stack"] == "s2") for c in valid)
    assert planned_counts(p)["total_planned_attempts"] == 6 * 8 * 3 * 4


def test_every_block_is_complete_and_order_is_seeded(smoke_protocol):
    rows = [r for r in _plan(smoke_protocol) if not r.warmup]
    by_block = Counter(r.block for r in rows)
    assert set(by_block.values()) == {32}
    units = {(r.block, cell_key(r.cell), r.prompt_family, r.repeat) for r in rows}
    assert len(units) == len(rows)
    again = [r.attempt_key for r in _plan(smoke_protocol)]
    assert again == [r.attempt_key for r in _plan(smoke_protocol)]
    reseeded = Protocol.model_validate(patch(load_cfg(), **{"design.random_seed": 7}))
    assert [r.cell for r in _plan(reseeded)] != [r.cell for r in _plan(smoke_protocol)]


def test_leave_block_out_isolation_and_tamper_detection(smoke_protocol):
    rows = _plan(smoke_protocol)
    audit = audit_isolation(smoke_protocol, rows)
    assert audit["ok"], audit["problems"]
    tampered = [r.to_json() for r in rows]
    victim = next(r for r in tampered if r["block"] == 4 and not r["warmup"])
    victim["split"] = "train"  # a test-block request leaks into training
    bad = audit_isolation(smoke_protocol, tampered)
    assert not bad["ok"] and any("shared between train and test" in p for p in bad["problems"])


def test_prompt_family_split_holds_out_whole_families():
    p = Protocol.model_validate(
        patch(
            load_cfg(),
            **{
                "splits.policy": "heldout_prompt_family",
                "splits.heldout_blocks": [],
                "splits.heldout_prompt_families": ["len64-p1", "len256-p1"],
            },
        )
    )
    rows = _plan(p)
    train_f = {r.prompt_family for r in rows if r.split == "train" and not r.warmup}
    test_f = {r.prompt_family for r in rows if r.split == "test"}
    assert test_f == {"len64-p1", "len256-p1"} and not train_f & test_f
    assert audit_isolation(p, rows)["ok"]


def test_heldout_tuple_keeps_constituent_levels_in_train():
    data = patch(load_cfg(), **{"splits.policy": "heldout_tuple", "splits.heldout_blocks": []})
    data["splits"]["heldout_tuples"] = [{"model": "synth_m2", "stack": "synth_s2"}]
    p = Protocol.model_validate(data)
    rows = _plan(p)
    test_cells = {cell_key(r.cell) for r in rows if r.split == "test"}
    assert test_cells == {"model=synth_m2|stack=synth_s2"}
    train = [r for r in rows if r.split == "train" and not r.warmup]
    assert {r.cell["model"] for r in train} == {"synth_m1", "synth_m2"}
    assert {r.cell["stack"] for r in train} == {"synth_s1", "synth_s2"}
    assert audit_isolation(p, rows)["ok"]


def test_confirmation_blocks_sealed():
    p = Protocol.model_validate(patch(load_cfg(), **{"design.blocks": 5, "splits.confirmation_blocks": [5]}))
    rows = _plan(p)
    assert {r.split for r in rows if r.block == 5 and not r.warmup} == {"confirm"}
    assert audit_isolation(p, rows)["ok"]
