from __future__ import annotations

import math

import numpy as np
import pytest

from chronotrace.analysis.evaluate import evaluate_split, group_ci
from chronotrace.features.extract import TimingTrace, extract
from chronotrace.features.leakage import audit_feature_rows
from chronotrace.features.registry import ALLOWLIST, FEATURE_SETS, T3


def tr(gaps_ms, start=0, ttfc_ms=20):
    t = [start + ttfc_ms * 10**6]
    for g in gaps_ms:
        t.append(t[-1] + int(g * 10**6))
    return TimingTrace(start, tuple(t), 64, len(t))


def test_extract_outputs_only_allowlisted_numeric_or_reasoned_missing():
    f, missing = extract(tr([10, 20, 15] * 20))
    assert set(f) == ALLOWLIST
    for k, v in f.items():
        assert (isinstance(v, float) and math.isfinite(v)) or k in missing


def test_t3_contains_no_absolute_durations():
    assert not any(c.endswith("_s") for c in T3)
    a, _ = extract(tr([10, 20, 15, 5] * 15))
    b, _ = extract(tr([100, 200, 150, 50] * 15))  # same shape, 10x slower
    for c in T3:
        assert a[c] == pytest.approx(b[c], rel=1e-6, abs=1e-9), c
    assert b["icg.mean_s"] == pytest.approx(10 * a["icg.mean_s"])


def test_short_traces_flag_ineligibility_instead_of_padding():
    f, missing = extract(tr([10] * 10))
    assert f["icg.acf1"] is None and missing["icg.acf1"] == "n_gaps=10<32"
    assert f["icg.median_s"] is not None  # T1 needs only 8 gaps


def test_leakage_audit_rejects_metadata_and_canaries():
    f, m = extract(tr([10, 12] * 20))
    good = {"attempt_key": "k", "features": f, "missing": m}
    assert audit_feature_rows([good])["ok"]
    bad = {"attempt_key": "k", "features": {**f, "model_label": 1.0}, "missing": m}
    assert not audit_feature_rows([bad])["ok"]
    strings = {"attempt_key": "k", "features": {**f, "icg.mean_s": "CANARY"}, "missing": m}
    assert not audit_feature_rows([strings], canaries=("CANARY",))["ok"]
    extra = {**good, "label": "synth_m1"}
    assert not audit_feature_rows([extra])["ok"]


def _rows_attempts(labels, splits, blocks, gen):
    rows, atts = {}, []
    for i, (lab, sp, b) in enumerate(zip(labels, splits, blocks, strict=True)):
        f, m = extract(gen(lab, i))
        rows[f"k{i}"] = {"attempt_key": f"k{i}", "features": f, "missing": m}
        atts.append({"attempt_key": f"k{i}", "cell": {"model": lab}, "split": sp, "block": b})
    return rows, atts


def _ev(rows, atts, sets=("T0",), baseline="P1"):
    return evaluate_split(
        rows, atts, "model", list(sets), baseline, lambda a: a["split"] == "train", lambda a: a["block"], 0
    )


def test_single_class_train_is_undefined_not_a_number():
    rng = np.random.default_rng(0)
    gen = lambda lab, i: tr(list(rng.uniform(5, 15, 40)))  # noqa: E731
    rows, atts = _rows_attempts(["a"] * 10 + ["a"] * 4, ["train"] * 10 + ["test"] * 4, [1] * 14, gen)
    r = _ev(rows, atts)
    assert r["undefined"] == "training data has <2 classes"
    assert not r["sets"]


def test_single_class_test_split_gives_no_balanced_metrics():
    rng = np.random.default_rng(3)
    gen = lambda lab, i: tr(list(rng.uniform(5, 15, 40)))  # noqa: E731
    rows, atts = _rows_attempts(["a", "b"] * 6 + ["a"] * 3, ["train"] * 12 + ["test"] * 3, [1] * 15, gen)
    t0 = _ev(rows, atts)["sets"]["T0"]
    assert t0["balanced_accuracy"] is None and t0["macro_f1"] is None
    assert math.isfinite(t0["log_loss_nats"])


def test_unseen_test_class_and_empty_are_undefined():
    rng = np.random.default_rng(1)
    gen = lambda lab, i: tr(list(rng.uniform(5, 15, 40)))  # noqa: E731
    rows, atts = _rows_attempts(["a", "b"] * 5 + ["c"] * 2, ["train"] * 10 + ["test"] * 2, [1] * 12, gen)
    assert "unseen" in _ev(rows, atts)["undefined"]
    assert "empty" in _ev(rows, [a for a in atts if a["split"] == "train"])["undefined"]


def test_ineligible_rows_excluded_and_counted():
    rng = np.random.default_rng(2)
    gen = lambda lab, i: tr(list(rng.uniform(5, 15, 3 if i == 0 else 40)))  # noqa: E731
    rows, atts = _rows_attempts(["a", "b"] * 10, ["train"] * 14 + ["test"] * 6, [1] * 20, gen)
    r = _ev(rows, atts, sets=("T2",))
    assert r["n_excluded_ineligible"] == 1


def test_group_ci_requires_enough_groups():
    diffs = np.linspace(-0.1, 0.3, 40)
    few = group_ci(diffs, [i % 3 for i in range(40)], 0)
    assert few["ci95_bits"] is None and "too few" in few["ci_note"]
    many = group_ci(diffs, [i % 8 for i in range(40)], 0)
    lo, hi = many["ci95_bits"]
    assert lo <= np.mean(diffs) / math.log(2) <= hi


def test_feature_sets_nested_as_specified():
    assert set(FEATURE_SETS["T0"]) < set(FEATURE_SETS["T1"]) < set(FEATURE_SETS["T2"])
    assert set(FEATURE_SETS["X2"]) == set(FEATURE_SETS["T2"]) | set(FEATURE_SETS["P1"])
