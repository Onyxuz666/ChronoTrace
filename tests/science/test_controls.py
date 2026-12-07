"""Known-ground-truth controls on synthetic data. These validate the analysis
machinery only; they say nothing about real AI systems."""

from __future__ import annotations

import numpy as np

from chronotrace.analysis.evaluate import analyze, evaluate_split
from chronotrace.capture.runner import execute, init_run
from chronotrace.features.extract import TimingTrace, extract
from chronotrace.protocol.models import Protocol
from tests.conftest import load_cfg, patch


def _run(tmp_path, **changes):
    p = Protocol.model_validate(patch(load_cfg(), **changes))
    rd = init_run(p, tmp_path)
    assert execute(rd).status == "complete"
    return analyze(rd, n_perm=5)


def test_positive_control_recovers_planted_effects(tmp_path):
    r = _run(tmp_path)
    for mid in ("model_from_timing", "stack_from_timing"):
        assert r["metrics"][mid]["sets"]["T0"]["gain_bits_vs_P0"] > 0.5


def test_speed_only_factor_is_not_found_by_shape_only_features(tmp_path):
    # 'model' is planted as a pure speed multiplier: T0 succeeds, scale-free T3 should not.
    r = _run(tmp_path)
    sets = r["metrics"]["model_from_timing"]["sets"]
    assert sets["T0"]["gain_bits_vs_P0"] > 0.5
    assert sets["T3"]["gain_bits_vs_P0"] < 0.1


def test_null_process_yields_no_systematic_signal(tmp_path):
    gains, accs = [], []
    for seed in (1, 2, 3):
        r = _run(tmp_path / str(seed), **{"execution.fake.scenario": "null", "design.random_seed": seed})
        for m in r["metrics"].values():
            for s, v in m["sets"].items():
                if s not in ("P0", "P1"):
                    gains.append(v["gain_bits_vs_P0"])
                    accs.append(v["balanced_accuracy"])
    assert np.mean(gains) < 0.02
    assert max(accs) < 0.7


def test_same_marginals_different_order_needs_ordered_features():
    """Class A alternates short/long gaps; class B has the identical multiset in
    runs. Order-invariant marginal features (M1) cannot separate them; ordered T2
    can. (Spec T1 includes order-sensitive jitter and first/last ratio.)"""
    rng = np.random.default_rng(0)
    rows, atts = {}, []
    for i in range(120):
        lab = "A" if i % 2 else "B"
        base = np.array([5.0, 25.0] * 24) * rng.uniform(0.9, 1.1)
        gaps = base if lab == "A" else np.sort(base)
        gaps = gaps * rng.lognormal(0, 0.02, len(gaps))
        t = [0, 20_000_000]
        for g in gaps:
            t.append(t[-1] + int(g * 1e6))
        f, m = extract(TimingTrace(0, tuple(t[1:]), 64, len(t) - 1))
        rows[f"k{i}"] = {"attempt_key": f"k{i}", "features": f, "missing": m}
        atts.append(
            {
                "attempt_key": f"k{i}",
                "cell": {"model": lab},
                "split": "train" if i < 80 else "test",
                "block": i // 20,
            }
        )
    r = evaluate_split(
        rows, atts, "model", ["M1", "T2"], "P0", lambda a: a["split"] == "train", lambda a: a["block"], 0
    )
    m1, t2 = r["sets"]["M1"], r["sets"]["T2"]
    assert t2["balanced_accuracy"] > 0.95
    assert m1["balanced_accuracy"] < 0.7
    assert t2["gain_bits_vs_P0"] > m1["gain_bits_vs_P0"] + 0.5
