"""Grouped evaluation of timing feature sets against prior / length baselines.

Primary estimand per metric: held-out per-request log-loss gain (bits) of each
feature set over the declared baseline, on the identical eligible test requests.
Results are exploratory unless computed on an independent sealed confirmation
sample, which M0 never unseals.
"""

from __future__ import annotations

import math
import random
from dataclasses import replace
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from chronotrace.features.extract import TimingTrace, build_traces, eligible_attempts, extract
from chronotrace.features.registry import FEATURE_SETS
from chronotrace.hashing import stable_int
from chronotrace.protocol.models import Protocol
from chronotrace.provenance import code_provenance
from chronotrace.storage import runio

EPS = 1e-15
LN2 = math.log(2)
MIN_GROUPS_FOR_CI = 5


class Undefined(Exception):
    """A metric is undefined for this data; report the reason, never a number."""


def _probs_prior(y_train: list[str], classes: list[str], n: int) -> np.ndarray:
    counts = np.array([y_train.count(c) for c in classes], dtype=float) + 1.0
    return np.tile(counts / counts.sum(), (n, 1))


def fit_predict(set_id, Xtr, ytr, Xte, classes, seed) -> np.ndarray:
    if set_id == "P0":
        return _probs_prior(list(ytr), classes, len(Xte))
    if len(set(ytr)) < 2:
        raise Undefined("training data has <2 classes")
    model = make_pipeline(
        StandardScaler(), LogisticRegression(C=1.0, max_iter=5000, random_state=seed % (2**32))
    )
    model.fit(Xtr, ytr)
    p = np.zeros((len(Xte), len(classes)))
    for j, c in enumerate(model.classes_):
        p[:, classes.index(c)] = model.predict_proba(Xte)[:, j]
    return p


def per_request_loss(p: np.ndarray, y: list[str], classes: list[str]) -> np.ndarray:
    idx = np.array([classes.index(v) for v in y])
    pc = np.clip(p[np.arange(len(y)), idx], EPS, 1.0)
    return -np.log(pc)


def _matrix(rows: list[dict], cols: tuple[str, ...]) -> np.ndarray:
    if not cols:
        return np.zeros((len(rows), 0))
    return np.array([[r["features"][c] for c in cols] for r in rows], dtype=float)


def _eligible(row: dict, cols: tuple[str, ...]) -> bool:
    return all(row["features"].get(c) is not None for c in cols)


def group_ci(diffs: np.ndarray, groups: list, seed: int, n_boot: int = 2000) -> dict:
    """Cluster bootstrap over independent groups (never over requests)."""
    uniq = sorted(set(groups))
    per_group = {
        str(g): float(np.mean(diffs[[i for i, gg in enumerate(groups) if gg == g]]) / LN2) for g in uniq
    }
    out = {"n_groups": len(uniq), "per_group_gain_bits": per_group, "ci95_bits": None}
    if len(uniq) < MIN_GROUPS_FOR_CI:
        out["ci_note"] = f"too few independent groups ({len(uniq)}<{MIN_GROUPS_FOR_CI}) for a CI"
        return out
    rng = np.random.default_rng(seed)
    idx_by_g = {g: np.array([i for i, gg in enumerate(groups) if gg == g]) for g in uniq}
    stats = []
    for _ in range(n_boot):
        pick = rng.choice(len(uniq), size=len(uniq), replace=True)
        idx = np.concatenate([idx_by_g[uniq[k]] for k in pick])
        stats.append(float(np.mean(diffs[idx]) / LN2))
    lo, hi = np.percentile(stats, [2.5, 97.5])
    out["ci95_bits"] = [float(lo), float(hi)]
    out["ci_note"] = f"cluster bootstrap over {len(uniq)} groups, {n_boot} resamples"
    return out


def evaluate_split(
    rows_by_key: dict[str, dict],
    attempts: list[dict],
    target: str,
    sets: list[str],
    baseline: str,
    train_mask,
    group_of,
    seed: int,
    set_cols: dict[str, tuple[str, ...]] | None = None,
) -> dict:
    """Fit on train rows, score on test rows, all sets on the same eligible rows.
    ``set_cols`` may narrow a registered set to a subset of its columns (audits only)."""
    cols_of = {**FEATURE_SETS, **(set_cols or {})}
    assert all(set(v) <= set(FEATURE_SETS[k]) for k, v in (set_cols or {}).items())
    compare = list(dict.fromkeys(["P0", baseline, *sets]))
    cols_union = tuple(sorted({c for s in compare for c in cols_of[s]}))
    usable = [a for a in attempts if a["attempt_key"] in rows_by_key]
    elig = [a for a in usable if _eligible(rows_by_key[a["attempt_key"]], cols_union)]
    train = [a for a in elig if train_mask(a)]
    test = [a for a in elig if not train_mask(a)]
    res: dict = {
        "target": target,
        "n_train": len(train),
        "n_test": len(test),
        "n_excluded_ineligible": len(usable) - len(elig),
        "sets": {},
    }
    ytr = [a["cell"][target] for a in train]
    yte = [a["cell"][target] for a in test]
    if not test or not train:
        res["undefined"] = "empty train or test after eligibility"
        return res
    if len(set(ytr)) < 2:
        res["undefined"] = "training data has <2 classes"
        return res
    if not set(yte) <= set(ytr):
        res["undefined"] = f"test classes unseen in train: {sorted(set(yte) - set(ytr))}"
        return res
    classes = sorted(set(ytr))
    res["classes"] = classes
    res["test_class_counts"] = {c: yte.count(c) for c in classes}
    rtr = [rows_by_key[a["attempt_key"]] for a in train]
    rte = [rows_by_key[a["attempt_key"]] for a in test]
    losses: dict[str, np.ndarray] = {}
    for s in compare:
        cols = cols_of[s]
        try:
            p = fit_predict(s, _matrix(rtr, cols), ytr, _matrix(rte, cols), classes, seed)
        except Undefined as e:
            res["sets"][s] = {"undefined": str(e)}
            continue
        loss = per_request_loss(p, yte, classes)
        losses[s] = loss
        pred = [classes[i] for i in p.argmax(axis=1)]
        onehot = np.array([[1.0 if c == y else 0.0 for c in classes] for y in yte])
        res["sets"][s] = {
            "n_features": len(cols),
            "log_loss_nats": float(loss.mean()),
            # Class-balanced metrics are undefined when the test split has one class.
            "balanced_accuracy": float(balanced_accuracy_score(yte, pred)) if len(set(yte)) > 1 else None,
            "macro_f1": float(f1_score(yte, pred, labels=classes, average="macro", zero_division=0))
            if len(set(yte)) > 1
            else None,
            "brier": float(np.mean(np.sum((p - onehot) ** 2, axis=1))),
            "confusion": confusion_matrix(yte, pred, labels=classes).tolist(),
        }
    groups = [group_of(a) for a in test]
    for s, loss in losses.items():
        for ref in ("P0", baseline):
            if ref in losses and ref != s:
                diffs = losses[ref] - loss
                res["sets"][s][f"gain_bits_vs_{ref}"] = float(diffs.mean() / LN2)
                if ref == baseline:
                    res["sets"][s]["uncertainty_vs_baseline"] = group_ci(
                        diffs, groups, stable_int(seed, s, ref)
                    )
    res["probability_clip"] = EPS
    return res


def permutation_control(rows, attempts, target, sets, baseline, cluster, seed, observed, n_perm):
    strata: dict[tuple, list[dict]] = {}
    for a in attempts:
        strata.setdefault((a["block"], a["prompt_family"], a["split"]), []).append(a)
    gains: dict[str, list[float]] = {}
    undefined = None
    for k in range(n_perm):
        shuffled = []
        for key in sorted(strata):
            grp = strata[key]
            labs = [a["cell"] for a in grp]
            if key[2] == "train":
                random.Random(stable_int(seed, "perm", k, key)).shuffle(labs)
            shuffled += [{**a, "cell": lab} for a, lab in zip(grp, labs, strict=True)]
        r = evaluate_split(
            rows,
            shuffled,
            target,
            sets,
            baseline,
            lambda a: a["split"] == "train",
            cluster,
            stable_int(seed, k),
        )
        if "undefined" in r:
            undefined = r["undefined"]
            break
        for s, v in r["sets"].items():
            if s != "P0" and "gain_bits_vs_P0" in v:
                gains.setdefault(s, []).append(v["gain_bits_vs_P0"])
    if undefined:
        return {"undefined": undefined}
    summary = {}
    for s, g in gains.items():
        arr = np.asarray(g)
        obs = (observed.get("sets", {}).get(s) or {}).get("gain_bits_vs_P0")
        summary[s] = {
            "null_mean": float(arr.mean()),
            "null_p95": float(np.percentile(arr, 95)),
            "null_max": float(arr.max()),
            "observed": obs,
            "perm_p": None if obs is None else float((1 + np.sum(arr >= obs)) / (1 + len(arr))),
        }
    return {
        "n_permutations": n_perm,
        "scheme": "training labels permuted within block x prompt-family strata; test labels untouched",
        "gain_bits_vs_P0": summary,
        "note": "exploratory; p-values are not confirmatory and not multiplicity-adjusted",
    }


def _shuffled_order_traces(traces: dict[str, TimingTrace], seed: int) -> dict[str, TimingTrace]:
    """Control: same gap multiset per trace, order destroyed."""
    out = {}
    for k, t in traces.items():
        if len(t.content_t_ns) < 3:
            out[k] = t
            continue
        g = list(np.diff(np.asarray(t.content_t_ns, dtype=np.int64)))
        random.Random(stable_int(seed, k)).shuffle(g)
        ts = np.concatenate([[t.content_t_ns[0]], t.content_t_ns[0] + np.cumsum(g)])
        out[k] = replace(t, content_t_ns=tuple(int(v) for v in ts))
    return out


def _rows(traces: dict[str, TimingTrace]) -> dict[str, dict]:
    out = {}
    for k, t in traces.items():
        f, m = extract(t)
        out[k] = {"attempt_key": k, "features": f, "missing": m}
    return out


def analyze(run_dir: Path, seed: int | None = None, n_perm: int = 20) -> dict:
    run_dir = Path(run_dir)
    protocol = Protocol.model_validate(runio.read_json(run_dir / runio.PROTOCOL))
    seed = protocol.design.random_seed if seed is None else seed
    attempts = eligible_attempts(run_dir)
    traces = build_traces(run_dir)
    rows = _rows(traces)
    policy = protocol.splits.policy

    def cluster(a):
        if protocol.cluster_unit == "prompt_family":
            return a["prompt_family"]
        return a["block"]  # block or session (session == block in M0)

    out: dict = {
        "policy": policy,
        "analysis_code": code_provenance(),
        "metrics": {},
        "controls": {},
        "exploratory_cv": {},
    }
    for m in protocol.metrics:
        sets = [s.value for s in m.feature_sets]
        primary = evaluate_split(
            rows,
            attempts,
            m.target_factor,
            sets,
            m.baseline.value,
            lambda a: a["split"] == "train",
            cluster,
            seed,
        )
        primary["practical_margin_bits"] = m.practical_margin_bits
        out["metrics"][m.id] = primary

        # Control 1: training labels permuted within block x prompt-family strata
        # (preserves the blocked design); repeated to give a null distribution.
        out["controls"][f"{m.id}:label_permutation"] = permutation_control(
            rows,
            attempts,
            m.target_factor,
            sets,
            m.baseline.value,
            cluster,
            seed,
            primary,
            n_perm,
        )
        # Control 2: within-trace gap order shuffled (ordered-shape features should lose).
        if {"T2", "T3", "X2"} & set(sets):
            out["controls"][f"{m.id}:gap_order_shuffle"] = evaluate_split(
                _rows(_shuffled_order_traces(traces, seed)),
                attempts,
                m.target_factor,
                sets,
                m.baseline.value,
                lambda a: a["split"] == "train",
                cluster,
                seed,
            )
        # Audit A: X1 nuisance model. If host conditions (CPU load, battery, GPU temperature/
        # clock) predict the target, they were not balanced across it and timing gains may
        # be confounded. Defined only on real-clock runs that recorded host state.
        # Use the host metrics this machine actually reported (e.g. no GPU sensors -> CPU only).
        x1_cols = tuple(
            c
            for c in FEATURE_SETS["X1"]
            if rows and all(r["features"].get(c) is not None for r in rows.values())
        )
        if not x1_cols:
            x1 = {"undefined": "host state not recorded (virtual clock or no sensors)", "flag": "undefined"}
        else:
            x1 = evaluate_split(
                rows,
                attempts,
                m.target_factor,
                ["X1"],
                "P0",
                lambda a: a["split"] == "train",
                cluster,
                seed,
                set_cols={"X1": x1_cols},
            )
            x1["columns"] = list(x1_cols)
            g = (x1["sets"].get("X1") or {}).get("gain_bits_vs_P0")
            x1["flag"] = (
                "undefined"
                if g is None
                else "nuisance_predicts_target"
                if g > m.practical_margin_bits
                else "ok"
            )
        out["controls"][f"{m.id}:nuisance_x1"] = x1
        # Audit B: server-measured input length as an extra length baseline (needs B1).
        if any(r["features"].get("cov.input_tokens_measured") is not None for r in rows.values()):
            out["controls"][f"{m.id}:measured_length_baseline"] = evaluate_split(
                rows,
                attempts,
                m.target_factor,
                sets,
                "P1M",
                lambda a: a["split"] == "train",
                cluster,
                seed,
            )
        # Exploratory leave-one-group-out CV over all non-sealed data.
        if policy == "leave_block_out":
            folds = {}
            for b in sorted({a["block"] for a in attempts}):
                r = evaluate_split(
                    rows,
                    attempts,
                    m.target_factor,
                    sets,
                    m.baseline.value,
                    lambda a, b=b: a["block"] != b,
                    cluster,
                    seed,
                )
                folds[f"block={b}"] = {
                    s: v.get(f"gain_bits_vs_{m.baseline.value}")
                    for s, v in r["sets"].items()
                    if isinstance(v, dict)
                } | ({"undefined": r["undefined"]} if "undefined" in r else {})
            out["exploratory_cv"][m.id] = folds
    return out
