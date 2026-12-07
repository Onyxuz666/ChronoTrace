"""Feature allowlist. Anything not named here can never enter a model.

Namespaces: ``icg.`` inter-chunk/event gaps observed at the client boundary (B0),
``icgn.`` the same gaps divided by the per-trace median (scale-normalized),
``cov.`` permitted workload covariates. B2 true token gaps would live under a
separate ``itg.`` namespace and are never mixed with ``icg.``.
"""

from __future__ import annotations

T0 = ("icg.ttfc_s", "icg.total_s", "icg.mean_s")
T1_ABS = ("icg.median_s", "icg.mad_s", "icg.iqr_s", "icg.p10_s", "icg.p90_s", "icg.p95_s")
T1_FREE = ("icg.cv", "icg.jitter_rel", "icg.tail_frac", "icg.first_last_ratio")
T1 = T1_ABS + T1_FREE
# Note: jitter_rel and first_last_ratio depend on gap ORDER, so T1 is not a pure
# marginal-distribution set. M1 is the order-invariant subset, used by controls.
M1 = T1_ABS + ("icg.cv", "icg.tail_frac")
ACF = tuple(f"icg.acf{k}" for k in range(1, 9))
T2 = ACF + ("icg.diff_mad_rel", "icg.burst_frac", "icg.max_short_run_frac", "icg.trend_slope_rel")
T3_NORM = ("icgn.mad", "icgn.iqr", "icgn.p10", "icgn.p90", "icgn.p95")
T3 = T3_NORM + T1_FREE + T2  # no absolute durations
P1 = ("cov.input_len_nominal", "cov.output_tokens")
# P1 plus the server-measured prompt length (B1 prompt_eval_count). A separate set because
# the fake adapter and B0-only stacks cannot report it; analysis adds it as an extra
# length baseline when it is available.
P1M = P1 + ("cov.input_tokens_measured",)
# Nuisance covariates (host state). Used ONLY by the X1 audit model, which asks whether
# the target label is predictable from conditions that should be balanced across it.
NUISANCE = ("nui.cpu_pct", "nui.mem_pct", "nui.on_battery", "nui.gpu_temp_c", "nui.gpu_sm_clock_mhz")

FEATURE_SETS: dict[str, tuple[str, ...]] = {
    "P0": (),
    "P1": P1,
    "P1M": P1M,  # audit baseline: requires B1
    "T0": T0,
    "T1": T0 + T1,
    "T2": T0 + T1 + T2,
    "T3": T3,
    "X2": T0 + T1 + T2 + P1,
    "M1": T0 + M1,  # audit/control set: order-invariant (not a protocol endpoint)
    "X1": NUISANCE,  # audit only: never combined with timing sets
}

ALLOWLIST: frozenset[str] = frozenset(T0 + T1 + T2 + T3 + P1M + NUISANCE)

# Minimum observed gaps for each family to be eligible (spec section 8).
MIN_GAPS = {"T0": 1, "T1": 8, "T2": 32, "T3": 32}

FEATURE_VERSION = "icg-2"
