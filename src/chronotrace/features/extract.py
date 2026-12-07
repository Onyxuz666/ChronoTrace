"""Timing-only feature extraction.

``extract`` receives a ``TimingTrace`` - timestamps and permitted length
covariates only. It cannot see labels, IDs, prompts, adapter names or errors,
by construction of its input type.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from chronotrace.features.registry import (
    ACF,
    ALLOWLIST,
    MIN_GAPS,
    NUISANCE,
    T0,
    T1,
    T2,
    T3_NORM,
)
from chronotrace.storage import runio

NS = 1e9


@dataclass(frozen=True)
class TimingTrace:
    t_start_ns: int
    content_t_ns: tuple[int, ...]  # non-empty content events, in arrival order
    input_len_nominal: int
    output_tokens: int | None  # None when chunk multiplicity is not verified
    input_tokens_measured: int | None = None  # server prompt_eval_count (B1), if reported
    nuisance: tuple[tuple[str, float], ...] = ()  # host state; X1 audit only


def _acf(x: np.ndarray, k: int) -> float | None:
    if len(x) <= k + 1:
        return None
    xc = x - x.mean()
    denom = float(np.dot(xc, xc))
    # Treat numerically constant series (float round-off only) as undefined.
    if denom <= 1e-18 * len(x) * float(x.mean()) ** 2 or denom == 0:
        return None
    return float(np.dot(xc[:-k], xc[k:]) / denom)


def _max_run(mask: np.ndarray) -> int:
    best = cur = 0
    for m in mask:
        cur = cur + 1 if m else 0
        best = max(best, cur)
    return best


def extract(trace: TimingTrace) -> tuple[dict[str, float | None], dict[str, str]]:
    feats: dict[str, float | None] = dict.fromkeys(sorted(ALLOWLIST))
    missing: dict[str, str] = {}

    feats["cov.input_len_nominal"] = float(trace.input_len_nominal)
    if trace.input_tokens_measured is not None:
        feats["cov.input_tokens_measured"] = float(trace.input_tokens_measured)
    else:
        missing["cov.input_tokens_measured"] = "no_server_aggregate"
    nui = dict(trace.nuisance)
    for name in NUISANCE:
        if nui.get(name) is not None:
            feats[name] = float(nui[name])
        else:
            missing[name] = "host_state_not_recorded"
    if trace.output_tokens is not None:
        feats["cov.output_tokens"] = float(trace.output_tokens)
    else:
        missing["cov.output_tokens"] = "chunk_multiplicity_unknown"

    t = np.asarray(trace.content_t_ns, dtype=np.int64)
    if len(t) == 0:
        for k in feats:
            if feats[k] is None:
                missing.setdefault(k, "no_content")
        return feats, missing
    feats["icg.ttfc_s"] = float(t[0] - trace.t_start_ns) / NS
    feats["icg.total_s"] = float(t[-1] - trace.t_start_ns) / NS
    g = np.diff(t).astype(np.float64) / NS  # gaps in seconds
    n = len(g)

    def fill(names, reason):
        for k in names:
            if feats.get(k) is None:
                missing.setdefault(k, reason)

    if n < MIN_GAPS["T0"]:
        fill(T0 + T1 + T2 + T3_NORM, f"n_gaps={n}<1")
        return feats, missing
    feats["icg.mean_s"] = float(g.mean())

    if n >= MIN_GAPS["T1"]:
        med = float(np.median(g))
        q10, q25, q75, q90, q95 = np.percentile(g, [10, 25, 75, 90, 95])
        feats.update(
            {
                "icg.median_s": med,
                "icg.mad_s": float(np.median(np.abs(g - med))),
                "icg.iqr_s": float(q75 - q25),
                "icg.p10_s": float(q10),
                "icg.p90_s": float(q90),
                "icg.p95_s": float(q95),
            }
        )
        mean = float(g.mean())
        if mean > 0:
            feats["icg.cv"] = float(g.std(ddof=1) / mean)
            feats["icg.jitter_rel"] = float(np.mean(np.abs(np.diff(g))) / mean)
        if med > 0:
            feats["icg.tail_frac"] = float(np.mean(g > 3 * med))
        third = n // 3
        last_mean = float(g[-third:].mean()) if third else 0.0
        if third and last_mean > 0:
            feats["icg.first_last_ratio"] = float(g[:third].mean() / last_mean)
    fill(T1, f"n_gaps={n}<{MIN_GAPS['T1']}" if n < MIN_GAPS["T1"] else "undefined")

    if n >= MIN_GAPS["T2"]:
        med = float(np.median(g))
        for k, name in enumerate(ACF, start=1):
            feats[name] = _acf(g, k)
        if med > 0:
            d = np.diff(g)
            feats["icg.diff_mad_rel"] = float(np.median(np.abs(d - np.median(d))) / med)
            short = g < 0.5 * med
            feats["icg.burst_frac"] = float(short.mean())
            feats["icg.max_short_run_frac"] = float(_max_run(short) / n)
            gn = g / med
            m25, m75 = np.percentile(gn, [25, 75])
            feats.update(
                {
                    "icgn.mad": float(np.median(np.abs(gn - 1.0))),
                    "icgn.iqr": float(m75 - m25),
                    "icgn.p10": float(np.percentile(gn, 10)),
                    "icgn.p90": float(np.percentile(gn, 90)),
                    "icgn.p95": float(np.percentile(gn, 95)),
                }
            )
        mean = float(g.mean())
        if mean > 0:
            idx = np.linspace(0.0, 1.0, n)
            feats["icg.trend_slope_rel"] = float(np.polyfit(idx, g, 1)[0] / mean)
        fill(T2 + T3_NORM, "zero_median_gap" if med == 0 else "undefined")
    else:
        fill(T2 + T3_NORM, f"n_gaps={n}<{MIN_GAPS['T2']}")
    fill(feats.keys(), "undefined")
    return feats, missing


# ----------------------------------------------------------------- run-level helpers


# Predeclared exclusion rules: attempts carrying these QA flags are not timing
# observations of the warm-serving condition. They are counted, never silently dropped.
EXCLUSION_FLAGS = ("model_load_in_request", "gpu_residency_violation")
TIMING_CHANNELS = (None, "answer")  # reasoning-channel events are a separate stream


def eligible_attempts(run_dir: Path) -> list[dict]:
    """Final, successful, non-warmup attempts outside the sealed confirmation split
    and not excluded by a predeclared QA rule."""
    return [
        a
        for a in runio.read_jsonl(Path(run_dir) / runio.ATTEMPTS)
        if a["final"]
        and a["status"] == "ok"
        and not a["warmup"]
        and a["split"] != "confirm"
        and not set(a["qa_flags"]) & set(EXCLUSION_FLAGS)
    ]


def build_traces(run_dir: Path) -> dict[str, TimingTrace]:
    """Join key -> TimingTrace. Only timestamps, byte/token counts and the
    nominal length bin cross this boundary."""
    run_dir = Path(run_dir)
    wanted = {(a["attempt_key"], a["attempt"]): a for a in eligible_attempts(run_dir)}
    starts: dict[tuple, int] = {}
    content: dict[tuple, list[int]] = {}
    tokens: dict[tuple, int | None] = {}
    for e in runio.read_jsonl(run_dir / runio.EVENTS):
        key = (e["request_id"], e["attempt"])
        if key not in wanted:
            continue
        if e["kind"] == "request_start":
            starts[key] = e["t_ns"]
        elif (
            e["kind"] == "content_chunk"
            and (e.get("byte_count") or 0) > 0
            and e.get("content_channel") in TIMING_CHANNELS
        ):
            content.setdefault(key, []).append(e["t_ns"])
            tc = e.get("token_count")
            tokens[key] = None if tc is None or tokens.get(key, 0) is None else tokens.get(key, 0) + tc
    out = {}
    for key, a in wanted.items():
        out[a["attempt_key"]] = TimingTrace(
            t_start_ns=starts[key],
            content_t_ns=tuple(content.get(key, ())),
            input_len_nominal=a["length_bin"],
            output_tokens=_output_tokens(a, tokens.get(key)),
            input_tokens_measured=_input_tokens(a),
            nuisance=_nuisance(a),
        )
    return out


def _input_tokens(attempt: dict) -> int | None:
    v = (attempt.get("server_stats") or {}).get("prompt_eval_count")
    return v if isinstance(v, int) else None


def _nuisance(attempt: dict) -> tuple[tuple[str, float], ...]:
    hs = attempt.get("host_state") or {}
    vals = {
        "nui.cpu_pct": hs.get("cpu_pct"),
        "nui.mem_pct": hs.get("mem_pct"),
        "nui.on_battery": None if hs.get("on_battery") is None else float(hs["on_battery"]),
        "nui.gpu_temp_c": hs.get("gpu_temp_c"),
        "nui.gpu_sm_clock_mhz": hs.get("gpu_sm_clock_mhz"),
    }
    return tuple((k, float(v)) for k, v in vals.items() if isinstance(v, int | float))


def _output_tokens(attempt: dict, from_events: int | None) -> int | None:
    """Output length covariate: verified per-event token counts if available, else the
    server's aggregate (B1) eval_count. Never inferred from the number of chunks."""
    if attempt.get("content_tokens_from_events") is not None:
        return from_events
    stats = attempt.get("server_stats") or {}
    ec = stats.get("eval_count")
    return ec if isinstance(ec, int) else None


def featurize_run(run_dir: Path) -> list[dict]:
    rows = []
    for key, trace in sorted(build_traces(run_dir).items()):
        feats, missing = extract(trace)
        rows.append({"attempt_key": key, "features": feats, "missing": missing})
    return rows
