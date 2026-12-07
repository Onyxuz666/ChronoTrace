"""Per-attempt host state (nuisance covariates), sampled outside the timed window.

CPU load is the system-wide average over the attempt (psutil counter reset just
before the request). GPU values come from one fixed nvidia-smi query afterwards.
Nothing identifying (hostnames, users, process names) is recorded.
"""

from __future__ import annotations

import psutil

from chronotrace.adapters.env import gpu_snapshot


def _num(v) -> float | None:
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


class HostSampler:
    def begin(self) -> None:
        psutil.cpu_percent(interval=None)  # reset the counter; next call averages since now

    def end(self) -> dict:
        state: dict = {
            "cpu_pct": psutil.cpu_percent(interval=None),
            "mem_pct": psutil.virtual_memory().percent,
            "on_battery": None,
            "battery_pct": None,
        }
        try:
            bat = psutil.sensors_battery()
        except (AttributeError, NotImplementedError, OSError):
            bat = None
        if bat is not None:
            state["on_battery"] = not bat.power_plugged if bat.power_plugged is not None else None
            state["battery_pct"] = bat.percent
        gpus = gpu_snapshot()
        g = gpus[0] if gpus else {}
        state.update(
            {
                "gpu_temp_c": _num(g.get("temperature.gpu")),
                "gpu_sm_clock_mhz": _num(g.get("clocks.sm")),
                "gpu_util_pct": _num(g.get("utilization.gpu")),
                "gpu_power_w": _num(g.get("power.draw")),
                "gpu_pstate": g.get("pstate"),
            }
        )
        return state
