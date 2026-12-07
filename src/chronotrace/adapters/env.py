"""Host environment and resource snapshots (no hostnames, no secrets)."""

from __future__ import annotations

import platform
import shutil
import subprocess

GPU_FIELDS = (
    "name",
    "driver_version",
    "memory.total",
    "memory.used",
    "temperature.gpu",
    "clocks.sm",
    "clocks.mem",
    "utilization.gpu",
    "power.draw",
    "pstate",
)


def gpu_snapshot() -> list[dict] | None:
    """NVIDIA GPU state via a fixed nvidia-smi query (no shell). None if unavailable."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        out = subprocess.run(
            [exe, f"--query-gpu={','.join(GPU_FIELDS)}", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    gpus = []
    for line in out.strip().splitlines():
        vals = [v.strip() for v in line.split(",")]
        if len(vals) == len(GPU_FIELDS):
            gpus.append(dict(zip(GPU_FIELDS, vals, strict=True)))
    return gpus or None


def host_info() -> dict:
    return {
        "os": platform.system(),
        "os_release": platform.release(),
        "os_version": platform.version(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "wsl": "microsoft" in platform.release().lower(),
    }
