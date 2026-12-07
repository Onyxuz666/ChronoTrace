from __future__ import annotations

import copy
from pathlib import Path

import pytest
import yaml

from chronotrace.protocol.models import Protocol

ROOT = Path(__file__).resolve().parents[1]


def load_cfg(name: str = "smoke.yaml") -> dict:
    return yaml.safe_load((ROOT / "configs" / name).read_text())


def patch(data: dict, **changes) -> dict:
    """Return a deep copy with dotted-path keys replaced, e.g. patch(d, **{'budget.max_requests': 5})."""
    d = copy.deepcopy(data)
    for path, value in changes.items():
        cur = d
        keys = path.split(".")
        for k in keys[:-1]:
            cur = cur[int(k)] if isinstance(cur, list) else cur.setdefault(k, {})
        last = keys[-1]
        if isinstance(cur, list):
            cur[int(last)] = value
        else:
            cur[last] = value
    return d


@pytest.fixture
def smoke_cfg() -> dict:
    return load_cfg()


@pytest.fixture
def smoke_protocol(smoke_cfg) -> Protocol:
    return Protocol.model_validate(smoke_cfg)


@pytest.fixture
def small_cfg(smoke_cfg) -> dict:
    """Faster variant for runner tests."""
    return patch(
        smoke_cfg,
        **{
            "workload.prompts_per_bin": 1,
            "design.repeats": 1,
            "design.blocks": 3,
            "splits.heldout_blocks": [3],
            "workload.max_output_tokens": 48,
        },
    )
