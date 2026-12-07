"""Constraint-aware full-factorial enumeration and blocked randomized planning."""

from __future__ import annotations

import itertools
import random
from dataclasses import dataclass, field

import numpy as np

from chronotrace.hashing import sha256_obj, stable_int
from chronotrace.protocol.models import Constraint, FactorRole, Protocol

Cell = dict[str, str]


def _satisfies(cell: Cell, c: Constraint) -> bool:
    if c.kind == "excludes":
        return not all(cell.get(k) == v for k, v in c.when.items())
    if c.kind == "requires":
        if all(cell.get(k) == v for k, v in c.when.items()):
            return all(cell.get(k) in allowed for k, allowed in c.require.items())
        return True
    if c.kind == "allowed_tuple":
        return [cell.get(f) for f in c.factors] in c.tuples
    raise ValueError(f"unknown constraint kind {c.kind!r}")  # unreachable: enum-validated


def design_factors(protocol: Protocol):
    """Factors crossed in the cell grid (block factors are handled by the planner)."""
    return [f for f in protocol.factors if f.role != FactorRole.block]


def enumerate_cells(protocol: Protocol) -> tuple[list[Cell], list[Cell]]:
    """Return (valid_cells, excluded_cells) in deterministic order."""
    factors = design_factors(protocol)
    valid: list[Cell] = []
    excluded: list[Cell] = []
    for combo in itertools.product(*[f.levels for f in factors]):
        cell = {f.id: lvl for f, lvl in zip(factors, combo, strict=True)}
        (valid if all(_satisfies(cell, c) for c in protocol.constraints) else excluded).append(cell)
    return valid, excluded


@dataclass
class Identifiability:
    rank: int
    n_params: int
    aliased_pairs: list[tuple[str, str]] = field(default_factory=list)
    missing_target_levels: dict[str, list[str]] = field(default_factory=dict)
    constant_targets: list[str] = field(default_factory=list)

    @property
    def full_rank(self) -> bool:
        return self.rank == self.n_params


def main_effects_matrix(cells: list[Cell], factor_ids: list[str], levels: dict[str, list[str]]):
    """Treatment-coded main-effects design matrix (intercept + k-1 columns per factor)."""
    cols = 1 + sum(max(len(levels[f]) - 1, 0) for f in factor_ids)
    X = np.zeros((len(cells), cols))
    X[:, 0] = 1.0
    for i, cell in enumerate(cells):
        j = 1
        for f in factor_ids:
            for lvl in levels[f][1:]:
                X[i, j] = 1.0 if cell[f] == lvl else 0.0
                j += 1
    return X


def check_identifiability(protocol: Protocol, cells: list[Cell]) -> Identifiability:
    factors = [f for f in design_factors(protocol) if len(f.levels) > 1]
    levels = {f.id: f.levels for f in factors}
    ids = [f.id for f in factors]
    if not cells:
        return Identifiability(rank=0, n_params=1)
    X = main_effects_matrix(cells, ids, levels)
    rank = int(np.linalg.matrix_rank(X))
    out = Identifiability(rank=rank, n_params=X.shape[1])

    for f in protocol.factors:
        if f.role != FactorRole.target:
            continue
        present = {c.get(f.id) for c in cells}
        missing = [lvl for lvl in f.levels if lvl not in present]
        if missing:
            out.missing_target_levels[f.id] = missing
        if len(present) < 2:
            out.constant_targets.append(f.id)

    # Deterministic aliasing: level of A determines level of B and vice versa.
    for a, b in itertools.combinations(ids, 2):
        fwd: dict[str, set[str]] = {}
        back: dict[str, set[str]] = {}
        for c in cells:
            fwd.setdefault(c[a], set()).add(c[b])
            back.setdefault(c[b], set()).add(c[a])
        if (
            len(fwd) > 1
            and all(len(v) == 1 for v in fwd.values())
            and all(len(v) == 1 for v in back.values())
        ):
            out.aliased_pairs.append((a, b))
    return out


# --------------------------------------------------------------------------- planner


@dataclass(frozen=True)
class PlanRow:
    order: int
    attempt_key: str
    block: int
    cell: dict[str, str]
    prompt_family: str
    length_bin: int
    repeat: int
    warmup: bool
    split: str  # train | test | confirm | warmup

    def to_json(self) -> dict:
        return {
            "order": self.order,
            "attempt_key": self.attempt_key,
            "block": self.block,
            "cell": self.cell,
            "prompt_family": self.prompt_family,
            "length_bin": self.length_bin,
            "repeat": self.repeat,
            "warmup": self.warmup,
            "split": self.split,
        }


def cell_key(cell: Cell) -> str:
    return "|".join(f"{k}={cell[k]}" for k in sorted(cell))


def whole_plot_levels(protocol: Protocol, valid: list[Cell]) -> list[str | None]:
    wpf = protocol.design.whole_plot_factor
    if wpf is None:
        return [None]
    f = protocol.factor(wpf)
    present = {c[wpf] for c in valid}
    return [lvl for lvl in (f.levels if f else []) if lvl in present]


def planned_counts(protocol: Protocol) -> dict[str, int]:
    valid, excluded = enumerate_cells(protocol)
    per_block = len(valid) * len(protocol.prompt_families()) * protocol.design.repeats
    measured = per_block * protocol.design.blocks
    n_plots = len(whole_plot_levels(protocol, valid)) if valid else 0
    warmups = protocol.design.warmup_requests_per_block * protocol.design.blocks * n_plots
    return {
        "valid_cells": len(valid),
        "excluded_cells": len(excluded),
        "prompts": len(protocol.prompt_families()),
        "per_block": per_block,
        "whole_plots_per_block": n_plots,
        "measured_attempts": measured,
        "warmup_attempts": warmups,
        "total_planned_attempts": measured + warmups,
    }


def build_plan(protocol: Protocol, assign_split) -> list[PlanRow]:
    """Blocked randomized plan. Every block contains every valid cell x prompt x
    repeat exactly once; order within a block is a seeded permutation.

    With ``design.whole_plot_factor`` the block is a split plot: whole-plot levels
    are visited in seeded random order as contiguous sub-blocks, each with its own
    warm-ups, and units are randomized within each sub-block.

    ``assign_split(block, cell, prompt_family) -> str`` is supplied by
    ``design.split`` so split assignment is fixed before any data exist.
    """
    valid, _ = enumerate_cells(protocol)
    phash = protocol.content_hash()
    fams = protocol.prompt_families()
    wpf = protocol.design.whole_plot_factor
    rows: list[PlanRow] = []
    order = 0
    for block in range(1, protocol.design.blocks + 1):
        rng = random.Random(stable_int(protocol.design.random_seed, "block", block))
        plots = whole_plot_levels(protocol, valid)
        if wpf is not None:
            rng.shuffle(plots)
        for wp in plots:
            plot_cells = valid if wp is None else [c for c in valid if c[wpf] == wp]
            units = [
                (cell, fam, rep)
                for cell in plot_cells
                for fam in fams
                for rep in range(1, protocol.design.repeats + 1)
            ]
            rng.shuffle(units)
            for w in range(protocol.design.warmup_requests_per_block):
                cell = plot_cells[rng.randrange(len(plot_cells))]
                fam = fams[rng.randrange(len(fams))]
                parts = [phash, "warmup", block, w] if wp is None else [phash, "warmup", block, wp, w]
                key = sha256_obj(parts)[:20]
                rows.append(PlanRow(order, key, block, dict(cell), fam, _bin(fam), 0, True, "warmup"))
                order += 1
            for cell, fam, rep in units:
                key = sha256_obj([phash, block, cell_key(cell), fam, rep])[:20]
                split = assign_split(block, cell, fam)
                rows.append(PlanRow(order, key, block, dict(cell), fam, _bin(fam), rep, False, split))
                order += 1
    return rows


def _bin(prompt_family: str) -> int:
    return int(prompt_family.split("-")[0].removeprefix("len"))
