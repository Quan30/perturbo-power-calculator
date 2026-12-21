"""Experiment cost for a screen design: the scPower cost model (Schmid et al. 2021, ``budgetCalculation``).

Total cost = library preparation + sequencing, for 10x-style experiments (methods Eq. 4):

    C = ceil(n_cells / (cells_per_reaction * reactions_per_kit)) * kit_cost
      + ceil(n_cells * reads_per_cell / reads_per_flow_cell) * flow_cell_cost

The budget line uses the approximation without the ceilings ("back-solve from a fixed budget").
Default prices are US list prices checked on 26 Nov 2026: Chromium GEM-X Single Cell 3' Kit v4,
16 reactions, $27,575.58 (Government Scientific Source, 10x part 1000691; up to 20,000 cells per
reaction), and one NovaSeq X 25B flow cell, about $20,000 for about 25 billion reads (Dana-Farber
MBCF internal rate). Users should replace them with their own quotes.

Simulated depth is in UMIs per cell; reads per cell = UMIs per cell / (1 - sequencing saturation).
Pure Python; no Streamlit.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class CostParameters:
    kit_cost: float = 27_575.58           # USD, GEM-X 3' v4 kit, 16 reactions
    reactions_per_kit: int = 16
    cells_per_reaction: int = 20_000
    flow_cell_cost: float = 20_000.0      # USD, NovaSeq X 25B flow cell
    reads_per_flow_cell: float = 25e9
    saturation: float = 0.6

    @property
    def kit_capacity(self) -> int:
        return int(self.cells_per_reaction) * int(self.reactions_per_kit)


def reads_per_cell(umis_per_cell: float, saturation: float) -> float:
    if not 0 <= saturation < 1:
        raise ValueError("Sequencing saturation must be in [0, 1)")
    return float(umis_per_cell) / (1.0 - float(saturation))


def total_cells(cells_per_unit: float, n_units: float, units_per_cell: float) -> float:
    """Cells to load: every perturbation unit (guide) reaches ``cells_per_unit`` cells; each cell carries ``units_per_cell``."""
    if units_per_cell <= 0:
        raise ValueError("Guides per cell must be positive")
    return float(cells_per_unit) * float(n_units) / float(units_per_cell)


def experiment_cost(n_cells: float, umis_per_cell: float, params: CostParameters) -> dict:
    """Library preparation and sequencing cost (USD) of one experiment; Eq. 4 with ceilings."""
    reads = reads_per_cell(umis_per_cell, params.saturation)
    kits = math.ceil(n_cells / params.kit_capacity) if n_cells > 0 else 0
    flow_cells = math.ceil(n_cells * reads / params.reads_per_flow_cell) if n_cells > 0 else 0
    prep = kits * params.kit_cost
    seq = flow_cells * params.flow_cell_cost
    return {"n_cells": float(n_cells), "reads_per_cell": reads, "kits": kits, "flow_cells": flow_cells,
            "library_cost": prep, "sequencing_cost": seq, "cost": prep + seq}


def design_costs(designs: pd.DataFrame, *, n_units: float, units_per_cell: float, params: CostParameters,
                 cells_col: str = "cells_level", umis_col: str = "umis_per_cell") -> pd.DataFrame:
    """Add n_cells, reads_per_cell, kits, flow_cells, library_cost, sequencing_cost and cost to each design row."""
    rows = [experiment_cost(total_cells(c, n_units, units_per_cell), u, params)
            for c, u in zip(designs[cells_col].astype(float), designs[umis_col].astype(float))]
    costs = pd.DataFrame(rows)
    # the simulated grid has its own n_cells (cells in the simulated screen); the cost columns replace it
    return pd.concat([designs.drop(columns=[c for c in costs.columns if c in designs.columns]).reset_index(drop=True), costs], axis=1)


def budget_line(budget: float, umis: np.ndarray, *, n_units: float, units_per_cell: float,
                params: CostParameters) -> np.ndarray:
    """Largest cells per unit affordable at each UMIs-per-cell value (no ceilings; the iso-budget line)."""
    per_cell = (params.kit_cost / params.kit_capacity
                + np.asarray(umis, float) / (1 - params.saturation) * params.flow_cell_cost / params.reads_per_flow_cell)
    return budget * units_per_cell / (n_units * per_cell)


def best_under_budget(costed: pd.DataFrame, budget: float, power_col: str = "planted_recovery_mean") -> pd.Series | None:
    """Highest-power design whose cost fits the budget (ties: the cheaper one)."""
    affordable = costed.loc[costed["cost"] <= budget]
    if affordable.empty:
        return None
    return affordable.sort_values([power_col, "cost"], ascending=[False, True]).iloc[0]


def max_power_vs_budget(costed: pd.DataFrame, power_col: str = "planted_recovery_mean") -> pd.DataFrame:
    """Step curve: best reachable power as the budget grows (one row per design that raises the maximum)."""
    ordered = costed.sort_values("cost")
    best, rows = -np.inf, []
    for _, row in ordered.iterrows():
        if row[power_col] > best:
            best = row[power_col]
            rows.append({"budget": row["cost"], "max_power": best, "cells_level": row["cells_level"],
                         "umis_per_cell": row["umis_per_cell"]})
    return pd.DataFrame(rows)


def nice_budget(value: float) -> float:
    """Default budget shown to the user: rounded up to the next $10,000 (two significant digits below $10,000).

    One kit and one flow cell ($47,576) give the $50K of Figure 5 (Luca, 4 Dec 2026)."""
    if value <= 0:
        return 0.0
    if value >= 10_000:
        return math.ceil(value / 10_000) * 10_000.0
    scale = 10 ** (math.floor(math.log10(value)) - 1)
    return math.ceil(value / scale) * scale
