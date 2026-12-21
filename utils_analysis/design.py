"""The design shared by the three applications: original and recommended designs (meeting 2 Dec 2026, D07).

A design is (cells per guide or perturbation, sequencing depth as a multiple of the real screen's mean UMIs per
cell). *Original* is the real screen; *recommended* is the best simulated design within a budget on *Compare screen
designs* (highest average power; ties: the cheaper design). Pure functions; the Streamlit side is services/design.py.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from utils_analysis import cost as cost_model
from utils_analysis import fig6

# the screen-design simulations used for each dataset of the sidebar (as on Compare screen designs)
SCREEN_OF_DATASET = {"Gasperini": "gasperini_cis", "Replogle": "gwps_trans", "Replogle K562 essential": "gwps_trans"}
MAX_SIMULATED_CELLS = 2000      # 2,000 cells was simulated at the real depth only: left out of the design grid


def real_coverage(ref: dict) -> float:
    """Cells per guide (or perturbation) of the real screen: cells x guides per cell / guides."""
    return float(ref["n_cells"]) * float(ref["units_per_cell_mean"]) / float(ref["n_units"])


def element_designs(element_cells: float, screen_original_cells: float, rec: dict) -> dict:
    """Original and recommended design for one element or perturbation (Figure 5 rows 2-3, the locus and gene-set pages).

    Original = the element's own coverage in the real screen (rounded to whole cells), at the real depth. Recommended = the
    screen-wide recommended change applied to it: its cells times (recommended cells / the screen's original cells), at
    the recommended depth. It keeps the element's relative coverage; it is not optimised for this element."""
    orig = int(round(float(element_cells)))
    factor = float(rec["cells"]) / float(screen_original_cells)
    return {"original": {"cells": orig, "depth": 1.0}, "factor": factor,
            "recommended": {"cells": int(round(orig * factor)), "depth": float(rec["depth"])}}


def original_design(provenance: dict, screen: str) -> dict:
    ref = fig6.reference_screen(provenance, screen)
    return {"cells": real_coverage(ref), "depth": 1.0, "umis_per_cell": float(ref["mean_umis_per_cell"])}


def design_grid(data: dict, screen: str) -> pd.DataFrame:
    """The simulated designs of a screen with UMIs per cell and average power over all true effects."""
    ref = fig6.reference_screen(data["provenance"], screen)
    grid = data["grid"].loc[data["grid"]["screen"].eq(screen) & data["grid"]["cells_level"].lt(MAX_SIMULATED_CELLS)].copy()
    grid["umis_per_cell"] = (grid["depth"] * ref["mean_umis_per_cell"]).round(-2)
    pairs = fig6.eligible_pairs(data["pairs"], screen, 0.0)
    recovery = fig6.recovery_by_design(pairs)
    grid["planted_recovery_mean"] = [recovery.get((int(c), float(d)), np.nan) for c, d in zip(grid["cells_level"], grid["depth"])]
    return grid


def default_budget(costed: pd.DataFrame) -> float:
    """The page's starting budget: the cost of 200 cells per guide at the real depth, rounded up."""
    row = costed.loc[costed["cells_level"].eq(fig6.REFERENCE_CELLS) & np.isclose(costed["depth"], 1.0), "cost"]
    return float(cost_model.nice_budget(float(row.iloc[0]) if len(row) else float(costed["cost"].median())))


def recommend(data: dict, screen: str, *, budget: float | None = None,
              params: cost_model.CostParameters | None = None) -> dict | None:
    """The best simulated design within ``budget`` (default: the page's starting budget) at the real library size."""
    ref = fig6.reference_screen(data["provenance"], screen)
    params = params or cost_model.CostParameters()
    costed = cost_model.design_costs(design_grid(data, screen), n_units=int(ref["n_units"]),
                                     units_per_cell=float(round(ref["units_per_cell_mean"], 1)), params=params)
    budget = default_budget(costed) if budget is None else float(budget)
    best = cost_model.best_under_budget(costed, budget)
    if best is None:
        return None
    return {"cells": int(best["cells_level"]), "depth": float(best["depth"]), "umis_per_cell": float(best["umis_per_cell"]),
            "budget": budget, "cost": float(best["cost"]), "power": float(best["planted_recovery_mean"]),
            "source": "the starting budget"}


def snap_cells(value: float, options) -> int:
    """Nearest allowed cell number on a log scale."""
    options = np.asarray(sorted(options), float)
    return int(options[np.argmin(np.abs(np.log(options) - np.log(max(float(value), 1e-9))))])


def snap_depth(value: float, options) -> float:
    options = np.asarray(sorted(options), float)
    return float(options[np.argmin(np.abs(np.log(options) - np.log(max(float(value), 1e-9))))])
