#!/usr/bin/env python
"""Vignette 3 (Analysis 3): how many true effects would a whole screen find, and which design fits a budget?

Default: the Gasperini enhancer screen at 200 cells per guide and the real depth, the web page's
default budget and US list prices (scPower cost function). Writes the design summary, power curves,
the cells x depth heatmap with the budget boundary (Figure 6b), max power vs budget (Figure 6c),
expression quintiles (as the app's page and Figure 5c), the per-pair power at the design, and summary.json.

    python scripts/vignettes/a3_screen_design.py --out vignette_outputs/a3
    python scripts/vignettes/a3_screen_design.py --screen gwps_trans --budget 400000
    python scripts/vignettes/a3_screen_design.py --config figure5 --out vignette_outputs/figure5/a3   # Figure 5b-d

With --config, the screen, budget and expression groups come from configs/<name>.json and the original/recommended
designs from utils_analysis.figure5_example (as the figure and the app); design_costs.csv, pair_power_both_designs.csv,
expression_groups_both_designs.csv and power_vs_effect_size.csv are Figure 5b-d's source tables.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from _common import REPO, out_dir, report, write_figure, write_summary, write_table

from services import charts  # noqa: E402
from utils_analysis import cost as cost_model  # noqa: E402
from utils_analysis import fig6  # noqa: E402


def main() -> None:
    d = cost_model.CostParameters()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="vignette_outputs/a3_screen_design")
    p.add_argument("--screen", choices=[*fig6.SCREENS, fig6.USER_SCREEN], default="gasperini_cis")
    p.add_argument("--simulation", default=None,
                   help="calculator/ folder written by scripts/simulate_screen.py (your own screen); implies --screen user_screen")
    p.add_argument("--cells", type=int, default=None, help="cells per guide (Gasperini) or per target (GWPS); default 200 or the middle level")
    p.add_argument("--depth", type=float, default=1.0, help="multiple of the real screen's mean UMIs per cell (0.5-4)")
    p.add_argument("--target-power", type=float, default=0.8)
    p.add_argument("--min-umis", type=float, default=0.0, help="count only true effects on genes with at least this many UMIs per cell")
    p.add_argument("--budget", type=float, default=None, help="USD; default = the page's default")
    p.add_argument("--units", type=int, default=None, help="guides (Gasperini) or perturbations (GWPS); default = real screen")
    p.add_argument("--units-per-cell", type=float, default=None, help="default = real screen")
    p.add_argument("--kit-cost", type=float, default=d.kit_cost)
    p.add_argument("--reactions-per-kit", type=int, default=d.reactions_per_kit)
    p.add_argument("--cells-per-reaction", type=int, default=d.cells_per_reaction)
    p.add_argument("--flow-cell-cost", type=float, default=d.flow_cell_cost)
    p.add_argument("--reads-per-flow-cell", type=float, default=d.reads_per_flow_cell)
    p.add_argument("--saturation", type=float, default=d.saturation)
    p.add_argument("--config", default=None,
                   help="named configuration (configs/<name>.json, e.g. figure5): the paper's example, for its original and "
                        "recommended designs; overrides the settings above")
    a = p.parse_args()
    folder = out_dir(a.out)
    cfg = None
    if a.config:
        from utils_analysis import figure5_example as fx
        cfg = fx.load(a.config)
        a.screen, a.simulation = cfg["screen_design"]["screen"], None
        a.budget, a.min_umis = float(cfg["screen_design"]["budget_usd"]), float(cfg["screen_design"]["min_umis"])
        a.target_power = float(cfg["target_power"])

    if a.simulation:
        a.screen = fig6.USER_SCREEN
        data = fig6.load_user(a.simulation)
    else:
        data = fig6.load(REPO / "artifacts")
    ref = fig6.reference_screen(data["provenance"], a.screen)
    grid = data["grid"].loc[data["grid"]["screen"].eq(a.screen)].copy()
    if not a.simulation:   # as on the page: 2,000 cells (simulated at the real depth only) is left out
        grid = grid.loc[grid["cells_level"].lt(2000)]
        data["pairs"] = data["pairs"].loc[~(data["pairs"]["screen"].eq(a.screen) & data["pairs"]["cells_level"].ge(2000))]
    grid["umis_per_cell"] = (grid["depth"] * ref["mean_umis_per_cell"]).round(-2)
    unit = str(grid["cells_unit"].iloc[0])
    levels = sorted(grid["cells_level"].astype(int).unique())
    ref_cells = fig6.REFERENCE_CELLS if fig6.REFERENCE_CELLS in levels else levels[len(levels) // 2]
    a.cells = a.cells or ref_cells
    sdes = fx.screen_designs(cfg, data) if cfg else None
    if sdes:                         # the original design (its nearest grid design) is the detailed design
        a.cells, a.depth = sdes["original_grid"]
    pairs = fig6.eligible_pairs(data["pairs"], a.screen, a.min_umis)
    n_eligible = int(pairs.drop_duplicates(["element", "gene_id"]).shape[0])
    rec = fig6.recovery_by_design(pairs)
    grid["planted_recovery_mean"] = [rec.get((int(c), float(d)), np.nan) for c, d in zip(grid["cells_level"], grid["depth"])]
    row = fig6.point_summary(grid, a.screen, a.cells, a.depth)
    powered = fig6.fraction_powered(pairs, a.screen, a.target_power, depth=a.depth, cells=a.cells).iloc[0]
    umis = float(row["umis_per_cell"])

    write_table(grid.drop(columns=["screen"]).sort_values(["depth", "cells_level"]), folder, "designs")
    at_design = fig6.pairs_at(pairs, a.screen, a.cells, a.depth)
    write_table(at_design, folder, "pair_power_at_design")
    color = charts.SCREEN_COLORS.get(a.screen, charts.SINGLE)
    write_figure(charts.band_curves_chart([{"name": "true effects found", "frame": fig6.cells_curve(grid, a.screen, a.depth), "color": color}],
                                          "cells_level", unit.capitalize(), y_col="planted_recovery_mean", ylabel="True effects found",
                                          unit=unit, lo_col=None, hi_col=None, current_x=a.cells), folder, "power_vs_cells")
    dcurve = fig6.depth_curve(grid, a.screen, a.cells)
    if len(dcurve) > 1:
        write_figure(charts.band_curves_chart([{"name": "true effects found", "frame": dcurve, "color": color}], "umis_per_cell",
                                              "Mean UMIs per cell", y_col="planted_recovery_mean", ylabel="True effects found",
                                              unit="UMIs per cell", lo_col=None, hi_col=None, x_format=",.0f", current_x=umis),
                     folder, "power_vs_depth")
    n_groups = int(cfg["screen_design"]["expression_groups"]) if cfg else 5          # quintiles, as the app's page and Figure 5c
    colors = {4: charts.QUARTILE_COLORS, 5: charts.QUINTILE_COLORS}.get(n_groups, {})
    quart, edges = fig6.quartile_curves(pairs, a.screen, a.depth, n=n_groups)
    write_figure(charts.band_curves_chart([{"name": q, "frame": quart[q], "color": colors.get(q, color)} for q in quart],
                                          "cells_level", unit.capitalize(), y_col="recovery", ylabel="True effects found", unit=unit,
                                          lo_col=None, hi_col=None, current_x=a.cells), folder, "power_by_expression_quintile")

    target_pct = f"{a.target_power:.0%}"
    reliable = fig6.fraction_powered(pairs, a.screen, a.target_power, depth=a.depth)
    write_table(reliable, folder, "found_reliably_vs_cells")
    write_figure(charts.band_curves_chart([{"name": "effects found reliably", "frame": reliable, "color": color}], "cells_level",
                                          unit.capitalize(), y_col="fraction_powered", ylabel=f"Found in >= {target_pct} of screens",
                                          unit=unit, lo_col=None, hi_col=None, current_x=a.cells), folder, "found_reliably_vs_cells")
    by_depth = fig6.fraction_powered(pairs, a.screen, a.target_power, depth=None, cells=a.cells)
    by_depth["umis_per_cell"] = (by_depth["depth"] * ref["mean_umis_per_cell"]).round(-2)
    write_table(by_depth, folder, "found_reliably_vs_depth")
    if len(by_depth) > 1:
        write_figure(charts.band_curves_chart([{"name": "effects found reliably", "frame": by_depth, "color": color}], "umis_per_cell",
                                              "Mean UMIs per cell", y_col="fraction_powered", ylabel=f"Found in >= {target_pct} of screens",
                                              unit="UMIs per cell", lo_col=None, hi_col=None, x_format=",.0f", current_x=umis),
                     folder, "found_reliably_vs_depth")
    by_expr = fig6.powered_by_expression(at_design, a.target_power)
    write_table(by_expr, folder, "found_reliably_by_expression")
    write_figure(charts.band_curves_chart([{"name": "effects found reliably", "frame": by_expr, "color": color}], "median_umis",
                                          "Expression of the affected gene (mean UMIs per cell)", y_col="fraction_powered",
                                          ylabel=f"Found in >= {target_pct} of screens", unit="UMIs per cell", lo_col=None, hi_col=None,
                                          x_format=".3g"), folder, "found_reliably_by_expression")
    write_figure(charts.power_histogram_chart(at_design["pair_power"], a.target_power), folder, "pair_power_distribution")

    params = cost_model.CostParameters(kit_cost=a.kit_cost, reactions_per_kit=a.reactions_per_kit,
                                       cells_per_reaction=a.cells_per_reaction, flow_cell_cost=a.flow_cell_cost,
                                       reads_per_flow_cell=a.reads_per_flow_cell, saturation=a.saturation)
    n_units = a.units or int(ref["n_units"])
    per_cell = a.units_per_cell or float(round(ref["units_per_cell_mean"], 1))
    costed = cost_model.design_costs(grid, n_units=n_units, units_per_cell=per_cell, params=params)
    reference_cost = float(costed.loc[costed["cells_level"].eq(ref_cells) & np.isclose(costed["depth"], 1.0), "cost"].iloc[0])
    budget = a.budget if a.budget is not None else float(cost_model.nice_budget(reference_cost))
    costed["affordable"] = costed["cost"] <= budget
    best = cost_model.best_under_budget(costed, budget)
    write_table(costed.drop(columns=["screen"]), folder, "design_costs")
    write_figure(charts.budget_heatmap_chart(costed, unit=unit, best=None if best is None else (best["cells_level"], best["umis_per_cell"])),
                 folder, "budget_heatmap")
    write_figure(charts.budget_power_chart(cost_model.max_power_vs_budget(costed), budget=budget), folder, "max_power_vs_budget")
    if sdes:                         # the figure's tables at the original and recommended designs (Figure 5b-d)
        from utils_analysis.engines import default_engine
        rec = sdes["recommended"]
        at = {"original": fig6.pairs_at(pairs, a.screen, *sdes["original_grid"]),
              "recommended": fig6.pairs_at(pairs, a.screen, rec["cells"], rec["depth"])}
        write_table(pd.concat([at["original"].assign(design="original"), at["recommended"].assign(design="recommended")]),
                    folder, "pair_power_both_designs")
        write_table(fig6.expression_quantile_table(at, int(cfg["screen_design"]["expression_groups"])), folder,
                    "expression_groups_both_designs")
        write_table(fig6.effect_size_curve({"original": (at["original"], *sdes["original_grid"]),
                                            "recommended": (at["recommended"], rec["cells"], rec["depth"])},
                                           default_engine("gasperini")), folder, "power_vs_effect_size")

    summary = {"design": fig6.design_label(a.cells, umis, unit), "true_effects_found": float(row["planted_recovery_mean"]),
               f"effects_found_in_at_least_{a.target_power:.0%}_of_screens": float(powered["fraction_powered"]),
               "median_pair_power": float(powered["median_pair_power"]), "false_positive_rate_p05": float(row["null_element_fpr_p05"]),
               "budget_usd": budget}
    if best is not None:
        summary["best_design_within_budget"] = {"design": fig6.design_label(int(best["cells_level"]), best["umis_per_cell"], unit),
                                                "true_effects_found": float(best["planted_recovery_mean"]), "cost_usd": float(best["cost"]),
                                                "cells_to_load": float(best["n_cells"]), "kits": int(best["kits"]),
                                                "flow_cells": int(best["flow_cells"])}
    from _common import file_sha256
    gprov = data["provenance"]["grids"][a.screen]
    summary["denominator"] = (f"{n_eligible} of {gprov.get('planted_pairs')} simulated true effects"
                              + (f" (genes with >= {a.min_umis:g} UMIs per cell)" if a.min_umis > 0 else ""))
    provenance = {"config": fx.provenance(cfg) if cfg else None,
                  "designs": ({"original": sdes["original_grid"], "recommended": [sdes["recommended"]["cells"], sdes["recommended"]["depth"]]}
                              if sdes else None),
                  "simulations": {"run_folders": gprov.get("run_folders", [gprov.get("run_folder")]),
                                  "perturbo": data["provenance"].get("perturbo"), "replicates": gprov.get("replicates"),
                                  "bh_denominator": gprov.get("bh_denominator"), "lfc": gprov.get("lfc"),
                                  "reference_screen": gprov.get("reference_screen")},
                  "artifacts": ({name: file_sha256(Path(a.simulation) / name) for name in ("screen_grid_summary.csv", "screen_pair_power.parquet")}
                                if a.simulation else
                                {name: file_sha256(REPO / "artifacts" / name) for name in ("fig6_rc12_grid_summary.csv", "fig6_rc12_pair_power.parquet")}),
                  "budget_objective": "mean share of true effects found per screen, among the simulated designs only"}
    write_summary(summary, folder, vignette="a3_screen_design", settings=vars(a), provenance=provenance)
    label = data["provenance"]["grids"][a.screen].get("label") or fig6.SCREENS.get(a.screen, a.screen)
    lines = [f"{label} at {summary['design']}: {summary['true_effects_found']:.1%} of true effects found per screen."]
    if best is not None:
        lines.append(f"Best design within ${budget:,.0f}: {summary['best_design_within_budget']['design']} "
                     f"({best['planted_recovery_mean']:.0%}, ${best['cost']:,.0f}).")
    report(folder, lines)


if __name__ == "__main__":
    main()
