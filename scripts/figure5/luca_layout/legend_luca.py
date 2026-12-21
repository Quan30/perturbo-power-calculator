#!/usr/bin/env python
"""Legend for Figure 5 in Luca's Letter layout (Figure5_legend_luca.md), from the same data as make_figure5.py.

Uses make_figure5.write_legend(layout="luca"): counts and the share of true effects from the 200 vs 500 comparison
(compare_200_500.py output), all four effect-size anchors with the model's values, and the fitted baseline expression of
panel f. Run with the perturbo-rc12 python (a minute; it recomputes the figure's data, not the figure):

    legend_luca.py --comparison <figure5_draft>/comparison_200_500 --out <figure5_luca>/Figure5_legend_luca.md
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import make_figure5 as mf  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--comparison", type=Path, required=True, help="compare_200_500.py output folder")
    parser.add_argument("--x952", type=Path, default=mf.ART / "gasperini_rc13_x952_effects.csv.gz")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    sd = mf.screen_design_data(budget=mf.BUDGET)
    ld = mf.locus_data(sd)
    gd = mf.gene_set_data(sd, args.x952)
    ld["depth_umis"] = gd["depth_umis"] = float(sd["ref"]["mean_umis_per_cell"])
    counts = json.loads((args.comparison / "simulation_counts.json").read_text())["500-pair grid"]
    comparison = pd.read_csv(args.comparison / "average_power_by_design.csv")
    mf.write_legend(args.out, sd, ld, gd, layout="luca", counts=counts, comparison=comparison,
                    model_check=mf.read_model_check(args.comparison.parent),   # figure5_draft/validation_gene_set_model
                    same_rule=mf.read_same_rule(args.comparison.parent))        # figure5_draft/validation_cis_model_same_rule
    # panel d: the direct simulations next to the model curve at the same effects (Luca's checklist, point 5)
    cu, rows = sd["effect_curve"], []
    anchors_tab = pd.read_csv(mf.ART / "fig6_rc12_effect_anchors.csv")
    anchors_tab = anchors_tab.loc[anchors_tab["screen"].eq(sd["screen"])]
    where = {"original": sd["orig_grid"], "recommended": (sd["rec"]["cells"], sd["rec"]["depth"])}
    for design, pts in (sd.get("anchors") or {}).items():
        c = cu.loc[cu["design"].eq(design)]
        cells, depth = where[design]
        here = anchors_tab.loc[anchors_tab["cells_level"].eq(int(cells)) & np.isclose(anchors_tab["depth"], float(depth))]
        for eff, val in pts:
            model = float(np.interp(eff, c["effect_percent"], c["mean_power"]))
            se = here.loc[np.isclose(here["effect_percent"], eff), "planted_recovery_mc_se"]
            rows.append({"design": design, "effect_percent": eff, "simulated_power": val,
                         "simulated_mc_se": float(se.iloc[0]) if len(se) else np.nan, "model_power": model,
                         "abs_difference_points": round(100 * abs(val - model), 2),
                         "simulated": "PerTurbo 2.0.0rc12, BH q < 0.1 over the candidate family",
                         "model": f"rc13 cis model, fixed p <= {sd['p_cutoff']:.3g}"})
    src = args.out.parent / "source_data"
    src.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(src / "d_anchors_vs_model.csv", index=False)
    print(f"[legend] {args.out}; {src / 'd_anchors_vs_model.csv'}")


if __name__ == "__main__":
    main()
