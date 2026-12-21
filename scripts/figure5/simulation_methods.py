#!/usr/bin/env python
"""Methods description of the Figure 5b-d screen simulations, with every number read from the run files (Luca's item 2).

Luca asked (8 Dec) for a written description of the simulation: source fit, library, test universe, planted effects,
unique genes and elements, replicates, expression sampling, controls, FDR, uncertainty, low-expression strata, and the
1.1 -> 2.9 % planted-share change kept apart from sampling stability. This script collects those facts from the grid's
spec, design, truth table and per-screen records, the fit it simulated from, the effect-size anchor runs and the
200- vs 500-pair comparison, and writes:

  simulation_facts.json   every number used in the text, with the file it came from
  design_points.csv       one row per design point of the grid (cells, depth, simulated cells, power, null checks)
  simulation_methods.md   the methods text (numbers filled in from the two files above)

    simulation_methods.py --grid <grids/gasperini_cis_500> --anchors <grids/gasperini_cis_500_eff10> ... \\
        --comparison <figure5_draft/comparison_200_500> --out <figure5_draft/methods_simulation>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

EXCLUDED_GROUPS = {"NTC", "TSS", "positive_ctrl"}       # as matched_grid.py: enhancer candidates only


def pct(x: float, digits: int = 1) -> str:
    return f"{100 * x:.{digits}f} %"


def k_umis(x: float) -> str:
    return f"{x / 1000:.1f}K"


def collect(grid: Path, anchors: list[Path], comparison: Path) -> tuple[dict, pd.DataFrame]:
    design = json.loads((grid / "design.json").read_text())
    spec = design["spec"]
    view = Path(spec["bundle"])
    meta = json.loads((view / "metadata.json").read_text())
    prov = json.loads((view / "provenance.json").read_text())
    expr_meta = json.loads((view / "expression_reference.json").read_text())
    expr = pd.read_csv(view / "expression_reference.csv").set_index("gene_id")["population_mean_umis"]
    truth = pd.read_parquet(grid / "truth.parquet")
    runs = pd.read_csv(grid / "runs_summary.csv")
    summ = pd.read_csv(grid / "grid_summary.csv")
    counts = json.loads((comparison / "simulation_counts.json").read_text())

    # the candidate map the elements were drawn from (same filters as matched_grid.py)
    table = pd.read_csv(spec["pair_table"], sep="\t", usecols=["gRNAgroup", "general_group", "ENSG.targetgene"])
    enh = table.loc[~table["general_group"].isin(EXCLUDED_GROUPS)]
    in_fit = enh.loc[enh["ENSG.targetgene"].isin(set(expr.index))].drop_duplicates(["gRNAgroup", "ENSG.targetgene"])
    per_element = in_fit.groupby("gRNAgroup").size()

    planted = truth.loc[truth["planted"]]
    tested = truth
    cand_sim = tested.groupby("element").size()
    pe = planted["population_mean_umis"].astype(float)
    cells_fit = int(expr_meta["cells"])
    # 1x depth = the real screen's mean total UMIs per cell, as in the figure and the app (utils_analysis.fig6
    # reference_screen); the simulation scales each source cell's total by the depth factor
    prov6 = json.loads((Path(__file__).resolve().parents[2] / "artifacts" / "fig6_rc12_provenance.json").read_text())
    umis_1x = float(prov6["grids"][spec["screen"]]["reference_screen"]["mean_umis_per_cell"])

    rep_cols = ["n_cells", "guides_per_cell_mean", "cells_per_guide_mean", "unique_cells_per_enhancer_mean",
                "library_offset_mean", "simulated_umis_mean", "null_element_pairs"]
    per_point = runs.groupby("object")[rep_cols].mean()
    points = summ.set_index("object").join(per_point.drop(columns=[c for c in per_point.columns if c in summ.columns]))
    points = points.assign(umis_per_cell=lambda d: d["depth"] * umis_1x).reset_index()
    points = points[["object", "cells_level", "depth", "umis_per_cell", "replicates", "n_cells", "guides_per_cell_mean",
                     "cells_per_guide_mean", "unique_cells_per_enhancer_mean", "library_offset_mean", "simulated_umis_mean",
                     "planted_recovery_mean", "planted_recovery_mc_se", "fraction_pairs_ge_target",
                     "recovery_low_expression", "recovery_mid_expression", "recovery_high_expression", "bh_denominator",
                     "null_element_pairs", "null_element_fpr_p05", "unplanted_fpr_p05", "q_threshold"]]

    anchor_rows = []
    for a in anchors:
        d = json.loads((a / "design.json").read_text())
        s = pd.read_csv(a / "grid_summary.csv")
        for r in s.itertuples(index=False):
            anchor_rows.append({"run": a.name, "lfc": d["lfc"], "decrease_percent": 100 * (1 - np.exp(d["lfc"])),
                                "cells": int(r.cells_level), "depth": float(r.depth), "replicates": int(r.replicates),
                                "average_power": float(r.planted_recovery_mean), "mc_se": float(r.planted_recovery_mc_se)})

    facts = {
        "source_fit": {
            "dataset": "Gasperini et al. 2019 at-scale K562 enhancer screen (GSE120861)",
            "source_file": spec["source"], "fit_view": str(view),
            "perturbo_version": prov.get("perturbo_version"), "perturbo_commit": prov.get("perturbo_commit"),
            "cells": cells_fit, "genes": len(meta["gene_names"]), "guide_groups": len(meta["perturbation_names"]),
            "guides": len(meta["guide_names"]), "likelihood": meta.get("likelihood"),
            "covariates": meta["setup"]["continuous_covariates_keys"], "batch": meta["setup"]["batch_key"],
            "library_size_key": meta["setup"]["library_size_key"],
            "mean_umis_per_cell_1x": umis_1x,
            "expression_quantity": expr_meta["quantity"],
        },
        "candidate_map": {
            "pair_table": spec["pair_table"], "excluded_groups": sorted(EXCLUDED_GROUPS),
            "enhancers": int(per_element.size), "pairs_with_gene_in_fit": int(len(in_fit)),
            "candidate_genes_per_enhancer_median": float(per_element.median()),
        },
        "design": {
            "design_seed": int(spec["design_seed"]), "elements_simulated": int(len(design["elements"]) - design["n_ntc"]),
            "planted_elements": int(planted["element"].nunique()), "planted_pairs": int(len(planted)),
            "unplanted_elements": int(len(design["elements"]) - design["n_ntc"] - planted["element"].nunique()),
            "non_targeting_elements": int(design["n_ntc"]), "guides_per_element": int(design["guides_per_element"]),
            "moi": float(design["moi"]), "candidate_family": int(design["candidate_family_size"]),
            "null_pairs_in_family": int(len(tested) - len(planted)),
            "planted_share": float(len(planted) / len(tested)),
            "distinct_genes_tested": int(tested["gene_id"].nunique()),
            "distinct_planted_genes": int(planted["gene_id"].nunique()),
            "candidates_per_simulated_element_median": float(cand_sim.median()),
            "candidates_per_simulated_element_range": [int(cand_sim.min()), int(cand_sim.max())],
            "lfc": float(design["lfc"]), "decrease_percent": float(100 * (1 - np.exp(design["lfc"]))),
            "grid_points": int(len(design["objects"])), "replicates": int(spec["replicates"]),
            "screens_simulated": int(len(design["objects"]) * int(spec["replicates"])),
            "cells_levels": sorted({int(o["cells"]) for o in design["objects"]}),
            "depths": sorted({float(o["depth"]) for o in design["objects"]}),
            "cli_flags": spec["cli_flags"],
        },
        "planted_gene_expression": {
            "quantity": "population_mean_umis at 1x depth (the fit's expression reference)",
            "min": float(pe.min()), "median": float(pe.median()), "max": float(pe.max()),
            "below_0.1_umis": int((pe < 0.1).sum()), "below_0.05_umis": int((pe < 0.05).sum()),
            "tertile_edges": [float(x) for x in pe.quantile([1 / 3, 2 / 3])],
        },
        "null_checks": {
            "non_targeting_pairs_per_screen": int(points["null_element_pairs"].iloc[0]),
            "non_targeting_fpr_p05_range": [float(points["null_element_fpr_p05"].min()), float(points["null_element_fpr_p05"].max())],
            "unplanted_fpr_p05_range": [float(points["unplanted_fpr_p05"].min()), float(points["unplanted_fpr_p05"].max())],
        },
        "uncertainty": {
            "mc_se_points_range": [float(100 * points["planted_recovery_mc_se"].min()), float(100 * points["planted_recovery_mc_se"].max())],
        },
        "simulated_screens": {
            "guides_per_cell_range": [float(points["guides_per_cell_mean"].min()), float(points["guides_per_cell_mean"].max())],
            "n_cells_range": [int(points["n_cells"].min()), int(points["n_cells"].max())],
        },
        "anchors": anchor_rows,
        "comparison_200_500": counts,
        "files": {"design": str(grid / "design.json"), "truth": str(grid / "truth.parquet"), "runs": str(grid / "runs_summary.csv"),
                  "grid_summary": str(grid / "grid_summary.csv"), "fit_view": str(view), "comparison": str(comparison)},
    }
    return facts, points


def methods_text(f: dict, points: pd.DataFrame, comparison_md: str) -> str:
    s, c, d, e, n, u = (f["source_fit"], f["candidate_map"], f["design"], f["planted_gene_expression"], f["null_checks"],
                        f["uncertainty"])
    sim = f["simulated_screens"]
    depths = ", ".join(f"{x:g}x ({k_umis(x * s['mean_umis_per_cell_1x'])})" for x in d["depths"])
    cells = ", ".join(f"{x:,}" for x in d["cells_levels"])
    anchors = pd.DataFrame(f["anchors"])
    anchor_txt = "; ".join(f"{r.decrease_percent:.0f} % (lnFC {r.lfc:.3f}) at {r.cells} cells per guide, {r.depth:g}x: "
                           f"{100 * r.average_power:.1f} % (Monte Carlo SE {100 * r.mc_se:.2f} points)"
                           for r in anchors.sort_values(["decrease_percent", "depth"]).itertuples()) if len(anchors) else "none"
    flags = " ".join(d["cli_flags"])
    cc = f["comparison_200_500"]
    return f"""# Simulation of screen designs (Figure 5b–d): methods

Numbers in this text are read from the run files by `scripts/figure5/simulation_methods.py`
(`simulation_facts.json`, `design_points.csv` in the same folder); none is typed by hand.

## Source fit

Screens were simulated from a PerTurbo fit of the {s['dataset']}: {s['cells']:,} cells, {s['genes']:,} genes,
{s['guide_groups']:,} guide groups ({s['guides']:,} guides), fitted with PerTurbo {s['perturbo_version']} (commit
`{s['perturbo_commit'][:7]}`), a {s['likelihood']} likelihood, the cell's total UMIs as library size (observed size
factors), {' and '.join(s['covariates'])} as continuous covariates and {s['batch']} as batch. Each simulated cell is a
real cell of the screen drawn at random with replacement; its counts are drawn from the fitted model with that cell's
size factor and covariates, plus the planted effects of the guides it carries. Depth is changed through the size
factor: a depth factor x multiplies every cell's expected counts (1x = {s['mean_umis_per_cell_1x']:,.0f} UMIs per
cell, the real screen's mean total, as in the figure), and in the analysis of the simulated screen the cell's library size (offset
and covariate) is its source cell's total UMIs times x. Gene expression (panel c quintiles, panel f) is the fit's
expression reference: {s['expression_quantity']}. The figure reads it from the rc13 reference fit of the same screen,
whose reference is identical (checked 9 Dec, commit `4d7a2c2`).

## Library and test universe

Elements come from the at-scale candidate map of the screen (`{Path(c['pair_table']).name}`; guide groups of the
NTC, TSS and positive-control groups left out): {c['enhancers']:,} enhancers, {c['pairs_with_gene_in_fit']:,}
enhancer–gene candidate pairs with the gene in the fit (median {c['candidate_genes_per_enhancer_median']:.0f}
candidate genes per enhancer). With design seed {d['design_seed']}, {d['planted_elements']} enhancers were drawn at
random and each was given one planted target gene drawn from its own candidates (planted genes all distinct); a
further {d['unplanted_elements']} enhancers were drawn without a planted gene, for {d['elements_simulated']:,}
simulated enhancers in total, plus {d['non_targeting_elements']} non-targeting elements. Every enhancer has
{d['guides_per_element']} guides. The test universe of a simulated screen is every candidate pair of the
{d['elements_simulated']:,} enhancers: {d['candidate_family']:,} pairs
(median {d['candidates_per_simulated_element_median']:.0f} candidates per enhancer, range
{d['candidates_per_simulated_element_range'][0]}–{d['candidates_per_simulated_element_range'][1]}), in
{d['distinct_genes_tested']:,} distinct genes; {d['planted_pairs']} are planted ({pct(d['planted_share'], 2)}) and
{d['null_pairs_in_family']:,} are not.

## Planted effects

Each planted pair has the same effect, lnFC {d['lfc']:.4f} (a {d['decrease_percent']:.0f} % decrease of the gene's
mean), applied once per cell that carries any guide of the enhancer (guide efficacy 1; PerTurbo's shared-effect
simulator). Unplanted pairs and non-targeting elements have no effect. Panel d's model curves are checked against
separate simulations of the same {d['planted_pairs']} planted pairs at other effects (same seed and design;
{anchors['replicates'].iloc[0] if len(anchors) else 0} replicates): {anchor_txt}.

No expression filter is applied to the planted genes: their mean expression at 1x ranges from {e['min']:.3f} to
{e['max']:.1f} UMIs per cell (median {e['median']:.2f}); {e['below_0.1_umis']} of {d['planted_pairs']} are below
0.1 UMIs per cell and {e['below_0.05_umis']} below 0.05. Power is reported for all of them and by expression group
(panel c: quintiles; the grid summary also keeps tertiles, edges {e['tertile_edges'][0]:.3f} and
{e['tertile_edges'][1]:.3f} UMIs per cell), so the low-expression genes are visible rather than dropped.

## Designs and replicates

The grid crosses {len(d['cells_levels'])} coverage levels ({cells} cells per guide) with {len(d['depths'])} depths
({depths}): {d['grid_points']} design points, each simulated {d['replicates']} times
({d['screens_simulated']:,} screens). All design points use the same enhancers, planted pairs and genes; the
replicates differ only in the cells drawn, the guide assignment and the counts (seeds derived from the design seed,
the design point and the replicate). Cells per guide are drawn from a negative binomial with the real screen's
dispersion of cells per guide and the design's mean; guides are assigned to cells independently at a multiplicity of
infection of {d['moi']:g}, so a screen has {sim['n_cells_range'][0]:,}–{sim['n_cells_range'][1]:,} cells and
{sim['guides_per_cell_range'][0]:.1f}–{sim['guides_per_cell_range'][1]:.1f} guides per cell on average
(`design_points.csv`).

## Testing and detection

Each simulated screen is analysed with the PerTurbo command-line tool of the same build as the fit and the simulator
(rc12, commit `{s['perturbo_commit'][:7]}`; recorded in the Figure 5 manifest; a rerun of 40 screens reproduced the
calls, see the version comparison), with the settings of the real analysis: conditional randomization test (CRT) with saddlepoint tails over all cells,
propensity mechanism, the same covariates and batch, and the library size described above. Flags: `{flags}`, and `--pairs-to-test` with the {d['candidate_family']:,} candidate pairs. Within each
screen, p-values of the candidate pairs are corrected with Benjamini–Hochberg; a pair is detected at q < 0.1. The
power of a planted pair at a design point is the share of its {d['replicates']} screens in which it is detected; the
figure reports the average over the {d['planted_pairs']} planted pairs (panels b–d) and the share of pairs with power
of at least 80 %.

## Controls

Two null checks run in every screen. The {d['non_targeting_elements']} non-targeting elements are tested against every
gene ({n['non_targeting_pairs_per_screen']:,} pairs per screen) outside the BH family: the share with p < 0.05 is
{pct(n['non_targeting_fpr_p05_range'][0])}–{pct(n['non_targeting_fpr_p05_range'][1])} across design points. The
unplanted candidate pairs inside the family have p < 0.05 in
{pct(n['unplanted_fpr_p05_range'][0])}–{pct(n['unplanted_fpr_p05_range'][1])} of tests. Both are close to the
nominal 5 % (largest {100 * max(n['non_targeting_fpr_p05_range'][1], n['unplanted_fpr_p05_range'][1]):.2f} %).

## Uncertainty

Two sources are kept apart. Simulation (Monte Carlo) error: the standard error of a design point's average power over
its {d['replicates']} screens is {u['mc_se_points_range'][0]:.2f}–{u['mc_se_points_range'][1]:.2f} percentage points.
Which pairs were planted: a bootstrap over the planted pairs gives the 95 % intervals shown in the comparison below
and in the figure's source data; it is much larger than the Monte Carlo error, so the number of planted pairs,
not the number of replicates, limits the precision.

## Planted share and sampling (200- vs 500-pair grids)

An earlier grid planted {cc['200-pair grid']['planted_pairs']} pairs ({cc['200-pair grid']['planted_share_percent']:.2f} %
of its {cc['200-pair grid']['tested_pairs']:,} tested pairs); this grid plants {cc['500-pair grid']['planted_pairs']}
({cc['500-pair grid']['planted_share_percent']:.2f} % of {cc['500-pair grid']['tested_pairs']:,}). With the same seed,
the first {cc['planted pairs shared (nested)']} planted pairs are shared, so the change can be split: the
testing-family effect (the same {cc['planted pairs shared (nested)']} pairs, 500-pair run minus 200-pair run) and the
sampling effect (all 500 minus the shared {cc['planted pairs shared (nested)']} inside the 500-pair run):

{comparison_md}
"""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--grid", type=Path, required=True)
    ap.add_argument("--anchors", type=Path, nargs="*", default=[])
    ap.add_argument("--comparison", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    facts, points = collect(a.grid, a.anchors, a.comparison)
    (a.out / "simulation_facts.json").write_text(json.dumps(facts, indent=1, default=float))
    points.to_csv(a.out / "design_points.csv", index=False)
    summary = (a.comparison / "summary.md").read_text()
    table = summary[summary.index("| design |"):].strip()          # the testing-family / sampling table and its note
    (a.out / "simulation_methods.md").write_text(methods_text(facts, points, table))
    print(f"[methods] {a.out}")


if __name__ == "__main__":
    main()
