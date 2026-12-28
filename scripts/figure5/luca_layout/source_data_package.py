#!/usr/bin/env python
"""Source-data package for Figure 5 and its supplement (Letter layout; Luca's item 9 / checklist 10).

Two Excel workbooks, one sheet per panel with plain column names and units, and a README sheet that explains every sheet
and records the versions behind the numbers:

    Figure5_source_data.xlsx              panels b-i of the main figure (a is a workflow drawing, no data)
    Figure5_supplement_source_data.xlsx   panels a-h of the supplement

Built only from the tables the figure scripts write (make_figure5.py, make_figure5_supplement.py: <draft>/source_data,
numbers.json, numbers_supplement.json) and legend_luca.py (<luca>/source_data/d_anchors_vs_model.csv); nothing is
recomputed. Before writing, numbers printed in the figures are checked against the package (exit 1 if one differs).

    source_data_package.py --draft <figure5_draft> --luca <figure5_luca> --out <figure5_luca>/source_data_package

Needs pandas and openpyxl (the layout venv, Data/tools/luca_layout/venv).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import date
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
POWER = "average power (fraction of true effects found per screen)"


def _read(folder: Path, name: str, **kw) -> pd.DataFrame:
    path = folder / name
    if not path.is_file():
        raise SystemExit(f"missing source table {path}")
    return pd.read_csv(path, **kw)


def _design_of(cells, depth, designs: dict) -> str:
    return next((k for k, (c, d) in designs.items() if int(c) == int(cells) and abs(float(d) - float(depth)) < 1e-9), "")


# ---- main figure ----------------------------------------------------------------------------------------------------
def main_sheets(src: Path, luca_src: Path, num: dict) -> list[tuple[str, str, pd.DataFrame]]:
    sd = num["screen_design"]
    designs = {"original": tuple(sd["original_grid_design"]), "recommended": (sd["recommended"]["cells"], sd["recommended"]["depth"])}
    out = []

    b = _read(src, "b_design_grid.csv")
    b.insert(0, "design", [_design_of(c, d, designs) for c, d in zip(b["cells_level"], b["depth"])])
    out.append(("b power and cost", "Panel b: every simulated design of the Gasperini screen (500 planted cis effects, 35% "
                "decrease, 20 simulated screens per design): average power, its Monte Carlo standard error over the screens, and "
                "the cost of the full experiment. 'design' marks the original (nearest grid design) and recommended designs.",
                b.rename(columns={"cells_level": "cells per guide", "depth": "depth (x real screen)",
                                  "umis_per_cell": "mean UMIs per cell", "planted_recovery_mean": POWER,
                                  "planted_recovery_mc_se": "Monte Carlo SE over screens", "replicates": "simulated screens",
                                  "n_cells": "cells to load", "reads_per_cell": "reads per cell", "kits": "10x kits",
                                  "flow_cells": "flow cells", "library_cost": "library cost (USD)",
                                  "sequencing_cost": "sequencing cost (USD)", "cost": "total cost (USD)",
                                  "affordable": f"within budget (USD {num['budget_usd']:,})", "bh_denominator": "tested pairs (BH family)",
                                  "null_element_fpr_p05": "false-positive rate of null pairs (p < 0.05)"})
                [["design", "cells per guide", "depth (x real screen)", "mean UMIs per cell", POWER, "Monte Carlo SE over screens",
                  "simulated screens", "tested pairs (BH family)", "false-positive rate of null pairs (p < 0.05)", "cells to load",
                  "reads per cell", "10x kits", "flow cells", "library cost (USD)", "sequencing cost (USD)", "total cost (USD)",
                  f"within budget (USD {num['budget_usd']:,})"]]))

    e = _read(src, "b_c_d_planted_effects.csv")
    out.append(("b-d true effects", "Panels b-d: the 500 planted true effects (enhancer -> gene) at the original and recommended "
                "designs, with each effect's power (share of the 20 simulated screens that detected it at BH q < 0.1).",
                e.rename(columns={"element": "enhancer", "gene_id": "gene id", "gene_symbol": "gene", "population_mean_umis":
                                  "gene mean UMIs per cell", "pair_power": "power (share of screens)", "cells_level": "cells per guide",
                                  "depth": "depth (x real screen)", "lfc": "planted lnFC"})
                [["design", "enhancer", "gene id", "gene", "gene mean UMIs per cell", "planted lnFC", "cells per guide",
                  "depth (x real screen)", "power (share of screens)"]]))

    c = _read(src, "c_expression_quintiles.csv")
    out.append(("c power by expression", "Panel c: average power by expression quintile of the true effects' genes (Q1 lowest). "
                "SE = standard error of the quintile mean over its effects (variation between effects, not between screens).",
                c.rename(columns={"group": "quintile", "umis_min": "gene mean UMIs per cell, min", "umis_max": "gene mean UMIs per cell, max",
                                  "n": "true effects", "original": "average power, original", "original_se": "SE between effects, original",
                                  "recommended": "average power, recommended", "recommended_se": "SE between effects, recommended"})))

    d = _read(src, "d_power_vs_effect_size.csv")
    out.append(("d model curve", "Panel d, lines: the calculator's cis power model, average power of the same 500 true effects "
                "against the assumed decrease (interpolated between the model's simulated 10, 25, 50%; fixed p cutoff).",
                d.rename(columns={"cells": "cells per guide", "depth": "depth (x real screen)", "effect_percent": "decrease (%)",
                                  "lfc": "lnFC", "mean_power": "average power (model)", "n_pairs": "true effects"})))
    a = _read(luca_src, "d_anchors_vs_model.csv")
    out.append(("d simulated screens", "Panel d, circles: screens simulated directly at each decrease (20 screens, BH q < 0.1, "
                "PerTurbo 2.0.0rc12) next to the model curve at the same decrease (rc13 cis model, fixed p cutoff).",
                a.rename(columns={"effect_percent": "decrease (%)", "simulated_power": "average power (simulated screens)",
                                  "simulated_mc_se": "Monte Carlo SE over screens", "model_power": "average power (model)",
                                  "abs_difference_points": "|simulated - model| (percentage points)", "simulated": "simulated with",
                                  "model": "model"})))
    sr = _read(src, "d_same_rule_by_design.csv")
    out.append(("d same rule", "Panel d, matched comparison (Luca, 23 Dec): the same simulated screens called with BH q < 0.1 "
                "within each screen (circles) and with the model's fixed p cutoff (lines' rule), next to the model. Powers as "
                "fractions; gaps in percentage points.",
                sr.rename(columns={"effect_percent": "decrease (%)", "depth": "depth (x real screen)", "pairs": "true effects",
                                   "screens": "simulated screens", "direct_bh": "simulated, BH q < 0.1 within screen",
                                   "direct_fixed": "simulated, fixed p cutoff", "model": "model",
                                   "pairs_with_model": "true effects with a model estimate",
                                   "direct_fixed_same_pairs": "simulated, fixed p cutoff (same effects as model)"})))

    locus = _read(src, "e_f_locus_genes_with_observed.csv")
    genes = _read(src, "e_f_all_genes_in_window.csv").merge(locus[["gene", "original", "recommended"]], on="gene", how="left")
    out.append(("e genes in window", "Panel e: every annotated gene within 1 Mb of the PPP2R5A enhancer (chr1.11573_top_two), "
                "with its fitted baseline expression and predicted power at both designs (35% decrease); genes not in the fit "
                "have no estimate. Colours in e = power at the original design.",
                genes.rename(columns={"gene": "gene id", "gene_symbol": "gene", "distance_bp": "distance to enhancer (bp)",
                                      "status": "status", "mean_umis_per_cell": "fitted baseline mean UMIs per cell",
                                      "exp_beta0_model_axis": "exp(beta0)", "original": "power, original",
                                      "recommended": "power, recommended"})
                [["gene id", "gene", "distance to enhancer (bp)", "status", "fitted baseline mean UMIs per cell", "exp(beta0)",
                  "power, original", "power, recommended"]]))
    el = _read(src, "e_elements_in_window.csv")
    out.append(("e elements", "Panel e: the selected enhancer and the other perturbed elements of the screen in the window "
                "(GRCh37).", el.rename(columns={"selected": "selected enhancer"})))
    f = locus.assign(kb=(locus["distance_bp"] / 1000).round().astype(int))
    out.append(("f locus table", "Panel f: the genes with an estimate, nearest first: fitted baseline mean UMIs per cell (mean of "
                "exp(beta0 + size factor + covariates x coefficients) over all baseline-fit cells, 1x depth) and predicted power "
                f"(35% decrease) at the original ({num['locus']['designs']['original'][0]} cells/guide, 1x) and recommended "
                f"({num['locus']['designs']['recommended'][0]} cells/guide, {num['locus']['designs']['recommended'][1]:g}x) designs. "
                "observed q = the real screen's q-value (not shown in the figure).",
                f.rename(columns={"gene": "gene id", "gene_symbol": "gene", "kb": "distance (kb)",
                                  "mean_umis_per_cell": "fitted baseline mean UMIs per cell", "original": "power, original",
                                  "recommended": "power, recommended", "observed_q": "observed q (real screen)"})
                [["gene id", "gene", "distance (kb)", "fitted baseline mean UMIs per cell", "power, original", "power, recommended",
                  "observed q (real screen)"]]))

    g = _read(src, "g_gene_set_genes.csv")
    out.append(("g power per target", "Panel g: predicted power of each eligible CollecTRI GATA1 target for a 20% decrease, at "
                "the original and cis-selected designs ('recommended' in the design column: the design chosen in b, applied to the "
                "GATA1 enhancer; gene-set model; Gasperini fit).",
                g.rename(columns={"gene_id": "gene id", "gene_symbol": "gene", "reference_expression": "fitted baseline mean UMIs per cell",
                                  "effect_percent": "decrease (%)", "lfc": "lnFC", "power": "predicted power"})
                [["design", "gene id", "gene", "fitted baseline mean UMIs per cell", "decrease (%)", "lnFC", "predicted power",
                  "status"]]))
    el2 = _read(src, "g_eligibility_all_targets.csv")
    out.append(("g eligibility", "Panel g: all 147 CollecTRI GATA1 targets with the reason each is or is not evaluated.",
                el2.rename(columns={"gene_symbol": "gene", "gene_id": "gene id", "reference_expression": "fitted baseline mean UMIs per cell"})))

    obs = _read(src, "h_observed_guide_groups.csv")
    gs = num["gene_set"]
    h = pd.DataFrame([{"kind": "predicted (all eligible targets change by 20%)", "design or guide group": k,
                       "cells per guide": gs["designs"][k][0], "depth (x real screen)": gs["designs"][k][1],
                       "eligible targets": int(g.loc[g["design"].eq(k), "power"].notna().sum()),
                       "targets called": float(g.loc[g["design"].eq(k), "power"].dropna().sum())} for k in ("original", "recommended")]
                     + [{"kind": "observed (real screen, q < 0.1)", "design or guide group": f"guide group {i} ({r.element})",
                         "cells per guide": float(r.cells_per_guide), "depth (x real screen)": 1.0, "eligible targets": int(r.n_eligible),
                         "targets called": float(r.n_called)} for i, r in enumerate(obs.itertuples(), 1)])
    out.append(("h calls", "Panel h: predicted number of eligible GATA1 targets called in one screen (sum of the per-target powers "
                "of g) and the targets called by the two real GATA1-enhancer guide groups. Not directly comparable (see legend).", h))

    i0 = _read(src, "i_gene_set_power_simple.csv")
    out.append(("i power (as drawn)", "Panel i as drawn (Matthias, 18 Dec): power of a one-sided Fisher test of the set's calls at "
                "p < alpha against an assumed background DEG fraction, for 0-40% of the targets responding (responders called "
                "with their panel-g power) at the original and cis-selected ('recommended') designs, and the analytical null "
                "(nothing responds; independent calls, not an empirical calibration). Exact; example values.",
                i0.rename(columns={"lfc": "lnFC of each responding target", "effect_percent": "decrease (%)", "n_set": "targets in set",
                                   "share_responding": "share of targets responding", "mean_gene_power": "mean per-gene power",
                                   "power": "set-test power", "background_fraction": "assumed background DEG fraction",
                                   "n_background": "background genes"})))
    i1 = _read(src, "i_gene_set_test_power.csv")
    out.append(("i set test power", "Panel i, matched-set version (validation, 10-17 Dec): power at the original design (one-sided Fisher "
                "statistic vs 100 matched random sets + every other CollecTRI regulon on the same real guide group; detected in the "
                "top 5% with a higher call rate) over 20,000 simulated screens per point, per guide group and their mean, for each "
                "share of responding targets; 'real screen' rows = false-positive rate of unrelated sets (regulons of TFs not in the "
                "fit) on the real guide groups.",
                i1.rename(columns={"set": "gene set", "guide_group": "guide group", "responding": "share of targets responding",
                                   "n_responding": "targets responding", "lfc": "lnFC of each responding target",
                                   "effect_percent": "decrease (%)", "n_set": "targets in set", "n_background": "background genes",
                                   "background_rate": "background call rate", "threshold_mlog10p": "threshold (-log10 Fisher p)",
                                   "mean_gene_power": "mean per-gene power", "power": "set-test power"})))
    i2 = _read(src, "i_gene_set_test_real_screen.csv")
    out.append(("i real screen test", "Panel i (legend): the matched-set test on the real calls of each GATA1-enhancer guide group, "
                "for the GATA1 and MYOD1 sets, and the share of all regulons of TFs not in the fit that are detected.",
                i2.rename(columns={"guide_group": "guide group", "set": "gene set", "fisher_mlog10p": "-log10 Fisher p",
                                   "threshold_mlog10p": "threshold (-log10 Fisher p)", "p_matched": "pooled empirical rank fraction"})))
    sens = sorted(src.glob("i_gene_set_test_real_screen_[0-9]*.csv"))
    if len(sens) != 1:
        sys.exit(f"expected one sensitivity table i_gene_set_test_real_screen_<n>.csv in {src}, found {len(sens)}")
    i2s = pd.read_csv(sens[0])
    n_all = sens[0].stem.rsplit("_", 1)[1]
    out.append((f"i real screen, {n_all} targets", f"Panel i sensitivity analysis (legend): the same real-screen test with all "
                f"{n_all} GATA1 targets at >= 0.1 UMIs per cell, including the targets above the gene-set model's expression range "
                "(no power, so no curves); the main analysis uses the targets with a power estimate.",
                i2s.rename(columns={"guide_group": "guide group", "set": "gene set", "fisher_mlog10p": "-log10 Fisher p",
                                    "threshold_mlog10p": "threshold (-log10 Fisher p)", "p_matched": "pooled empirical rank fraction"})))
    i3 = _read(src, "i_gene_set_test_reference_sets.csv")
    out.append(("i reference sets", "Panel i: the reference statistics of the GATA1 set on each real guide group (100 random sets "
                "matched in size and expression, and the 319 other CollecTRI regulons with at least 10 eligible targets).", i3.rename(columns={"guide_group": "guide group", "fisher_mlog10p": "-log10 Fisher p"})))
    return out


# ---- supplement -----------------------------------------------------------------------------------------------------
def supplement_sheets(src: Path, nums: dict) -> list[tuple[str, str, pd.DataFrame]]:
    out = []
    rec = nums["gwps_recommended"]
    a = _read(src, "S_a_design_grid_gwps.csv")
    a.insert(0, "design", ["recommended" if (int(c) == rec["cells"] and abs(d - rec["depth"]) < 1e-9) else
                           ("original (nearest grid design)" if (int(c) == 200 and abs(d - 1.0) < 1e-9) else "")
                           for c, d in zip(a["cells_level"], a["depth"])])
    out.append(("a power and cost", "Panel a: every simulated design of the Replogle K562 genome-wide screen (200 perturbations, "
                "35% decrease, 20 screens per design): average power, Monte Carlo SE over screens and cost of the full experiment "
                f"(budget USD {nums['gwps_budget']:,.0f}).",
                a.rename(columns={"cells_level": "cells per perturbation", "depth": "depth (x real screen)", "umis_per_cell": "mean UMIs per cell",
                                  "planted_recovery_mean": POWER, "planted_recovery_mc_se": "Monte Carlo SE over screens",
                                  "replicates": "simulated screens", "cost": "total cost (USD)", "n_cells": "cells to load",
                                  "kits": "10x kits", "flow_cells": "flow cells", "affordable": "within budget"})
                [["design", "cells per perturbation", "depth (x real screen)", "mean UMIs per cell", POWER, "Monte Carlo SE over screens",
                  "simulated screens", "cells to load", "10x kits", "flow cells", "total cost (USD)", "within budget"]]))
    b = _read(src, "S_b_expression_quintiles_gwps.csv")
    out.append(("b power by expression", "Panel b: average power by expression quintile of the genome-wide true effects (Q1 lowest); "
                "SE between effects.", b.rename(columns={"group": "quintile", "n": "true effects", "original": "average power, original",
                                                          "original_se": "SE between effects, original", "recommended": "average power, recommended",
                                                          "recommended_se": "SE between effects, recommended"})))
    c = _read(src, "S_i_screen_curves.csv")
    c["screen"] = c["screen"].map({"gasperini_cis": "Gasperini, cis (cells per guide)",
                                   "gwps_trans": "Replogle genome-wide, trans (cells per perturbation)"}).fillna(c["screen"])
    out.append(("c screens compared", "Panel c: average power of the two screen-design simulations at the real depth (1x), per cell "
                "number. Gasperini: planted effects on randomly drawn candidate pairs, cells per guide (about 30 guides per cell), "
                "BH over the candidate pairs. Genome-wide: true effects = genes the real screen called for each perturbation, "
                "cells per perturbation (one per cell), BH over all tests. Different units, effect selection and testing "
                "families: the curves do not rank the screens.",
                c.rename(columns={"cells_level": "cells", "planted_recovery_mean": POWER})[["screen", "cells", POWER]]))
    d = _read(src, "S_d_gata1_effect_sizes_gwps.csv", index_col=0)
    d = d.reset_index().melt(id_vars=d.index.name or "index", var_name="cells per perturbation", value_name="mean power")
    d = d.rename(columns={d.columns[0]: "true lnFC of every target"})
    out.append(("d effect size x cells", "Panel d: mean power of the eligible GATA1 targets in the genome-wide regulon simulations, "
                "for each simulated lnFC of every target and cell number (the -0.25 row is a 22% decrease; 20% = lnFC -0.223 lies "
                "between the -0.10 and -0.25 rows).", d))
    e = _read(src, "S_e_gata1_genes_gwps.csv")
    out.append(("e power per target", "Panel e: predicted power of each eligible GATA1 target (20% decrease) in the genome-wide "
                "screen, at the original design (own coverage, evaluated at the model's minimum of 50 cells per perturbation) and "
                "the scenario 'screen-recommended cells, 2x' (100 cells per perturbation; not Figure 5's recommended design).",
                e.rename(columns={"gene_id": "gene id", "gene_symbol": "gene", "reference_expression": "fitted baseline mean UMIs per cell",
                                  "effect_percent": "decrease (%)", "lfc": "lnFC", "power": "predicted power"})
                [["design", "gene id", "gene", "fitted baseline mean UMIs per cell", "decrease (%)", "lnFC", "predicted power", "status"]]
                .assign(design=lambda x: x["design"].map({"original": "original (own coverage)",
                                                          "recommended": "screen-recommended cells, 2x"}).fillna(x["design"]))))
    f = _read(src, "S_f_gata1_predicted_observed_calls_gwps.csv")
    scen = {k: (c, d) for k, c, d in zip(f["design"], f["cells"], f["depth"]) if k == "recommended"}
    f["design"] = f["design"].map({"original": "original (own coverage)",       # as the figure: a named scenario (Luca, 16 Dec)
                                   **{k: f"{int(c)} cells, {d:g}× scenario" for k, (c, d) in scen.items()}}).fillna(f["design"])
    out.append(("f calls", "Panel f: predicted number of eligible GATA1 targets called (sum of the per-target powers of e) under "
                "the two designs, and the targets called in the real genome-wide screen (q < 0.1).",
                f.rename(columns={"cells": "cells per perturbation", "depth": "depth (x real screen)", "n_eligible": "eligible targets",
                                  "targets_called": "targets called"})))
    g = _read(src, "S_g_gata1_across_screens.csv").drop(columns=["label"])
    out.append(("g across screens", "Panel g: GATA1 targets called in each real screen and predicted to reach 80% power (20% "
                "decrease) at that screen's own coverage; 'clipped' = coverage outside the model's 50-800 cells, evaluated at the "
                "nearest end. Gasperini rows use cells per guide (as Figure 5).",
                g.rename(columns={"row": "screen row", "observed_called": "called in the real screen", "observed_eligible": "eligible (observed)",
                                  "cells": "real coverage", "cells_used": "coverage evaluated", "clipped": "outside the model's range",
                                  "model_range": "model's cell range", "n_eligible": "eligible (predicted)", "n_powered": "predicted >= 80% power"})))
    out.append(("g eligibility summary", "Panel g: of the 147 CollecTRI GATA1 targets, how many are eligible in each screen row "
                "and why the others are not.", _read(src, "S_g_gata1_eligibility_summary.csv").rename(columns={"row": "screen row"})))
    out.append(("g shared targets", "Panel g: the CollecTRI GATA1 targets eligible in all three screens, matched by stable gene ID. "
                "'power estimate in every screen' = also inside the gene-set model's range everywhere (panel g); the rest are "
                "eligible by expression alone (in the fit, >= 0.1 UMIs per cell).",
                _read(src, "S_g_gata1_shared_targets.csv").rename(columns={"gene_id": "gene id", "gene_symbol": "gene"})))
    out.append(("g eligibility by target", "Panel g: every CollecTRI GATA1 target in every screen row with its reason.",
                _read(src, "S_g_gata1_eligibility_by_screen.csv").rename(columns={"row": "screen row", "gene_symbol": "gene", "gene_id": "gene id"})))
    h = _read(src, "S_h_regulons_gwps_vs_essential.csv")
    rc = nums["regulon_counts"]
    only = "; ".join(f"{r} is simulated only in the {'genome-wide' if k == 'gwps' else 'essential'} screen ({n} eligible targets "
                     "there, fewer than 50 in the other)" for k, v in rc["only"].items() for r, n in v.items())
    out.append(("h regulons", "Panel h: mean power of every CollecTRI regulon simulated in both screens at 200 cells per perturbation "
                f"and lnFC -0.25 (22% decrease): {rc['both']} regulons (paired denominator). Each screen simulates the regulons with "
                f">= 50 targets at >= 0.1 UMIs per cell ({rc['per_screen']['gwps']} genome-wide, {rc['per_screen']['k562_essential']} "
                "essential)" + (f"; {only}." if only else "."),
                h.rename(columns={"gwps": "mean power, genome-wide", "k562_essential": "mean power, essential"})))
    return out


# ---- checks: numbers printed in the figures are in the package ------------------------------------------------------
def checks(main: dict, supp: dict, num: dict, nums: dict) -> list[tuple[bool, str]]:
    r = []
    b = main["b power and cost"]
    star = b.loc[b["design"].eq("recommended")].iloc[0]
    r.append((round(100 * star[POWER], 1) == round(100 * num["screen_design"]["recommended"]["power"], 1)
              and round(star["total cost (USD)"]) == round(num["screen_design"]["recommended"]["cost"]),
              f"b star: {100 * star[POWER]:.1f}%, ${star['total cost (USD)']:,.0f}"))
    f = main["f locus table"]
    r.append((len(f) == num["locus"]["genes_with_estimate"] and int((f["power, original"] >= 0.8).sum()) == num["locus"]["meet_target_original"]
              and int((f["power, recommended"] >= 0.8).sum()) == num["locus"]["meet_target_recommended"],
              f"f: {len(f)} genes, {int((f['power, original'] >= 0.8).sum())} / {int((f['power, recommended'] >= 0.8).sum())} at >= 80%"))
    h = main["h calls"]
    pred = h.loc[h["kind"].str.startswith("predicted")].set_index("design or guide group")["targets called"].round(1).to_dict()
    r.append((pred == {"original": 52.9, "recommended": 58.9}, f"h predicted: {pred}"))
    obs = h.loc[h["kind"].str.startswith("observed"), "targets called"].astype(int).tolist()
    want = [o["n_called"] for o in num["gene_set"]["observed"]]
    r.append((obs == want, f"h observed: {obs}"))
    g = main["g power per target"]
    pw = {k: int((g.loc[g["design"].eq(k), "predicted power"] >= 0.8).sum()) for k in ("original", "recommended")}
    r.append((pw == {k: int(num["gene_set"]["summaries"][k]["n_powered"]) for k in pw}, f"g >= 80%: {pw}"))
    sk = [k for k in main if k.startswith("i real screen, ")]
    if sk:
        si = main[sk[0]]
        g1 = si.loc[si["gene set"].eq("GATA1")]
        called = [int(x) for x in g1["set_called"]]
        r.append((called == [24, 20] and g1["set_size"].nunique() == 1 and str(int(g1["set_size"].iloc[0])) in sk[0],
                  f"i sensitivity: {called} of {int(g1['set_size'].iloc[0])} (Luca's 24/67, 20/67)"))
    else:
        r.append((False, "i sensitivity sheet missing"))
    sf = supp["f calls"].loc[lambda x: x["kind"].eq("predicted"), "targets called"].round(1).tolist()
    r.append((sf == [11.2, 35.2], f"supplement f predicted: {sf}"))
    se = supp["g eligibility summary"]["eligible"].tolist()
    r.append((se == [68, 67, 65, 65], f"supplement g eligible: {se}"))
    sh = supp["g shared targets"]
    r.append((len(sh) == nums["gata1_shared_targets"]["eligible_by_expression"] and not sh.empty
              and int(sh["power estimate in every screen"].sum()) == nums["gata1_shared_targets"]["with_estimate"],
              f"supplement g shared: {len(sh)} by expression, {int(sh['power estimate in every screen'].sum())} with an estimate"))
    hr = supp["h regulons"]
    r.append((len(hr) == nums["regulon_counts"]["both"] and hr.notna().all().all(), f"supplement h: {len(hr)} regulons in both screens"))
    fl = supp["f calls"]["design"].tolist()
    r.append(("recommended" not in fl, f"supplement f designs: {fl}"))
    return r


def readme(kind: str, sheets: list, versions: dict) -> pd.DataFrame:
    rows = [("Package", f"Source data for {kind}, PerTurbo Power Calculator (Letter layout, {date.today().isoformat()})."),
            ("Contents", "One sheet per panel. Powers are fractions (0-1), costs in USD. Cells are counted per guide for Gasperini "
                         "and per perturbation for the Replogle screens; depth is a multiple of the real screen's mean UMIs per cell.")]
    rows += [(f"Sheet '{name}'", desc) for name, desc, _ in sheets]
    rows += [(k, v) for k, v in versions.items()]
    return pd.DataFrame(rows, columns=["item", "description"])


def write(path: Path, kind: str, sheets: list, versions: dict) -> None:
    from openpyxl.styles import Alignment, Font
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        readme(kind, sheets, versions).to_excel(xw, sheet_name="README", index=False)
        for name, _, frame in sheets:
            frame.to_excel(xw, sheet_name=name[:31], index=False)
        for ws in xw.book.worksheets:
            ws.freeze_panes = "A2"
            for cell in ws[1]:
                cell.font = Font(bold=True)
                cell.alignment = Alignment(wrap_text=True, vertical="top")
            for col in ws.columns:
                width = max(len(str(c.value)) if c.value is not None else 0 for c in list(col)[:200])
                ws.column_dimensions[col[0].column_letter].width = min(max(10, width + 2), 60 if ws.title != "README" else 120)
        readme_ws = xw.book["README"]
        for row in readme_ws.iter_rows(min_row=2):
            row[1].alignment = Alignment(wrap_text=True, vertical="top")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--draft", type=Path, required=True)
    p.add_argument("--luca", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    num = json.loads((a.draft / "numbers.json").read_text())
    nums = json.loads((a.draft / "numbers_supplement.json").read_text())
    main_s = main_sheets(a.draft / "source_data", a.luca / "source_data", num)
    supp_s = supplement_sheets(a.draft / "source_data", nums)
    results = checks({n: f for n, _, f in main_s}, {n: f for n, _, f in supp_s}, num, nums)
    for ok, msg in results:
        print(("OK   " if ok else "FAIL ") + msg)
    if not all(ok for ok, _ in results):
        sys.exit(1)
    cfg = ROOT / "configs" / "figure5.json"
    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    prov = json.loads((ROOT / "baselines" / "gasperini_atscale_rc13" / "provenance.json").read_text())
    versions = {
        "Calculator": f"commit {commit} (scripts/figure5/make_figure5.py, make_figure5_supplement.py, luca_layout/)",
        "Configuration": f"configs/figure5.json, sha256 {hashlib.sha256(cfg.read_bytes()).hexdigest()}",
        "Reference fit (Gasperini)": f"PerTurbo {prov['perturbo_version']} commit {prov['perturbo_commit']}; source fitted.h5mu sha256 {prov['source']['sha256']}",
        "Screen-design simulations": "PerTurbo 2.0.0rc12 (commit 503a97a: fits, simulator, CLI) - b-d grid and circles; supplement a-c",
        "Power models": "cis model rc13 (curves in d, e-f); gene-set model trained on rc12 genome-wide regulon simulations (g-i, supplement d-h)",
        "Re-create": "scripts/figure5/make_figure5.py, make_figure5_supplement.py, then scripts/figure5/luca_layout/build_all.sh and source_data_package.py",
    }
    write(a.out / "Figure5_source_data.xlsx", "Figure 5", main_s, versions)
    write(a.out / "Figure5_supplement_source_data.xlsx", "the Figure 5 supplement", supp_s, versions)
    # both legends travel with the workbooks (Luca, 16 Dec: the 9 Dec zip had only the main legend)
    for src_md, name in ((a.luca / "Figure5_legend_luca.md", "Figure5_legend.md"),
                         (a.draft / "figure5_supplement_legend_draft.md", "Figure5_supplement_legend.md")):
        if not src_md.is_file():
            sys.exit(f"missing legend {src_md}")
        (a.out / name).write_text(src_md.read_text())
    print(f"[source data] {a.out}: {len(main_s)} + {len(supp_s)} sheets")


if __name__ == "__main__":
    main()
