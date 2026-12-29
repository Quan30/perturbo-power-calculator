#!/usr/bin/env python
"""Draft of Figure 5 (the power-calculator figure) from the calculator's own results.

Layout: Matthias's workflow (2 Dec 2026) as revised after the 4 Dec review and call with Luca: a workflow column (a) with
the two entry routes (a user's fitted screen or a precomputed reference fit) into the named PerTurbo Power Calculator and
its common settings, then one row per application, each with its own input cartoon and inputs; Gasperini K562 is the
worked example in every row.

  Compare screen designs for power and cost        b power and cost per design   c power by expression (quintiles)
                                                   d power vs effect size (model; simulated screens at 35 %)
  Effects of an enhancer on nearby genes            e locus view (PPP2R5A enhancer)   f predicted power per gene
  Effects of a perturbation on a gene set           g per-target power   h expected vs observed calls   i placeholder

Every number comes from the same functions and files the app uses (utils_analysis, artifacts/, baselines/). Settings of
the 4 Dec call: 35 % cis, 20 % trans, budget $50K (the depth range 5K-100K UMIs per cell needs new simulations; the
grid still shows the simulated 9.1K-72.7K).

    make_figure5.py --out <folder> [--x952 gasperini_x952_effects.csv.gz]

Writes figure5_draft.pdf/.svg/.png, one PDF per panel (panels/), the numbers behind each panel (source_data/*.csv) and
numbers.json (for the legend).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import patches  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from services.charts import _pack_rows  # noqa: E402
from utils_analysis import cost as cost_model  # noqa: E402
from utils_analysis import design as design_model  # noqa: E402
from utils_analysis import fig6  # noqa: E402
from utils_analysis import figure5_example as fx  # noqa: E402
from utils_analysis.analysis1 import evaluate_cis_element  # noqa: E402
from utils_analysis.analysis2 import evaluate_target_program, match_target_genes, summarize_target_program  # noqa: E402
from utils_analysis.collectri import collectri_targets  # noqa: E402
from utils_analysis.engines import default_engine  # noqa: E402
from utils_analysis.reference_data import (build_gasperini_cis_reference, expression_basis, load_gene_reference,  # noqa: E402
                                           reference_depth_counts, reference_depth_from_gene_reference)

ART = ROOT / "artifacts"
# every setting of the worked example comes from configs/figure5.json (shared with the app and the vignettes)
CFG = fx.load("figure5")
BASELINE = Path(CFG["baseline"]["abs_path"])
EFFECT = int(CFG["cis"]["effect_percent"])                # % decrease, rows 1-2 (screen design, cis)
assert EFFECT == CFG["screen_design"]["effect_percent"], "rows 1 and 2 share one cis effect in the figure"
LFC = float(np.log(1 - EFFECT / 100))
TRANS_EFFECT = float(CFG["trans"]["effect_percent"])     # row 3 (gene set)
TRANS_LFC = float(np.log(1 - TRANS_EFFECT / 100))        # -0.223, between the gene-set model's simulated -0.1 and -0.25
TARGET = float(CFG["target_power"])
# g-i: the design chosen in b for 35% cis effects, applied to the GATA1 enhancer (Luca, 23 Dec: "the cis-selected design")
GENESET_NAMES = {"original": "original", "recommended": "cis-selected"}
BUDGET = CFG["screen_design"]["budget_usd"]              # 50000 (USD)
ELEMENT = CFG["cis"]["element"]                           # the PPP2R5A enhancer
WINDOW_BP = int(CFG["cis"]["window_bp"])
TF = CFG["trans"]["tf"]
GROUPS = int(CFG["screen_design"]["expression_groups"])  # expression quintiles in panel c (Q1 lowest ... Q5 highest)
X952 = tuple(CFG["trans"]["guide_groups"])
NEG_TF = CFG["trans"]["negative_control_tf"]              # panel i negative control (Matthias, 7 Dec)
MIN_EXPRESSION = float(CFG["trans"]["min_expression"])
SET_LFCS = fx.set_test_lfcs(CFG)                          # panel i x axis (the gene-set model's simulated range)
N_SIM = int(CFG["trans"]["set_test"]["n_sim"])            # simulated screens per point for the matched-set power
SET_RESPONDING = tuple(CFG["trans"]["set_test"]["responding"])
PLOT_SHARE = float(CFG["trans"]["set_test"]["plot_share"])   # drawn in panel i (with all or a third responding, power is ~100 %)

# the app's visual conventions (services/charts.py)
ORANGE, ORIGINAL_RED, GREEN, GREY, DARK = "#E69F00", "#d62728", "#1a7f37", "#c4c7cf", "#31333f"
POWER_CMAP = plt.get_cmap("viridis")   # one power colour scale for the whole figure and the app (Logan, 5 Dec)
ORIG_COLOR, REC_COLOR = "#9aa0a6", "#0072B2"
BANNER = "#e9eff1"

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 6.5, "axes.titlesize": 7, "axes.labelsize": 6.5,
                     "xtick.labelsize": 6, "ytick.labelsize": 6, "legend.fontsize": 6, "axes.linewidth": 0.5,
                     "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2, "ytick.major.size": 2,
                     "pdf.fonttype": 42, "svg.fonttype": "none", "axes.spines.top": False, "axes.spines.right": False})


# ==== data (the calculator's functions) ===============================================================================
def screen_design_data(screen: str = "gasperini_cis", budget: float | None = None) -> dict:
    data = fig6.load(ART)
    ref = fig6.reference_screen(data["provenance"], screen)
    grid = design_model.design_grid(data, screen)
    costed = cost_model.design_costs(grid, n_units=int(ref["n_units"]), units_per_cell=float(round(ref["units_per_cell_mean"], 1)),
                                     params=cost_model.CostParameters())
    designs = fx.screen_designs(CFG, data, screen=screen, budget=budget)   # shared with the app and the vignettes
    budget = float(designs["recommended"]["budget"])
    costed["affordable"] = costed["cost"] <= budget                      # the same discrete cost as the grid and the recommendation
    rec, original_cells, orig_grid = designs["recommended"], designs["original_cells"], designs["original_grid"]
    pairs = fig6.eligible_pairs(data["pairs"], screen, 0.0)
    at_rec = fig6.pairs_at(pairs, screen, rec["cells"], rec["depth"])
    at_orig = fig6.pairs_at(pairs, screen, *orig_grid)
    unit = str(grid["cells_unit"].iloc[0]).replace("cells per target", "cells per perturbation")
    # panel c: mean power of the same true effects against effect size, from the calculator's cis model (default_engine),
    # within its simulated range (10-50 % decrease); the simulated screens give the check at the 35 % of b-d
    engine = default_engine("gasperini")             # the calculator's cis power model (as app page 1)
    curve = (fig6.effect_size_curve({"original": (at_orig, *orig_grid), "recommended": (at_rec, rec["cells"], rec["depth"])}, engine)
             if screen.startswith("gasperini") else pd.DataFrame())
    sim_effects = fig6.simulated_effect_sizes(engine)
    spec = data["provenance"]["grids"][screen].get("spec", {})
    return {"screen": screen, "unit": unit, "n_elements": spec.get("n_elements"), "bh_denominator": int(grid["bh_denominator"].iloc[0]),
            "ref": ref, "costed": costed, "budget": budget, "rec": rec, "original_cells": original_cells,
            "orig_grid": orig_grid, "at_rec": at_rec, "at_orig": at_orig, "effect_curve": curve,
            "sim_effects": sim_effects, "p_cutoff": float(engine.pairs["p_cutoff"].iloc[0]),
            "anchors": {"original": fig6.effect_anchor_points(data.get("effect_anchors"), screen, *orig_grid),
                        "recommended": fig6.effect_anchor_points(data.get("effect_anchors"), screen, rec["cells"], rec["depth"])},
            "replicates": int(grid["replicates"].max()), "n_planted": int(data["provenance"]["grids"][screen].get("planted_pairs", 0)),
            "designs": designs}


def locus_data(sd: dict) -> dict:
    reference = build_gasperini_cis_reference(
        pair_table_path=str(ART / "GSE120861_gene_gRNAgroup_pair_table.at_scale.txt.gz"), baseline_path=str(BASELINE),
        detection_path=str(ART / "gene_detection_summary.parquet"))
    depth_umis = float(reference_depth_counts(str(BASELINE)))
    engine = default_engine("gasperini")
    coverage = pd.read_csv(ART / "gasperini_element_coverage.csv").set_index("element")
    designs = fx.cis_designs(CFG, sd["designs"], engine)    # as the app and the vignette
    results = {}
    for name, (cells, depth) in designs.items():
        results[name] = evaluate_cis_element(reference=reference, element=ELEMENT, window_bp=WINDOW_BP, effect_percent=EFFECT,
                                             cells_per_guide=cells, depth_multiplier=depth, target_power=TARGET, model=engine)
    observed = pd.read_parquet(ROOT / CFG["cis"]["observed"], columns=["element", "gene", "effect_lfc", "q_value"])
    observed = observed.loc[observed["element"].astype(str).eq(ELEMENT)].drop_duplicates("gene")
    here = reference.loc[reference["element"].astype(str).eq(ELEMENT)].iloc[0]
    others = reference.loc[reference["element_chr"].astype(str).eq(str(here["element_chr"]))
                           & ~reference["element"].astype(str).eq(ELEMENT)
                           & ~reference["general_group"].astype(str).isin(["NTC", "positive_ctrl", "TSS"]),
                           ["element", "element_position"]].drop_duplicates("element")
    models = pd.read_parquet(ART / "gasperini_gene_models.parquet")
    return {"designs": designs, "results": results, "observed": observed, "chrom": str(here["element_chr"]),
            "start": float(here["element_position"]), "end": float(here["element_end"]), "others": others, "models": models,
            "depth_umis": depth_umis, "n_guides": int(coverage.loc[ELEMENT, "n_guides"]),
            "cells_any_guide": int(coverage.loc[ELEMENT, "cells_any_guide"])}


def gene_set_data(sd: dict, x952: Path | None, baseline: Path = BASELINE, effect_percent: float = TRANS_EFFECT,
                  designs: dict | None = None) -> dict:
    gene_reference = load_gene_reference(str(baseline))
    depth_umis = float(reference_depth_from_gene_reference(gene_reference))
    programs = pd.read_csv(ROOT / "data" / "collectri_programs.tsv", sep="\t")
    targets = collectri_targets(programs, TF)
    match = match_target_genes(targets, gene_reference)
    engine = default_engine(CFG["trans"]["power_model"])
    if designs is None:                                  # the screen-wide change applied to this perturbation (as the app)
        designs = fx.trans_designs(CFG, sd["designs"], engine)
    results, summaries = {}, {}
    for name, (cells, depth) in designs.items():
        r = evaluate_target_program(match.matched, effect_percent=effect_percent, cells_per_guide=cells, depth_multiplier=depth,
                                    target_power=TARGET, min_reference_expression=MIN_EXPRESSION, direction="decrease", model=engine)
        results[name] = r
        summaries[name] = summarize_target_program(r, TARGET, n_requested=len(targets), n_matched_before_filter=len(match.matched),
                                                   n_unmatched=len(match.unmatched), n_ambiguous=len(match.ambiguous))
    observed = None
    if x952 is not None and x952.is_file():
        eff = pd.read_csv(x952)
        eligible = set(results["original"].loc[results["original"]["power"].notna(), "gene_id"].astype(str))
        observed = fx.observed_set_calls(eff, X952, eligible, float(CFG["trans"]["observed_q"]))
    # every annotated target with the reason it is or is not in g (shared with the supplement's other screens)
    elig = fx.target_eligibility(match, results["original"], MIN_EXPRESSION)
    settest = None
    if x952 is not None and x952.is_file():
        settest = set_test_data(eff, match, designs, engine, programs, gene_reference, effect_percent)
    return {"designs": designs, "results": results, "summaries": summaries, "observed": observed, "n_annotated": len(targets),
            "depth_umis": depth_umis, "eligibility": elig, "settest": settest,
            "simple": fx.simple_set_test(CFG, match, designs, engine, gene_reference)}


SIMPLE = CFG["trans"]["set_test_simple"]


def set_test_data(eff: pd.DataFrame, match, designs: dict, engine, programs: pd.DataFrame, gene_reference: pd.DataFrame,
                  effect_percent: float) -> dict:
    """Power of the gene-set test against the targets' lnFC (Figure 5i): the shared function, as the vignette; plus the
    sensitivity analysis with every expressed target (67 for GATA1; real-screen test only)."""
    st = fx.set_test(CFG, eff, match, designs, engine, programs, gene_reference)
    sens = fx.set_test_sensitivity(CFG, eff, match, designs, engine, programs, gene_reference)
    sym = gene_reference.drop_duplicates("gene_id").set_index("gene_id")["gene_symbol"].astype(str)
    sens["added_symbols"] = [sym.get(g, g) for g in sens["without_estimate"]]
    st["sensitivity"] = sens
    return st


# ==== print size ======================================================================================================
# Luca's 16 Dec review: "check stars, prices and grid labels at print size". The Letter layout (luca_layout/) shrinks each
# panel of this draft by its own factor (layout box / crop, x the page scale); these are the smallest font sizes (pt, in
# this draft) that print at >= 5 pt there. luca_layout/print_size_check.py checks the printed pages.
MIN_FONT_MAIN = {"b": 6.8, "c": 6.3, "d": 5.6, "g": 6.4, "h": 5.8, "i": 6.6}
MIN_FONT_SUPPLEMENT = {"a": 5.4, "b": 5.3, "c": 5.4, "d": 5.8, "e": 5.2, "f": 4.7, "g": 5.4, "h": 4.3}


def enforce_min_font(axes, min_pt: float) -> None:
    """Raise every non-empty text of the given axes (ticks, labels, legends, annotations) to at least min_pt."""
    from matplotlib.text import Text
    for ax in axes:
        if ax is None:
            continue
        for t in ax.findobj(Text):
            if t.get_text().strip() and t.get_fontsize() < min_pt:
                t.set_fontsize(min_pt)
        for name, axis in (("x", ax.xaxis), ("y", ax.yaxis)):   # labels made at draw time (log axes) follow the axis setting
            ticks = axis.get_major_ticks()
            if ticks and ticks[0].label1.get_fontsize() < min_pt:
                ax.tick_params(axis=name, which="both", labelsize=min_pt)


def plain_log_ticks(axis) -> None:
    """0.1 / 1 / 10 / 100 instead of 10^-1 ... (the superscripts print below 4 pt)."""
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
    axis.set_major_locator(LogLocator(base=10))
    axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    axis.set_minor_formatter(NullFormatter())


# ==== panels ==========================================================================================================
def _label(ax, letter: str, title: str):
    return ax.set_title(f"$\\bf{{{letter}}}$  {title}", loc="left", pad=4)


def panel_b(ax, d: dict, cax=None, tile_font: float = 6.8) -> None:
    c = d["costed"]
    cells = sorted(c["cells_level"].astype(int).unique())
    depths = sorted(c["depth"].astype(float).unique())
    umis = [float(c.loc[np.isclose(c["depth"], x), "umis_per_cell"].iloc[0]) for x in depths]
    z = np.full((len(cells), len(depths)), np.nan)
    cost = np.full_like(z, np.nan)
    ok = np.zeros_like(z, dtype=bool)
    for _, r in c.iterrows():
        i, j = cells.index(int(r["cells_level"])), depths.index(float(r["depth"]))
        z[i, j], cost[i, j], ok[i, j] = r["planted_recovery_mean"], r["cost"], r["affordable"]
    im = ax.imshow(np.ma.masked_invalid(z), origin="lower", cmap="viridis", vmin=0, vmax=1, aspect="auto")
    for i in range(len(cells)):
        for j in range(len(depths)):
            if np.isfinite(z[i, j]):
                money = f"{cost[i, j] / 1e6:.1f}M" if cost[i, j] >= 1e6 else f"{cost[i, j] / 1000:,.0f}"   # $K; units in the key
                ax.text(j, i, f"{100 * z[i, j]:.0f}\n{money}", ha="center", va="center", fontsize=tile_font,
                        color="white" if z[i, j] < 0.6 else DARK, linespacing=0.9)
    xs, ys = [], []                                     # budget boundary: right edge of the last affordable design per row
    for i in range(len(cells)):
        cols = [j for j in range(len(depths)) if np.isfinite(z[i, j]) and ok[i, j]]
        edge = (max(cols) + 0.5) if cols else -0.5
        xs += [edge, edge]
        ys += [i - 0.5, i + 0.5]
    ax.plot(xs, ys, color="white", lw=2.2, solid_capstyle="butt")
    ax.plot(xs, ys, color="#C2410C", lw=1.0, ls=(0, (3, 1.5)), label=f"budget ${d['budget']:,.0f}")
    oi, oj = cells.index(d["orig_grid"][0]), depths.index(d["orig_grid"][1])
    ax.add_patch(patches.Rectangle((oj - 0.47, oi - 0.47), 0.94, 0.94, fill=False, ec=ORIGINAL_RED, lw=1.3))
    ri, rj = cells.index(d["rec"]["cells"]), depths.index(d["rec"]["depth"])
    ax.plot(rj + 0.5, ri + 0.5, marker="*", ms=9, mfc=ORANGE, mec=DARK, mew=0.5, ls="", clip_on=False, zorder=5)  # tile corner
    ax.set_xticks(range(len(depths)), [f"{u / 1000:.0f}" for u in umis])
    ax.set_yticks(range(len(cells)), [f"{x:,}" for x in cells])
    ax.set_xlabel("Sequencing depth (thousand UMIs per cell)")
    ax.set_ylabel(d.get("unit", "cells per guide").capitalize())
    ax.spines[["top", "right"]].set_visible(True)
    short = d.get("unit", "cells per guide").replace("cells per ", "cells/")
    handles = [patches.Patch(fc="none", ec=ORIGINAL_RED, lw=1.2,
                             label=f"original ({d['original_cells']:,.0f} {short}; simulated as {d['orig_grid'][0]})"),
               plt.Line2D([], [], marker="*", ms=7, mfc=ORANGE, mec=DARK, mew=0.5, ls="", label="recommended"),
               plt.Line2D([], [], color="#C2410C", lw=1, ls=(0, (3, 1.5)), label=f"budget ${d['budget'] / 1000:,.0f}K"),
               patches.Patch(fc="none", ec="none", label="tile: average power (%), cost ($K)")]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(-0.30, -0.25), ncol=1, frameon=False, handlelength=1.2,
              borderaxespad=0, fontsize=5.6, labelspacing=0.25)
    if cax is not None:
        cb = plt.colorbar(im, cax=cax)
        cb.set_ticks([0, 0.25, 0.5, 0.75, 1.0], labels=["0", "25", "50", "75", "100"])
        # under the bar, left-aligned: a side label runs into the next panel, one on top falls outside the layout's crop
        cb.ax.text(0, -0.05, "Power\n(%)", transform=cb.ax.transAxes, ha="left", va="top", fontsize=5.8, linespacing=1.0)
        cb.ax.tick_params(labelsize=5.6, width=0.4, length=1.5)
        cb.outline.set_linewidth(0.4)


def _binned(at: pd.DataFrame) -> pd.DataFrame:
    return fig6.power_by_expression(at, n_bins=8)


def panel_c(ax, d: dict, cax=None, legend_below: bool = False) -> None:
    at = d["at_rec"]
    sc = ax.scatter(at["population_mean_umis"], at["pair_power"], c=np.log10(at["baseline_theta"]), cmap="viridis", s=4,
                    lw=0, alpha=0.85, vmin=-1.5, vmax=1.5)
    for frame, color, name, ls in ((d["at_orig"], ORIG_COLOR, "original", "--"), (at, REC_COLOR, "recommended", "-")):
        b = _binned(frame)
        ax.plot(b["population_mean_umis"], b["pair_power"], color=color, lw=1.1, ls=ls, label=f"{name}: mean {frame['pair_power'].mean():.0%}")
    ax.axhline(TARGET, color=DARK, lw=0.5, ls=":")
    ax.set_xscale("log")
    plain_log_ticks(ax.xaxis)
    ax.set_ylim(-0.03, 1.03)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "25", "50", "75", "100"])
    ax.set_xlabel("Target-gene expression (mean UMIs per cell)")
    ax.set_ylabel("Power of each true effect (%)")
    # legend under the axis, never over the data; its title names the design of the dots (2 Dec notes)
    unit = d.get("unit", "cells per guide").replace("cells per ", "cells/")
    n = f"{len(at):,}"
    handles = [plt.Line2D([], [], color=ORIG_COLOR, lw=1.1, ls="--",
                          label=f"original design: {d['at_orig']['pair_power'].mean():.0%}"),
               plt.Line2D([], [], color=REC_COLOR, lw=1.1,
                          label=f"recommended design: {at['pair_power'].mean():.0%}")]
    ax.legend(handles=handles, frameon=False, handlelength=1.6, fontsize=4.5, ncol=1, loc="upper left",
              bbox_to_anchor=(-0.22, -0.28), alignment="left", title_fontsize=4.5, borderaxespad=0,
              title=f"dots: recommended design ({d['rec']['cells']} {unit}, {d['rec']['depth']:g}×)\nmean power of the {n} effects:")
    if cax is not None:
        cb = plt.colorbar(sc, cax=cax)
        cb.ax.set_title("log10 θ", fontsize=4.8, loc="left", pad=3)
        cb.ax.tick_params(labelsize=5, width=0.4, length=1.5)
        cb.outline.set_linewidth(0.4)


def _umis(depth_umis: float, depth: float) -> str:
    return f"{depth_umis * depth / 1000:.1f}K UMIs/cell"


def panel_effect(ax, d: dict) -> None:
    """Average power of the true effects against the assumed effect size, both designs (panel d).

    Curves: the calculator's cis model, which interpolates between the effect sizes it was simulated at (triangles);
    dots: the simulated screens of b at the 35 % of b-c."""
    cu = d["effect_curve"]
    for name, color, frame in (("original", ORIG_COLOR, d["at_orig"]), ("recommended", REC_COLOR, d["at_rec"])):
        c = cu.loc[cu["design"].eq(name)].sort_values("effect_percent")
        ax.plot(c["effect_percent"], c["mean_power"], color=color, lw=1.3)
        pts = d.get("anchors", {}).get(name) or [(EFFECT, frame["pair_power"].mean())]     # direct simulations
        ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", ms=4.2, mfc="white", mec=color, mew=1.1, ls="", zorder=5)
    for e in d["sim_effects"]:
        ax.plot(e, 0.0, marker="^", ms=4, color="#5f6368", ls="", clip_on=False, zorder=6, transform=ax.get_xaxis_transform())
    ax.axvline(EFFECT, color="#9aa0a6", lw=0.5, ls="--", zorder=0)
    ax.axhline(TARGET, color=DARK, lw=0.5, ls=":")
    ticks = [10, 20, 30, 40, 50]
    ax.set_xticks(ticks, [f"{t}\n{np.log(1 - t / 100):.2f}".replace("-", "−") for t in ticks], linespacing=1.15, fontsize=5.8)
    ax.set_xlim(cu["effect_percent"].min(), cu["effect_percent"].max())
    ax.set_ylim(-0.03, 1.03)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "25", "50", "75", "100"])
    ax.set_xlabel("Effect, % decrease (lnFC)")
    ax.set_ylabel("Average power (%)")
    unit = d.get("unit", "cells per guide").replace("cells per ", "cells/")
    um = float(d["ref"]["mean_umis_per_cell"])
    (oc, od), rc, rd = d["orig_grid"], d["rec"]["cells"], d["rec"]["depth"]
    handles = [plt.Line2D([], [], color=ORIG_COLOR, lw=1.3, label="original"),
               plt.Line2D([], [], color=REC_COLOR, lw=1.3, label="recommended")]
    ax.legend(handles=handles, frameon=False, handlelength=1.3, fontsize=5.4, loc="lower right", bbox_to_anchor=(1.0, 0.08),
              borderaxespad=0.3, labelspacing=0.3)    # the empty corner under the curves; circles and triangles: row text, legend


def group_table(d: dict, n: int = GROUPS) -> pd.DataFrame:
    """Average power by expression quantile, original vs recommended (the calculator's function, as app page 1)."""
    return fig6.expression_quantile_table({"original": d["at_orig"], "recommended": d["at_rec"]}, n)


def panel_d(ax, d: dict, n: int = GROUPS) -> None:
    """Average power by expression quantile (panel c of the main figure; the supplement's expression panel)."""
    q = group_table(d, n)
    x = np.arange(len(q))
    w = 0.38
    err = {"elinewidth": 0.5, "capsize": 1.2, "capthick": 0.5, "ecolor": DARK}
    ax.bar(x - w / 2, q["original"], w, yerr=q["original_se"], error_kw=err, color=ORIG_COLOR, label="original")
    ax.bar(x + w / 2, q["recommended"], w, yerr=q["recommended_se"], error_kw=err, color=REC_COLOR, label="recommended")
    if n <= 5:                                        # values on both bars, so the gain per group can be read
        for off, col in ((-w / 2, "original"), (w / 2, "recommended")):
            for xi, v in zip(x + off, q[col]):
                inside = v > 0.3
                ax.text(xi, v - 0.04 if inside else v + 0.08, f"{100 * v:.0f}", ha="center", va="top" if inside else "bottom",
                        rotation=90, fontsize=5.2, color="white" if inside else DARK)
    ax.axhline(TARGET, color=DARK, lw=0.5, ls=":")
    labels = [f"Q{i}" for i in range(1, n + 1)]
    labels[0] += "\nlowest"
    labels[-1] += "\nhighest"
    ax.set_xticks(x, labels, fontsize=5.8, linespacing=1.1)
    ax.set_xlabel("Target-gene expression" + (" quintile" if n == 5 else " group"))
    ax.set_ylim(0, 1.08)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "25", "50", "75", "100"])
    ax.set_ylabel("Average power (%)")
    ax.legend(loc="upper left", bbox_to_anchor=(-0.30, -0.36), ncol=2, frameon=False, handlelength=1, columnspacing=0.8)


def panel_e(ax, d: dict) -> None:
    """Locus view: gene models coloured by predicted power at the original design (no observed hits: 4 Dec call)."""
    res = d["results"]["original"].copy()
    res["gene"] = res["gene"].astype(str)
    res["tss"] = pd.to_numeric(res["gene_position"], errors="coerce")
    res = res.loc[res["tss"].notna()].copy()
    mod = d["models"].drop_duplicates("gene").set_index("gene")
    inm = res["gene"].isin(mod.index)
    res["start"] = np.where(inm, res["gene"].map(mod["start"]), res["tss"]).astype(float)
    res["end"] = np.where(inm, res["gene"].map(mod["end"]), res["tss"]).astype(float)
    res["strand"] = np.where(inm, res["gene"].map(mod["strand"]), "+")
    est = res["power"].notna() & res["status"].isin(["below_target", "powered"])
    meets = est & (res["power"] >= TARGET)
    fs = 5.6
    labels = res["gene_symbol"].astype(str) + np.where(meets, " ✓", "")
    lo = min(res["start"].min(), d["start"]) - 0.02 * 2 * WINDOW_BP
    hi = max(res["end"].max(), d["end"]) + 0.02 * 2 * WINDOW_BP
    span = hi - lo
    fig_w = ax.get_position().width * ax.figure.get_figwidth()
    char = span * (fs * 0.66 / 72) / fig_w             # genomic width of one character (generous: no touching labels)
    centre = (res["start"] + res["end"]) / 2
    half = labels.str.len() * char / 2
    rows = _pack_rows(np.minimum(res["start"], centre - half).to_numpy(float), np.maximum(res["end"], centre + half).to_numpy(float),
                      gap=0.022 * span)
    step = 1.25
    res["y"] = -1.0 - rows * step
    n_rows = int(rows.max()) + 1
    bottom = -1.0 - (n_rows - 1) * step - 0.85
    oe = d["others"].loc[d["others"]["element_position"].between(lo, hi)]
    ax.vlines(oe["element_position"] / 1e6, -0.18, 0.18, color="#9aa0a6", lw=0.6)
    w = max(d["end"] - d["start"], 0.004 * span)
    mid = (d["start"] + d["end"]) / 2
    ax.add_patch(patches.Rectangle(((mid - w / 2) / 1e6, -0.26), w / 1e6, 0.52, fc=ORANGE, ec="#a86b00", lw=0.4, zorder=3))
    ax.vlines(mid / 1e6, bottom + 0.2, -0.3, color=ORANGE, lw=0.6, ls=(0, (3, 2)), zorder=1)
    ax.text(mid / 1e6, 0.42, f"enhancer {ELEMENT.split('_')[0]}", ha="center", va="bottom", fontsize=fs, color="#a86b00",
            fontweight="bold")
    for idx, g in res.iterrows():
        y = float(g["y"])
        ok = bool(est.loc[idx])
        color = POWER_CMAP(float(np.clip(g["power"], 0, 1))) if ok else GREY
        ax.plot([g["start"] / 1e6, g["end"] / 1e6], [y, y], color=color, lw=1.0 if ok else 0.7, ls="-" if ok else ":",
                solid_capstyle="butt", zorder=2)
        gid = str(g["gene"])
        if gid in mod.index:
            for xs, xe in zip(mod.loc[gid, "exon_starts"], mod.loc[gid, "exon_ends"]):
                ax.add_patch(patches.Rectangle((xs / 1e6, y - 0.18), max(float(xe) - float(xs), 0.0008 * span) / 1e6, 0.36,
                                               fc=color, ec="none", zorder=2))
        sign = 1 if g["strand"] == "+" else -1
        tip = g["tss"] + sign * 0.014 * span
        ax.plot([g["tss"] / 1e6, g["tss"] / 1e6, tip / 1e6], [y + 0.18, y + 0.46, y + 0.46], color="#5f6368", lw=0.45, zorder=2)
        ax.plot(tip / 1e6, y + 0.46, marker=">" if sign > 0 else "<", ms=1.8, color="#5f6368", zorder=2)
        text = str(g["gene_symbol"])
        ax.text(centre.loc[idx] / 1e6, y - 0.32, text, ha="center", va="top", fontsize=fs, color=DARK if ok else "#80868b")
        if meets.loc[idx]:
            tight = char * 0.55 / 0.66
            ax.text(centre.loc[idx] / 1e6 + len(text) * tight / 2e6, y - 0.32, " ✓", ha="left", va="top", fontsize=fs,
                    color=GREEN, fontweight="bold")
    ax.set_xlim(lo / 1e6, hi / 1e6)
    ax.set_ylim(bottom, 0.9)
    ax.set_yticks([])
    ax.spines[["left", "top", "right"]].set_visible(False)
    ax.set_xlabel(f"{d['chrom']} position (Mb, GRCh37)")
    ax.text(0.0, -0.27, f"✓ ≥ {TARGET:.0%} predicted power   ·   dotted grey: no estimate (gene not in the fit)",
            transform=ax.transAxes, ha="left", va="top", fontsize=5.6, color="#5f6368")
    sm = plt.cm.ScalarMappable(cmap=POWER_CMAP, norm=plt.Normalize(0, 1))
    cax = ax.inset_axes([1.01, 0.10, 0.018, 0.55])
    cb = plt.colorbar(sm, cax=cax)
    cb.set_ticks([0, 0.25, 0.5, 0.75, 1.0], labels=["0", "25", "50", "75", "100"])
    cb.set_label("Predicted power (%)", fontsize=6)
    cb.ax.tick_params(labelsize=5.6, width=0.4, length=1.5)
    cb.outline.set_linewidth(0.4)


IGV_PNG: Path | None = None                               # --igv: the IGV.js rendering of panel e (igv_locus.py)
IGV_SVG: Path | None = None                               # --igv-svg: the same, as vector, merged into the figure's SVG/PDF


def panel_e_igv(ax, png: Path | None) -> None:
    """Panel e as rendered by IGV.js (igv_locus.py): elements and genes coloured by predicted power, with the colour bar.
    With png=None the axes stay empty and the IGV SVG is merged in at their position (compose_with_igv)."""
    if png is not None:
        ax.imshow(plt.imread(png), interpolation="lanczos")
    ax.set_axis_off()
    ax.text(0.0, -0.04, f"✓ ≥ {TARGET:.0%} predicted power (original design)\ngrey: no estimate (gene not in the fit)   ·   "
            "orange: the selected enhancer", transform=ax.transAxes, ha="left", va="top", fontsize=5.6, color="#5f6368",
            linespacing=1.4)
    sm = plt.cm.ScalarMappable(cmap=POWER_CMAP, norm=plt.Normalize(0, 1))
    cax = ax.inset_axes([1.01, 0.10, 0.018, 0.55])
    cb = plt.colorbar(sm, cax=cax)
    cb.set_ticks([0, 0.25, 0.5, 0.75, 1.0], labels=["0", "25", "50", "75", "100"])
    cb.set_label("Predicted power (%)", fontsize=6)
    cb.ax.tick_params(labelsize=5.6, width=0.4, length=1.5)
    cb.outline.set_linewidth(0.4)


def locus_table(d: dict) -> pd.DataFrame:
    """Genes with an estimate, nearest first; the observed q-values stay in this table (source data), not in the figure."""
    return fx.locus_table(d["results"], d["observed"])


def panel_f(ax, d: dict) -> None:
    t = locus_table(d)
    headers = ["Gene", "Mean\nUMIs/cell", "kb", "Original", "Recom-\nmended"]
    xs = [0.0, 0.46, 0.59, 0.73, 0.97]
    aligns = ["left", "right", "right", "center", "center"]
    ax.set_axis_off()
    n = len(t)
    top, step = 0.84, min(0.048, 0.80 / max(n, 1))
    for x, h, a in zip(xs, headers, aligns):
        ax.text(x, 1.0, h, ha=a, va="top", fontsize=5.1, fontweight="bold", transform=ax.transAxes, linespacing=1.2)
    ax.plot([0, 1.03], [top, top], color=DARK, lw=0.4, transform=ax.transAxes, clip_on=False)
    for i, row in enumerate(t.itertuples()):
        y = top - (i + 0.9) * step
        umis = row.mean_umis_per_cell
        umis_txt = "—" if not np.isfinite(umis) else (f"{umis:.2f}" if umis < 10 else f"{umis:.0f}")
        for x, v, a in zip(xs[:3], (row.gene_symbol, umis_txt, f"{row.distance_bp / 1000:,.0f}"), aligns[:3]):
            ax.text(x, y, v, ha=a, va="center", fontsize=5.6, transform=ax.transAxes)
        for x, p in zip(xs[3:5], (row.original, row.recommended)):
            ok = p >= TARGET
            ax.text(x, y, f"{p:.0%}" + (" ✓" if ok else ""), ha="center", va="center", fontsize=5.6, transform=ax.transAxes,
                    color=GREEN if ok else DARK, fontweight="bold" if ok else "normal")
    total = int(len(d["results"]["original"]))
    (oc, od), (rc, rd) = d["designs"]["original"], d["designs"]["recommended"]
    ax.text(0.0, top - (n + 0.6) * step,
            f"Original: {oc} cells/guide, {_umis(d['depth_umis'], od)}\nRecommended: {rc} cells/guide, {_umis(d['depth_umis'], rd)}\n"
            f"{n} of {total} genes within ±1 Mb; {total - n} not in the fit", ha="left", va="top", fontsize=5.2,
            color="#5f6368", transform=ax.transAxes, linespacing=1.3)


def panel_g(ax, d: dict, names: dict | None = None, unit: str = "cells/guide") -> None:
    """names: display name per design (default the key); unit: the cell unit of the designs."""
    names = names or {}
    for name, color, filled in (("original", ORIG_COLOR, False), ("recommended", REC_COLOR, True)):
        r = d["results"][name]
        r = r.loc[r["power"].notna()]
        cells, depth = d["designs"][name]
        ax.scatter(r["reference_expression"], r["power"], s=6, lw=0.5, alpha=0.9,
                   facecolors=color if filled else "none", edgecolors=color,
                   label=f"{names.get(name, name)}: {cells} {unit}, {_umis(d['depth_umis'], depth)}\n"
                         f"{int((r['power'] >= TARGET).sum())}/{len(r)} targets ≥ {TARGET:.0%}")
    ax.axhline(TARGET, color=DARK, lw=0.5, ls=":")
    ax.set_xscale("log")
    plain_log_ticks(ax.xaxis)
    ax.set_ylim(-0.03, 1.03)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "25", "50", "75", "100"])
    ax.set_xlabel("Target-gene expression (mean UMIs per cell)")
    ax.set_ylabel("Predicted power per gene (%)")
    ax.legend(loc="upper left", bbox_to_anchor=(-0.30, -0.30), frameon=False, handletextpad=0.2, fontsize=5.6, markerscale=0.8,
              borderaxespad=0)


def panel_h(ax, d: dict) -> None:
    """Supplement: predicted recovery under the two designs and recovery observed in the real screen (percent)."""
    predicted, observed = [], []
    for name, color in (("original", ORIG_COLOR), ("recommended", REC_COLOR)):
        r = d["results"][name]
        r = r.loc[r["power"].notna()]
        cells, depth = d["designs"][name]
        expected = float(r["power"].sum())
        predicted.append((f"{name}\n{cells} cells/guide\n{depth:g}× depth", expected, len(r), color,
                          f"{expected:.0f}/{len(r)}  ({int((r['power'] >= TARGET).sum())} ≥ {TARGET:.0%})"))
    if d["observed"] is not None:
        for i, o in enumerate(d["observed"].itertuples(), 1):
            name = (f"{TF} enhancer\nguides {i}" if o.element.startswith("chrX.952") else o.element)
            cells = getattr(o, "cells", None)
            observed.append((name + (f", {cells:,} cells" if cells else ""), o.n_called, o.n_eligible, DARK,
                             f"{o.n_called}/{o.n_eligible}"))
    ys, rows, heads = [], [], []
    y = 0.0
    for title, group in (("Observed (real screen)", observed), ("Predicted (simulated screens)", predicted)):
        if not group:
            continue
        for row in reversed(group):
            ys.append(y)
            rows.append(row)
            y += 1.0
        heads.append((title, y - 0.35))
        y += 0.9
    for yi, (label, k, n, color, text) in zip(ys, rows):
        v = 100 * k / n
        ax.barh(yi, v, color=color, height=0.62)
        inside = v > 45
        ax.text(v - 2 if inside else v + 2, yi, text, va="center", ha="right" if inside else "left", fontsize=4.4,
                color="white" if inside else DARK)
    for title, yh in heads:
        ax.text(0, yh, title, ha="left", va="bottom", fontsize=4.8, fontweight="bold", color=DARK)
    ax.set_yticks(ys, [r[0] for r in rows], fontsize=4.4, linespacing=1.15)
    ax.set_ylim(-0.6, y - 0.6)
    ax.set_xlim(0, 100)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel(f"Eligible {TF} targets recovered (%)")


H_LEFT = -0.72                    # h: where the panel letter, the headings and the bar labels start (axes fraction)


def panel_h_counts(ax, d: dict, obs_heading: str = "Observed: real guide groups (q < 0.1)", names: dict | None = None,
                   predicted_word: str = "Expected") -> None:
    """Expected calls if every eligible target changes (model) and observed calls of the two real guide groups."""
    names = names or {}
    import matplotlib.transforms as mtransforms
    n = int(d["results"]["original"]["power"].notna().sum())
    predicted, observed = [], []
    for name, color in (("original", ORIG_COLOR), ("recommended", REC_COLOR)):
        r = d["results"][name]
        cells, depth = d["designs"][name]
        expected = float(r["power"].dropna().sum())
        predicted.append((names.get(name, name), expected, color, f"{expected:.1f}"))      # designs as in g (its legend)
    if d["observed"] is not None:
        for i, o in enumerate(d["observed"].itertuples(), 1):
            observed.append((f"guide group {i}" if str(o.element).startswith("chrX.952") else str(o.element), o.n_called,
                             DARK, f"{o.n_called}"))
    ys, rows, heads = [], [], []
    y = 0.0
    for title, group in ((obs_heading, observed),
                         (f"{predicted_word}: all {n} targets change by {TRANS_EFFECT:.0f}%", predicted)):
        if not group:
            continue
        for row in reversed(group):
            ys.append(y)
            rows.append(row)
            y += 1.0
        heads.append((title, y - 0.40))
        y += 0.9
    for yi, (label, k, color, text) in zip(ys, rows):
        ax.barh(yi, k, color=color, height=0.62, zorder=2)
        inside = k > 0.45 * n
        ax.text(k - 1 if inside else k + 1, yi, text, va="center", ha="right" if inside else "left", fontsize=5.6,
                color="white" if inside else DARK, zorder=4)
    trans = mtransforms.blended_transform_factory(ax.transAxes, ax.transData)
    for title, yh in heads:
        ax.text(H_LEFT, yh, title, ha="left", va="bottom", fontsize=5.8, fontweight="bold", color=DARK, transform=trans)
    ax.set_yticks(ys, [r[0] for r in rows], fontsize=5.4, linespacing=1.1)
    ax.set_ylim(-0.6, y - 0.7)
    ax.set_xlim(0, n)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel(f"{TF} targets called (of {n})")


def panel_i(ax, d: dict | None = None, names: dict | None = None) -> None:
    """Power of the two-proportion gene-set test (Matthias, 18 Dec) against the share of targets that respond, at the
    original and the recommended design (one-sided Fisher, assumed background DE proportion), and an unrelated set."""
    sc = (d or {}).get("simple")
    if sc is None or sc.empty:
        ax.set_axis_off()
        return
    for name, color in (("original", ORIG_COLOR), ("recommended", REC_COLOR)):
        cu = sc.loc[sc["design"].eq(name)].sort_values("share_responding")
        cells, depth = d["designs"][name]
        ax.plot(100 * cu["share_responding"], cu["power"], color=color, lw=1.4,
                label=f"{(names or {}).get(name, name)}: {cells} cells/guide, {depth:g}x depth")
    fp = float(sc.loc[sc["design"].eq("unrelated set"), "power"].iloc[0])
    ax.axhline(fp, color="#C2410C", lw=1.1, ls=(0, (1, 1)), label="analytical null (nothing responds)")
    ax.text(0.97, fp + 0.04, f"analytical null {100 * fp:.1f}%", transform=ax.get_yaxis_transform(), ha="right", va="bottom",
            fontsize=5.6, color="#C2410C")
    ax.axhline(TARGET, color=DARK, lw=0.5, ls=":")
    hi = 100 * float(sc["share_responding"].max())
    ax.set_xlim(0, hi)
    ax.set_xticks([0, 10, 20, 30, 40][: int(hi // 10) + 1])
    ax.set_ylim(-0.03, 1.07)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "25", "50", "75", "100"])
    ax.set_xlabel("Targets that respond (%)", labelpad=9)   # short: a longer title reaches into panel h's crop in the layout
    ax.set_ylabel("Gene-set power (%)")
    ax.legend(loc="upper left", bbox_to_anchor=(-0.05, -0.36), frameon=False, fontsize=5.6, handlelength=1.6, borderaxespad=0,
              labelspacing=0.3)       # under its own column: further left it shows inside panel h's crop


def panel_i_matched(ax, d: dict | None = None) -> None:
    """The matched-set version (10-17 Dec), kept for the validation report: power at the original design only."""
    st = (d or {}).get("settest")
    if st is None:
        ax.set_axis_off()
        return
    c = st["curve"]
    mean = c.loc[c["set"].eq(TF) & c["guide_group"].eq("mean of the guide groups")]
    n_set = int(mean["n_set"].iloc[0])
    styles = {1.0: ("-", 1.3), 1 / 3: ((0, (4, 1.5)), 1.2), 0.1: ((0, (4, 1.2, 1.2, 1.2)), 1.1)}
    for share in sorted(mean["responding"].unique(), reverse=True):
        cu = mean.loc[np.isclose(mean["responding"], share)].sort_values("lfc")
        ls, lw = next((v for k, v in styles.items() if np.isclose(k, share)), ("-", 1.0))
        label = ("all" if np.isclose(share, 1) else "a third" if np.isclose(share, 1 / 3) else
                 f"{int(round(share * n_set))} of {n_set}")
        ax.plot(-cu["lfc"], cu["power"], color=DARK, lw=lw, ls=ls, label=f"{TF} targets, {label} respond")
    cu = c.loc[c["design"].eq("real screen")].sort_values("lfc")
    ax.plot(-cu["lfc"], cu["power"], color="#C2410C", lw=1.1, ls=(0, (1, 1)), label="unrelated gene sets (real screen)")
    ax.text(0.97, 0.10, f"unrelated sets {100 * cu['power'].mean():.0f}%", transform=ax.transAxes, ha="right", va="bottom",
            fontsize=5.6, color="#C2410C")
    ax.axhline(TARGET, color=DARK, lw=0.5, ls=":")
    ax.axvline(-TRANS_LFC, color="#9aa0a6", lw=0.5, ls="--", zorder=0)
    ax.text(0.97, 0.86, "original design", transform=ax.transAxes, ha="right", va="center", fontsize=5.6, color="#5f6368")
    ticks = [0.1, 0.3, 0.5]
    ax.set_xticks(ticks, [f"−{t:.1f}\n{100 * (1 - np.exp(-t)):.0f}%" for t in ticks], fontsize=5.8, linespacing=1.15)
    ax.set_xlim(0.1, 0.6)
    ax.set_ylim(-0.03, 1.07)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "25", "50", "75", "100"])
    ax.set_xlabel("lnFC of each target")
    ax.set_ylabel("Gene-set power (%)")
    ax.legend(loc="upper left", bbox_to_anchor=(-0.42, -0.36), frameon=False, fontsize=5.6, handlelength=1.6, borderaxespad=0,
              labelspacing=0.3)


# ==== workflow column (a): entry routes -> calculator -> row 1, and the input cards of rows 2 and 3 ====================
# Cartoon style of Logan's earlier figure: thin black lines, pastel gene boxes, bent TSS arrows, blue gRNAs, U-shaped loops.
GENE_FILL, GENE_EDGE = "#d4ecd9", "#5f9e70"
ELEM_FILL, ELEM_EDGE = "#f8cfa6", "#d9893d"
TF_FILL, TF_EDGE = "#c4e2f4", "#4a90c2"
GRNA = "#6fb1de"


def _tss(ax, x, y, strand=1, h=0.06, l=0.045):
    ax.plot([x, x, x + strand * l], [y, y + h, y + h], color="black", lw=0.6, zorder=5)
    ax.plot(x + strand * l, y + h, marker=">" if strand > 0 else "<", ms=2.0, color="black", zorder=5)


def _box(ax, x0, x1, y, h, fc, ec):
    ax.add_patch(patches.Rectangle((x0, y - h / 2), x1 - x0, h, fc=fc, ec=ec, lw=0.6, zorder=4))


def _grna(ax, x, y, s=1.0):
    """A gRNA: a blue wavy spacer with base ticks and a black hairpin."""
    t = np.linspace(0, 1, 40)
    ax.plot(x - 0.15 * s + 0.15 * s * t, y + 0.010 * s * np.sin(t * 3 * np.pi), color=GRNA, lw=0.9, zorder=5)
    for tt in np.linspace(0.12, 0.88, 5):
        xx = x - 0.15 * s + 0.15 * s * tt
        ax.plot([xx, xx], [y + 0.010 * s * np.sin(tt * 3 * np.pi), y + 0.010 * s * np.sin(tt * 3 * np.pi) + 0.02 * s],
                color=GRNA, lw=0.4, zorder=5)
    ax.plot([x, x + 0.01 * s], [y, y + 0.05 * s], color="black", lw=0.5, zorder=5)
    ax.add_patch(patches.Arc((x + 0.012 * s, y + 0.07 * s), 0.035 * s, 0.045 * s, theta1=-80, theta2=260, color="black", lw=0.5,
                             zorder=5))


def _cartoon_cis(ax):
    """An enhancer (or variant) with a gRNA, looping to the genes in its window (PPP2R5A example)."""
    y = 0.30
    ax.plot([0.02, 1.13], [y, y], color="black", lw=0.8, zorder=2)
    _box(ax, 0.10, 0.17, y, 0.07, ELEM_FILL, ELEM_EDGE)
    _grna(ax, 0.16, y + 0.10, 0.9)
    _box(ax, 0.42, 0.70, y, 0.08, GENE_FILL, GENE_EDGE)
    _tss(ax, 0.42, y + 0.04)
    _box(ax, 0.86, 1.08, y, 0.08, GENE_FILL, GENE_EDGE)
    _tss(ax, 0.86, y + 0.04)
    ax.add_patch(patches.Arc(((0.135 + 0.42) / 2, y - 0.035), 0.285, 0.20, theta1=180, theta2=360, color="black", lw=0.9, zorder=3))
    ax.add_patch(patches.Arc(((0.135 + 0.86) / 2, y - 0.035), 0.725, 0.30, theta1=180, theta2=360, color="black", lw=0.6,
                             ls=(0, (2, 1.5)), zorder=3))
    ax.text(0.02, 0.58, "PPP2R5A enhancer", ha="left", va="center", fontsize=5.4, color=ELEM_EDGE, fontweight="bold")
    ax.annotate("", xy=(0.02, 0.035), xytext=(1.13, 0.035), arrowprops={"arrowstyle": "<->", "color": "#5f6368", "lw": 0.5,
                                                                        "mutation_scale": 4})
    ax.text(0.575, 0.035, "±1 Mb window", ha="center", va="center", fontsize=5.2, color=DARK,
            bbox={"fc": "white", "ec": "none", "pad": 0.4})


def _cartoon_trans(ax):
    """gRNAs against the GATA1 enhancer; GATA1 regulates a set of target genes (CollecTRI)."""
    y = 0.34
    ax.plot([0.02, 0.50], [y, y], color="black", lw=0.8, zorder=2)
    _box(ax, 0.05, 0.11, y, 0.07, ELEM_FILL, ELEM_EDGE)
    _box(ax, 0.20, 0.42, y, 0.08, TF_FILL, TF_EDGE)
    _tss(ax, 0.20, y + 0.04)
    for gx, gy in ((0.10, 0.58), (0.19, 0.62)):          # gRNAs, a blunt arrow onto the enhancer
        _grna(ax, gx, gy, 0.75)
    ax.plot([0.08, 0.08], [0.55, y + 0.05], color="black", lw=0.5, zorder=5)
    ax.plot([0.065, 0.095], [y + 0.05, y + 0.05], color="black", lw=0.7, zorder=5)
    ax.text(0.31, y - 0.085, TF, ha="center", va="top", fontsize=5.4, color=DARK, fontweight="bold")
    ax.text(0.0, y - 0.20, "enhancer", ha="left", va="top", fontsize=5.0, color=ELEM_EDGE, fontweight="bold")
    ax.add_patch(patches.FancyBboxPatch((0.60, 0.03), 0.53, 0.66, boxstyle="round,pad=0,rounding_size=0.04", fc="#eef0f1",
                                        ec="none", zorder=1))
    for ty in (0.58, 0.43, 0.28):
        ax.plot([0.64, 1.10], [ty, ty], color="black", lw=0.7, zorder=2)
        _box(ax, 0.67, 0.71, ty, 0.06, TF_FILL, TF_EDGE)
        _box(ax, 0.78, 1.03, ty, 0.07, GENE_FILL, GENE_EDGE)
        _tss(ax, 0.78, ty + 0.035, h=0.045, l=0.035)
        ax.add_patch(patches.FancyArrowPatch((0.43, y), (0.64, ty), connectionstyle=f"arc3,rad={0.25 * (ty - y) * 4:.2f}",
                                             arrowstyle="-", color="black", lw=0.6, zorder=3))
    ax.text(0.865, 0.13, "target genes\n(CollecTRI)", ha="center", va="center", fontsize=5.0, color=DARK, linespacing=1.05)


def panel_a(ax, sd: dict | None = None, height: float = 8.8, rows_y: tuple | None = None) -> dict:
    """Workflow column in inches: two entry routes -> PerTurbo Power Calculator (common settings) -> row 1; an input card
    with a cartoon beside rows 2 and 3. ``rows_y`` = heights (this axes' inches) the three arrows should leave at.
    Returns where they leave: {"row1": y, "row2": y, "row3": y, "x": right edge}."""
    width = ax.get_position().width * ax.figure.get_figwidth()
    ax.set_axis_off()
    ax.set_xlim(0, width)
    ax.set_ylim(0, height)
    ax.set_aspect("equal")
    ax.add_patch(patches.FancyBboxPatch((0, 0), width, height, boxstyle="round,pad=0,rounding_size=0.08", fc="#f1f4f5", ec="none"))
    ax.text(0.10, height - 0.12, "$\\bf{a}$  Workflow", va="top", fontsize=7, color=DARK)
    x0, w = 0.16, width - 0.24

    def box(top, h, title="", body="", fc="white", ec="#c9d1d4", lw=0.5, size=6.3):
        ax.add_patch(patches.FancyBboxPatch((x0, top - h), w, h, boxstyle="round,pad=0,rounding_size=0.05", fc=fc, ec=ec, lw=lw))
        if title:
            ax.text(x0 + 0.07, top - 0.06, title, va="top", fontsize=size, fontweight="bold", color=DARK, linespacing=1.15)
        if body:
            ax.text(x0 + 0.07, top - 0.24, body, va="top", fontsize=5.8, color="#5f6368", linespacing=1.25)
        return top - h

    def arrow(p0, p1):
        ax.annotate("", xy=p1, xytext=p0, arrowprops={"arrowstyle": "-|>", "color": "#7a8a90", "lw": 0.6, "mutation_scale": 6})

    # 1. two entry routes
    b1 = box(height - 0.36, 0.56, "Your screen", "fitted with PerTurbo\n(MuData file)")
    ax.text(x0 + w / 2, b1 - 0.09, "or", ha="center", va="center", fontsize=6, color="#5f6368", style="italic")
    b2 = box(b1 - 0.18, 0.56, "Precomputed fit", "reference screens\nprovided with the app")
    # 2. the calculator with the common settings
    top = b2 - 0.30
    arrow((x0 + w / 2, b2 - 0.02), (x0 + w / 2, top + 0.02))
    cells, umis = "25–1,000", "9.1K–72.7K UMIs/cell"
    if sd is not None:
        c, u = sd["costed"]["cells_level"], sd["costed"]["umis_per_cell"]
        cells, umis = f"{int(c.min()):,}–{int(c.max()):,}", f"{u.min() / 1000:.1f}K–{u.max() / 1000:.1f}K UMIs/cell"
    settings = [("Cells per guide", cells), ("Sequencing depth", umis),
                ("Assumed effect", f"{EFFECT}% cis · {TRANS_EFFECT:.0f}% trans"), ("Target power", f"{TARGET:.0%}")]
    hc = 0.62 + 0.29 * len(settings) + 0.50
    bottom = box(top, hc, "PerTurbo\nPower Calculator", fc="#e8f1f8", ec="#7fa7c9", lw=0.8, size=6.8)
    ax.text(x0 + 0.07, top - 0.47, "Common settings", va="top", fontsize=5.8, color="#3c4043", style="italic")
    for i, (key, value) in enumerate(settings):
        yy = top - 0.65 - 0.29 * i
        ax.text(x0 + 0.07, yy, key, va="top", fontsize=5.6, color="#5f6368")
        ax.text(x0 + 0.07, yy - 0.125, value, va="top", fontsize=5.6, color=DARK, fontweight="bold")
    yy = top - 0.65 - 0.29 * len(settings) - 0.01
    ax.add_patch(patches.Rectangle((x0 + 0.07, yy - 0.09), 0.08, 0.07, fc=ORIG_COLOR, ec="none"))
    ax.text(x0 + 0.20, yy, "original: real screen", va="top", fontsize=5.4, color=DARK)
    ax.add_patch(patches.Rectangle((x0 + 0.07, yy - 0.27), 0.08, 0.07, fc=REC_COLOR, ec="none"))
    ax.text(x0 + 0.20, yy - 0.18, "recommended: best\nwithin the budget", va="top", fontsize=5.4, color=DARK, linespacing=1.1)
    out = {"x": width}
    # row 1: straight from the calculator (an elbow up the right edge when row 1 sits above it)
    y1 = rows_y[0] if rows_y else top - 0.3
    out["row1"] = y1
    yc = top - 0.25
    if y1 > yc:
        ax.plot([x0 + w, width - 0.03, width - 0.03], [yc, yc, y1], color="#7a8a90", lw=0.6)
        ax.plot([width - 0.03, width], [y1, y1], color="#7a8a90", lw=0.6)
    else:
        ax.plot([x0 + w, width], [y1, y1], color="#7a8a90", lw=0.6)
    # rows 2-3: an input card each, fed by the calculator along the left edge
    card_h, cart_w = 1.16, w - 0.10
    spine_x = 0.07
    lowest = bottom - 0.12
    for key, title, body, draw, ch in (("row2", "Inputs", "element or variant, window", _cartoon_cis, 0.64),
                                       ("row3", "Inputs", "perturbation, gene set", _cartoon_trans, 0.72)):
        want = rows_y[{"row2": 1, "row3": 2}[key]] if rows_y else lowest - card_h / 2
        ctop = min(want + card_h / 2, lowest)
        cb = box(ctop, card_h, title)
        ax.text(x0 + 0.07, ctop - 0.21, body, va="top", fontsize=5.4, color="#3c4043")
        cax = ax.inset_axes([x0 + 0.05, cb + 0.04, cart_w, ch * cart_w / 1.15], transform=ax.transData)
        cax.set_xlim(0, 1.15)
        cax.set_ylim(0, ch)
        cax.set_aspect("equal")
        cax.set_axis_off()
        draw(cax)
        ymid = ctop - card_h / 2
        arrow((spine_x, ymid), (x0 - 0.01, ymid))
        ax.plot([x0 + w, width], [ymid, ymid], color="#7a8a90", lw=0.6)
        out[key] = ymid
        lowest = cb - 0.15
    ax.plot([x0, spine_x, spine_x], [bottom + 0.2, bottom + 0.2, out["row3"]], color="#7a8a90", lw=0.6)
    return out


# ==== layout ==========================================================================================================
ROWS = [  # title (4 Dec review) and the worked example; rows 2-3 show their inputs as cartoons in the workflow column
    ("Compare screen designs for power and cost", "Example: Gasperini K562 · inputs: library of 13,189 guides, budget \\$50K"),
    ("Estimate cis power for an enhancer or variant on nearby genes", "Example: PPP2R5A enhancer, Gasperini K562"),
    ("Estimate trans power for a perturbation on a gene set", f"Example: {TF} enhancer and CollecTRI {TF} targets, Gasperini K562"),
]
ROW_AXES_TOP = 0.66                                       # inches from a row's header to the top of its panels


def build_figure(sd: dict, ld: dict, gd: dict) -> plt.Figure:
    W, H = 7.2, 9.3
    fig = plt.figure(figsize=(W, H))
    left_w = 1.42
    row_h = (H - 0.2) / 3
    tops = [H - 0.12 - k * row_h for k in range(3)]
    x0 = left_w + 0.30
    for k, (title, example) in enumerate(ROWS):
        fig.text(x0 / W, tops[k] / H, title, fontsize=7.5, fontweight="bold", va="top", color=DARK)
        fig.text(x0 / W, (tops[k] - 0.19) / H, example, fontsize=6, va="top", color="#5f6368")
    panel_h = (1.36, 1.42, 1.40)
    mids = [tops[k] - ROW_AXES_TOP - panel_h[k] / 2 for k in range(3)]       # middle of each row's panels (figure inches)
    ax_a = fig.add_axes([0.06 / W, 0.10 / H, (left_w - 0.06) / W, (H - 0.16) / H])
    exits = panel_a(ax_a, sd, height=H - 0.16, rows_y=tuple(m - 0.10 for m in mids))
    for key in ("row1", "row2", "row3"):                 # arrows from the column into each row
        y = exits[key] + 0.10
        fig.add_artist(patches.FancyArrowPatch((left_w / W, y / H), ((x0 - 0.04) / W, y / H), transform=fig.transFigure,
                                               arrowstyle="-|>", mutation_scale=6, color="#7a8a90", lw=0.6))

    def axes(row, x, w, h):
        return fig.add_axes([(x0 + x) / W, (tops[row] - ROW_AXES_TOP - h) / H, w / W, h / H])
    # row 1: grid, expression (same fixed-effect simulation), then the effect-size sweep
    ax_b, cax_b = axes(0, 0.42, 1.62, 1.36), axes(0, 2.08, 0.05, 1.0)       # 7 depths (5K-100K UMIs per cell)
    ax_c = axes(0, 2.86, 0.92, 1.36)
    ax_d = axes(0, 4.30, 1.00, 1.36)
    panel_b(ax_b, sd, cax_b)
    _label(ax_b, "b", "Power and cost per design").set_x(-0.30)
    panel_d(ax_c, sd)
    _label(ax_c, "c", "Power by expression")
    panel_effect(ax_d, sd)
    _label(ax_d, "d", "Power vs effect size")
    # row 2
    ax_e = axes(1, 0.10, 2.95, 1.42)
    if IGV_SVG is not None and IGV_SVG.is_file():
        panel_e_igv(ax_e, None)
        fig._igv_axes = ax_e                              # where compose_with_igv puts the vector IGV view
    elif IGV_PNG is not None and IGV_PNG.is_file():
        panel_e_igv(ax_e, IGV_PNG)
    else:
        panel_e(ax_e, ld)
    _label(ax_e, "e", "Predicted power at the locus")
    ax_f = axes(1, 3.58, 1.66, 1.50)
    panel_f(ax_f, ld)
    _label(ax_f, "f", "Nearby genes, both designs")
    # row 3
    ax_g = axes(2, 0.42, 1.35, 1.40)
    panel_g(ax_g, gd, names=GENESET_NAMES)
    _label(ax_g, "g", f"Power per {TF} target")
    ax_h = axes(2, 2.72, 1.00, 1.40)
    panel_h_counts(ax_h, gd, names=GENESET_NAMES)
    _label(ax_h, "h", "Expected vs observed calls").set_x(H_LEFT)
    ax_i = axes(2, 4.28, 1.16, 1.40)
    panel_i(ax_i, gd, names=GENESET_NAMES)
    _label(ax_i, "i", "Whole gene set")
    for key, axs in (("b", (ax_b, cax_b)), ("c", (ax_c,)), ("d", (ax_d,)), ("g", (ax_g,)), ("h", (ax_h,)), ("i", (ax_i,))):
        enforce_min_font(axs, MIN_FONT_MAIN[key])
    fig.text(0.99, 0.004, "DRAFT", ha="right", va="bottom", fontsize=5, color="#9aa0a6")
    return fig


def compose_with_igv(fig, igv_svg: Path, stem: Path) -> None:
    """Write stem.svg/.pdf/.png with the IGV.js SVG (vector) placed in panel e's axes.

    matplotlib writes the figure as SVG (text kept as text); the IGV SVG goes in as a nested <svg> scaled into the axes box;
    headless Chromium (Playwright) prints the result to PDF and PNG with DejaVu Sans loaded from matplotlib's own fonts."""
    import io
    import re
    import matplotlib as mpl
    W, H = fig.get_figwidth(), fig.get_figheight()
    buf = io.StringIO()
    fig.savefig(buf, format="svg")
    base = buf.getvalue()
    bb = fig._igv_axes.get_position()
    x, y, w, h = bb.x0 * W * 72, (1 - bb.y1) * H * 72, bb.width * W * 72, bb.height * H * 72     # SVG units are pt
    igv = re.sub(r"<\?xml[^>]*>", "", igv_svg.read_text()).strip()
    vb = re.search(r'viewBox="([^"]+)"', igv).group(1)
    inner = re.sub(r"</svg>\s*$", "", re.sub(r"^<svg[^>]*>", "", igv, count=1))
    nested = (f'<svg x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" viewBox="{vb}" '
              f'preserveAspectRatio="xMidYMid meet">{inner}</svg>')
    head, tail = base.rsplit("</svg>", 1)
    composed = head + nested + "\n</svg>" + tail
    stem.with_suffix(".svg").write_text(composed)
    fonts = Path(mpl.get_data_path()) / "fonts" / "ttf"
    import base64
    css = "".join(f'@font-face {{ font-family: "DejaVu Sans"; src: url(data:font/ttf;base64,'
                  f'{base64.b64encode((fonts / f).read_bytes()).decode()}); font-weight: {wt}; '
                  f'font-style: {st}; }}' for f, wt, st in (("DejaVuSans.ttf", "normal", "normal"), ("DejaVuSans-Bold.ttf", "bold", "normal"),
                                                            ("DejaVuSans-Oblique.ttf", "normal", "italic"),
                                                            ("DejaVuSans-BoldOblique.ttf", "bold", "italic")))
    body = re.sub(r"<\?xml[^>]*>|<!DOCTYPE[^>]*>", "", composed)
    html = f"<html><head><style>{css} body {{ margin: 0; background: white; }}</style></head><body>{body}</body></html>"
    from playwright.sync_api import sync_playwright
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page(viewport={"width": int(W * 96) + 2, "height": int(H * 96) + 2}, device_scale_factor=300 / 96)
        page.set_content(html)
        loaded = page.evaluate("""() => Promise.all(['10px', 'bold 10px', 'italic 10px', 'italic bold 10px'].map(
            f => document.fonts.load(f + ' "DejaVu Sans"', '✓≥abc'))).then(() => document.fonts.ready)
            .then(() => [...document.fonts].filter(f => f.status === 'loaded').length)""")
        if loaded < 4:
            raise RuntimeError(f"DejaVu Sans did not load in Chromium ({loaded} of 4 faces)")
        page.wait_for_timeout(500)
        page.pdf(path=str(stem.with_suffix(".pdf")), width=f"{W}in", height=f"{H}in", print_background=True,
                 margin={"top": "0", "right": "0", "bottom": "0", "left": "0"})
        page.locator("svg").first.screenshot(path=str(stem.with_suffix(".png")))
        browser.close()


FITTED_EXPRESSION = ("fitted baseline mean UMIs per cell in the same Gasperini fit (the mean of exp(β₀ + size factor + covariates × "
                     "coefficients) over all {cells:,} cells of the baseline fit, at 1× depth; not raw counts of control cells)")


def _power_pct(x: float) -> str:
    """Power as printed in the legend: "above 99%" once it rounds to 100% (Luca, 23 Dec)."""
    return "above 99%" if x > 0.99 else f"{100 * x:.0f}%"


def simple_set_text(gd: dict) -> str:
    """Legend for panel i: the two-proportion test (Matthias, 18 Dec), its numbers, and the real screen."""
    sc, st = gd["simple"], gd.get("settest")
    bf, m, alpha = float(sc["background_proportion"].iloc[0]), int(sc["n_background"].iloc[0]), float(sc["alpha"].iloc[0])
    n, k = int(sc["n_set"].iloc[0]), int(sc["critical_calls"].iloc[0])
    at = lambda name, share: float(sc.loc[sc["design"].eq(name) & sc["share_responding"].round(4).eq(round(share, 4)), "power"].iloc[0])
    (oc, od), (rc, rd) = gd["designs"]["original"], gd["designs"]["recommended"]
    fp = 100 * float(sc.loc[sc["design"].eq("unrelated set"), "power"].iloc[0])
    txt = (f"**i**, Power to detect the gene set as a whole: a one-sided Fisher test of the proportion of the set that is DE "
           f"(called) against the proportion of the background that is DE, at p < {alpha:g}. Example assumptions, which the "
           f"calculator lets users change: background DE proportion {100 * bf:g}% of the {m:,} other genes in the fit")
    if st is not None:
        g = st["real"].loc[st["real"]["set"].eq(TF)]
        txt += (" (the two real GATA1-enhancer guide groups: " +
                " and ".join(f"{100 * b / mm:.1f}%" for b, mm in zip(g["background_called"], g["background_size"])) + ")")
    txt += (f"; each target that responds changes by {TRANS_EFFECT:.0f}% and is called with its predicted power (g) at the "
            f"original ({oc} cells per guide, {od:g}x depth) or the cis-selected design ({rc} cells per guide, {rd:g}x), the "
            f"other targets at the background proportion. The x-axis is the probability that a target responds; only "
            f"responders decrease by {TRANS_EFFECT:.0f}%. The test needs at least {k} of the {n} targets called. With "
            f"10% of the targets responding, power is {_power_pct(at('original', 0.1))} (original) and "
            f"{_power_pct(at('recommended', 0.1))} (cis-selected); with 20%, "
            + (f"{_power_pct(at('original', 0.2))} at both designs" if _power_pct(at('original', 0.2)) == _power_pct(at('recommended', 0.2))
               else f"{_power_pct(at('original', 0.2))} and {_power_pct(at('recommended', 0.2))}") + f". Dotted red, the analytical null: nothing responds (odds ratio 1), so the "
            f"test passes in {fp:.1f}% of screens, P[Binomial({n}, {bf:g}) ≥ {k}]. This rate assumes independent calls; it is "
            f"not an empirical calibration. Power is exact under the same independence assumption.")
    if st is not None:
        r = st["real"]
        g, neg = r.loc[r["set"].eq(TF)], r.loc[r["set"].eq(NEG_TF)]
        ref = st.get("reference")
        n_rand = n_reg = None
        alone = ""
        if ref is not None and len(ref):
            kinds = ref.loc[ref["guide_group"].eq(ref["guide_group"].iloc[0]), "reference"].value_counts()
            n_rand, n_reg = int(kinds.get("matched random sets", 0)), int(kinds.get("other CollecTRI regulons", 0))
            fr = []
            for gg, s in zip(g["guide_group"], g["fisher_mlog10p"]):
                r = ref.loc[ref["guide_group"].eq(gg) & ref["reference"].eq("matched random sets"), "fisher_mlog10p"]
                fr.append((1 + int((r >= s).sum())) / (1 + len(r)))
            alone = ("; against the matched random sets alone, " + " and ".join(f"{v:.4f}" for v in fr))
        comp = (f"{st['n_reference']} comparison sets on the same calls" if n_rand is None else
                f"{st['n_reference']} comparison sets on the same calls ({n_rand} random sets matched in size and expression and "
                f"the {n_reg} other CollecTRI regulons with at least 10 eligible targets)")
        txt += (f" In the real screen (calls at q < 0.1, BH over all tests of the screen) the {TF} set has Fisher p = " +
                " and ".join(f"{10 ** -v:.1g}" for v in g["fisher_mlog10p"]) + f" and ranks first among {comp}: pooled empirical "
                f"rank fraction " + " and ".join(f"{v:.4f}" for v in st["p_matched"].values()) +
                f" (1/{st['n_reference'] + 1}){alone}. The {NEG_TF} targets are the empirical control: Fisher p = " +
                " and ".join(f"{10 ** -v:.2g}" for v in neg["fisher_mlog10p"]) + ", pooled empirical rank fraction " +
                " and ".join("–" if v is None else f"{v:.2f}" for v in st["neg_tf_p_matched"].values()) + ". Real responses are "
                "correlated, so on real calls a plain Fisher test flags unrelated sets more often than the analytical null "
                "(figure5_draft/validation_set_test*).")
    return txt


def set_sensitivity_text(settest: dict) -> str:
    """Legend sentence for panel i's sensitivity analysis with every expressed target (Luca, 16 Dec)."""
    sens = settest.get("sensitivity")
    if not sens:
        return ""
    r = sens["real"]
    r = r.loc[r["set"].eq(TF)]
    parts = "; ".join(f"guide group {i + 1}: {int(x.set_called)}/{int(x.set_size)} called, pooled empirical rank fraction {x.p_matched:.4f}, "
                      f"{'detected' if x.detected else 'not detected'}" for i, x in enumerate(r.itertuples()))
    return (f" Sensitivity analysis with all {len(sens['set_genes'])} {TF} targets at ≥ {MIN_EXPRESSION:g} UMIs per cell, adding "
            f"{' and '.join(sens['added_symbols'])} (above the gene-set model's expression range, so without a power and not in the "
            f"curves): {parts} (source_data/i_gene_set_test_real_screen_{len(sens['set_genes'])}.csv).")


VALIDATION = ART / "figure5_validation"   # bundled summaries of the two checks that need the full simulation runs
VALIDATION_CHECKS = ("validation_cis_model_same_rule", "validation_gene_set_model",
                     "comparison_200_500")   # the 200- vs 500-pair comparison read by the Letter legend (Luca, 23 Dec)


def validation_dir(draft: Path, name: str) -> Path:
    """A check's folder in the output folder if it was run there, else the copy bundled with the repository."""
    d = Path(draft) / name
    return d if d.is_dir() else VALIDATION / name


def copy_bundled_validation(out: Path) -> None:
    """Put the bundled check summaries into the output folder, so the legend's pointers exist in a fresh build."""
    import shutil
    for name in VALIDATION_CHECKS:
        if not (Path(out) / name).exists() and (VALIDATION / name).is_dir():
            shutil.copytree(VALIDATION / name, Path(out) / name)


def read_same_rule(draft: Path) -> dict | None:
    """Panel d checked under one detection rule (scripts/figure5/cis_model_same_rule.py), if present."""
    d = validation_dir(draft, "validation_cis_model_same_rule")
    if not (d / "by_design.csv").is_file():
        return None
    return {"overall": pd.read_csv(d / "by_design.csv"), "quintile": pd.read_csv(d / "by_design_and_quintile.csv")}


def same_rule_text(same_rule: dict | None, n_tested: int) -> str:
    """Legend sentence for panel d: circles and lines use different rules; under one rule the model matches (Luca, 16 Dec)."""
    if not same_rule:
        return ""
    o, q = same_rule["overall"], same_rule["quintile"]
    rule = "rule_gap, direct BH - direct fixed p (points)"
    gap = "model - direct fixed p, same pairs (points)"
    up = o.loc[o[rule] > 0, rule]
    down = o.loc[o[rule] < 0]
    worst = q.loc[q[gap].abs().idxmax()]
    lower = (f" (at {', '.join(f'{r.effect_percent:g}% {r.depth:g}x' for r in down.itertuples())} it raises them by "
             f"{', '.join(f'{-v:.1f}' for v in down[rule])})") if len(down) else ""
    bh_gap = float((100 * (o["model"] - o["direct_bh"])).abs().max()) if {"model", "direct_bh"} <= set(o.columns) else None
    both = (f" Two detection rules: circles call hits at BH q < 0.1 within each simulated screen; lines use the fixed cutoff. "
            f"The largest gap between them falls from {bh_gap:.2f} to {o[gap].abs().max():.2f} percentage points when the "
            f"circles are called with the same cutoff (source_data/d_same_rule_by_design.csv).") if bh_gap is not None else ""
    return (f"{both} Re-calling the same simulated screens with the lines' p cutoff instead of BH over the {n_tested:,} tests lowers the "
            f"circles by "
            f"{up.min():.1f}–{up.max():.1f} points{lower}; under that one rule the model is within {o[gap].abs().max():.1f} "
            f"points of the direct simulations at every effect and depth, and within {abs(worst[gap]):.1f} points in every "
            f"expression quintile (largest: Q{int(worst['quintile'])}, {worst['effect_percent']:g}%, {worst['depth']:g}x; "
            "validation_cis_model_same_rule).")


def read_model_check(draft: Path) -> pd.DataFrame | None:
    """Summary of the gene-set model checked directly on Gasperini (scripts/figure5/gene_set_model_check.py), if present."""
    f = validation_dir(draft, "validation_gene_set_model") / "summary.csv"
    return pd.read_csv(f).set_index("design") if f.is_file() else None


def gene_set_transfer_text(model_check: pd.DataFrame | None) -> str:
    """Legend sentence on the gene-set model's transfer to Gasperini, from the direct check when it exists."""
    if model_check is None or not {"original", "recommended"} <= set(model_check.index):
        return "its transfer to Gasperini is not\nyet validated."
    o, r = model_check.loc["original"], model_check.loc["recommended"]
    return (f"checked directly on Gasperini ({int(o.screens) + int(r.screens)} simulated screens of the enhancer, PerTurbo v2.0.0rc13; "
            f"figure5_draft/validation_gene_set_model), under the same within-set correction the model is conservative: mean power per target "
            f"{100 * o.model_mean_power:.0f}% vs {100 * o.sim_mean_power_set_rule:.0f}% simulated at the original design and "
            f"{100 * r.model_mean_power:.0f}% vs {100 * r.sim_mean_power_set_rule:.0f}% at the cis-selected design (same within-set "
            f"correction), mostly for low-expressed targets. With BH over every tested pair of the simulated screen instead, the "
            f"direct simulations gave {100 * o.sim_mean_power_family_rule:.0f}% and {100 * r.sim_mean_power_family_rule:.0f}%, "
            f"so against screen-wide correction the model is {'high' if o.model_mean_power > o.sim_mean_power_family_rule else 'low'} by "
            f"{100 * abs(o.model_mean_power - o.sim_mean_power_family_rule):.0f} points at the original design and "
            f"{100 * abs(r.model_mean_power - r.sim_mean_power_family_rule):.0f} at the cis-selected design; power after testing every "
            "gene of the screen is not yet established.")


def write_legend(path: Path, sd: dict, ld: dict, gd: dict, layout: str = "draft", counts: dict | None = None,
                 comparison: pd.DataFrame | None = None, model_check: pd.DataFrame | None = None,
                 same_rule: dict | None = None) -> None:
    """Figure legend with every description that is not in the figure, numbers filled in from the same data.

    layout: "draft" (figure5_draft) or "luca" (Luca's Letter layout: app home-page screenshot in a). counts: the 500-pair
    grid's counts from compare_200_500.py (simulation_counts.json, "500-pair grid"); comparison: its
    average_power_by_design.csv (power of the same design with 200 planted pairs). Without them those numbers are left out.
    """
    transfer_txt = gene_set_transfer_text(model_check)
    rec, ref = sd["rec"], sd["ref"]
    n_planted, n_tested = sd["n_planted"], sd["bh_denominator"]
    share = 100 * n_planted / n_tested
    planted_genes = int(sd["at_rec"]["gene_id"].nunique()) if "gene_id" in sd["at_rec"] else None
    tested_genes = (counts or {}).get("distinct_genes_tested")
    genes_txt = f", {planted_genes} distinct genes" if planted_genes else ""
    tested_txt = f" ({tested_genes:,} distinct genes)" if tested_genes else ""
    p_rec = 100 * rec["power"]
    verdict = "above" if rec["power"] >= TARGET else "below"
    share_txt = ""
    if comparison is not None:
        row = comparison.loc[comparison["cells_level"].eq(rec["cells"]) & np.isclose(comparison["depth"], rec["depth"])]
        if len(row):
            share_txt = (f" Power depends on the share of true effects among the tested pairs: with 200 planted pairs (1.1%) the same "
                         f"design found {100 * float(row['run200_200pairs'].iloc[0]):.1f}%; the {n_planted} pairs here are {share:.1f}% "
                         "(scripts/figure5/compare_200_500.py). The recommendation is the same in both grids.")
    # two kinds of uncertainty, labelled apart (Luca's checklist, point 8): Monte Carlo over repeated simulated screens
    # (each design's mean over its screens) and the bootstrap over pairs (which true effects were drawn)
    mc = 100 * sd["costed"]["planted_recovery_mc_se"] if "planted_recovery_mc_se" in sd["costed"] else None
    rec_row = sd["costed"].loc[sd["costed"]["cells_level"].eq(rec["cells"]) & np.isclose(sd["costed"]["depth"], rec["depth"])]
    mc_txt = "" if mc is None else (
        f" Uncertainty: each tile is the mean over {sd['replicates']} simulated screens; its Monte Carlo standard error over the screens "
        f"is {mc.min():.1f}–{mc.max():.1f} points ({100 * float(rec_row['planted_recovery_mc_se'].iloc[0]):.2f} at the star; "
        "b_design_grid.csv, planted_recovery_mc_se). This is the simulation's own error for these planted effects, not the "
        "uncertainty of which effects were drawn")
    if mc is not None and comparison is not None and len(row) and "run500_all500_lo" in comparison:
        half = 100 * float(row["run500_all500_hi"].iloc[0] - row["run500_all500_lo"].iloc[0]) / 2
        mc_txt += f": that is the bootstrap over pairs, a 95% interval of about ±{half:.1f} points at the star (compare_200_500.py)"
    mc_txt += "." if mc_txt else ""
    anchor_mc = None
    if (ART / "fig6_rc12_effect_anchors.csv").is_file():
        a_tab = pd.read_csv(ART / "fig6_rc12_effect_anchors.csv")
        a_tab = a_tab.loc[a_tab["screen"].eq(sd["screen"])]
        if "planted_recovery_mc_se" in a_tab and len(a_tab):
            anchor_mc = 100 * float(a_tab["planted_recovery_mc_se"].max())
    anchors = sd.get("anchors") or {}
    expr_meta = json.loads((Path(BASELINE) / "expression_reference.json").read_text())
    lt = locus_table(ld)
    (o_cells, o_depth), (r_cells, r_depth) = ld["designs"]["original"], ld["designs"]["recommended"]
    so = gd["summaries"]["original"]
    obs = gd["observed"]
    q = group_table(sd, GROUPS)
    fmt = lambda v: f"{v:.2g}"
    ranges = "; ".join(f"Q{i + 1} {fmt(r.umis_min)}–{fmt(r.umis_max)}" for i, r in enumerate(q.itertuples()))
    cu = sd["effect_curve"]
    at35 = {k: float(np.interp(EFFECT, cu.loc[cu["design"].eq(k), "effect_percent"], cu.loc[cu["design"].eq(k), "mean_power"]))
            for k in ("original", "recommended")}
    um = float(ref["mean_umis_per_cell"])
    elig = gd["eligibility"]["reason"].value_counts()
    absent = ld["results"]["original"]["status"].eq("absent").sum()
    pc = sd["p_cutoff"]
    obs_txt = ("not available" if obs is None else
               "; ".join(f"guide group {i} ({r.element}, {r.cells_per_guide:.0f} cells per guide): {r.n_called} of {r.n_eligible}"
                         for i, r in enumerate(obs.itertuples(), 1)))
    exp_o = float(gd["results"]["original"]["power"].dropna().sum())
    exp_r = float(gd["results"]["recommended"]["power"].dropna().sum())
    def model_at(design: str, eff: float) -> float:
        c = cu.loc[cu["design"].eq(design)]
        return 100 * float(np.interp(eff, c["effect_percent"], c["mean_power"]))
    if anchors.get("original") or anchors.get("recommended"):
        parts, diffs = [], []
        for design in ("original", "recommended"):
            pts = anchors.get(design) or []
            if pts:
                parts.append(f"{design}: " + ", ".join(f"{e:.0f}% → {100 * v:.1f}% (model {model_at(design, e):.1f}%)" for e, v in pts))
                diffs += [abs(100 * v - model_at(design, e)) for e, v in pts]
        anchor_txt = (f"Circles, screens simulated directly at each effect (the design of b, {n_planted} planted pairs, {sd['replicates']} screens, "
                      f"BH q < 0.1 over the candidate family): {'; '.join(parts)}; largest difference {max(diffs):.1f} points (source_data/d_anchors_vs_model.csv)"
                      + (f"; Monte Carlo standard error of each circle over its screens at most {anchor_mc:.1f} points" if anchor_mc is not None else "")
                      + f". The circles come from separate simulations that were not used to train the model; they were run with "
                      "PerTurbo 2.0.0rc12 and BH over the candidate family, the curves come from the rc13 cis model with a fixed p cutoff, so "
                      "the differences combine interpolation, version and detection rule.")
    else:
        anchor_txt = (f"Dots, the simulated screens of b at {EFFECT}% ({100 * sd['at_orig']['pair_power'].mean():.1f}% and "
                      f"{100 * sd['at_rec']['pair_power'].mean():.1f}%; model {100 * at35['original']:.1f}% and {100 * at35['recommended']:.1f}%), "
                      "with a different detection rule (BH over the candidate family vs a fixed p cutoff).")
    title = ("# Figure 5 (legend for Luca's Letter layout, 9 Dec 2026)" if layout == "luca" else "# Figure 5 (draft legend, 7 Dec 2026)")
    panel_a = ("Inset, the calculator's home page in the web app, with the three applications. " if layout == "luca" else "")
    expr = FITTED_EXPRESSION.format(cells=int(expr_meta["cells"]))
    text = f"""{title}

**The PerTurbo Power Calculator, with the Gasperini K562 enhancer screen as the worked example: screen design (b–d), the
effects of one enhancer on nearby genes (e–f) and the effects of one perturbation on a gene set (g–i).**

**a**, Workflow. A user's screen fitted with PerTurbo (fitted MuData) or a precomputed reference fit enters the PerTurbo Power
Calculator. Common settings: cells per guide (coverage), sequencing depth (mean UMIs per cell), the assumed effect on each
affected gene ({EFFECT}% decrease for cis, lnFC {LFC:.3f}; {TRANS_EFFECT:.0f}% decrease for trans, lnFC {TRANS_LFC:.3f}) and the target power
({TARGET:.0%}). A panel may vary one setting explicitly (d varies the effect). Each application adds its own inputs (row
headers). Two designs: original, the real screen; recommended, the simulated design with the highest average power within the
budget (b). {panel_a}Each analysis saves its plots, tables and settings.

**b–d**, Compare screen designs for power and cost. Reduced simulation design informed by Gasperini K562, not a copy of the full
screen: baseline fitted on the at-scale screen (207,324 cells); each simulated screen has {sd['n_elements']:,} enhancers (2 guides each,
~30 guides per cell) and 50 non-targeting controls; {sd['n_planted']} of the enhancers each lower one randomly chosen candidate gene by
{EFFECT}% ({n_planted} planted pairs{genes_txt}; no expression filter); the other {n_tested - n_planted:,} candidate pairs are null, so true effects
are {share:.1f}% of the tested pairs. Hits at BH q < 0.1 over all {n_tested:,} tested candidate pairs{tested_txt}. Enhancers and planted pairs are fixed across designs and
replicates; {sd['replicates']} simulated screens per design; PerTurbo 2.0.0rc12. The full experiment priced in b is the real library
({int(ref['n_units']):,} guides, ~{ref['units_per_cell_mean']:.0f} guides per cell), not the simulated subset.
**b**, Average power (share of the {sd['n_planted']} planted effects found per screen; %) and cost of the full experiment for each simulated
design. Cost model (assumptions, replaceable by the user's prices): whole 10x GEM-X kits ($27,576 per 16 × 20,000 cells) and whole
NovaSeq X 25B flow cells ($20,000), reads = UMIs / 0.4; library preparation and sequencing only. Whole kits and flow cells make many
designs cost the same ($47,576 = one kit + one flow cell). Dashed line, the budget (${BUDGET:,.0f}), drawn with the same cost
calculation as the tiles and the recommendation. Red square, original design: {sd['original_cells']:.0f} cells per guide and
{um:,.0f} UMIs per cell in the real screen, simulated at the nearest grid design ({sd['orig_grid'][0]} cells per guide). Star,
recommended design ({rec['cells']} cells per guide, {rec['umis_per_cell']:,.0f} UMIs per cell = 2× the real depth; ${rec['cost']:,.0f};
average power {p_rec:.1f}%, {verdict} the {TARGET:.0%} target).{share_txt}{mc_txt}
**c**, Average power by expression quintile of the planted effects' target genes (Q1 lowest to Q5 highest; mean UMIs per cell:
{ranges}); {len(sd['at_rec']) // GROUPS} effects per quintile; quintiles of this sample, not of all genes. Error bars, standard error of the
quintile mean over its effects (variation between effects, not between repeated screens; effects share the same simulated screens;
the Monte Carlo error over screens is far smaller, see b).
**d**, Average power of the same {sd['n_planted']} effects against the assumed effect (10–50% decrease), at the original and recommended designs.
Lines, the calculator's cis model, which interpolates between the effect sizes it was simulated at (triangles: 10, 25, 50%;
simulations of every fitted gene changed by one enhancer with 2 guides, 10,000 control cells, 10 screens per design, a hit at
p ≤ {pc:.2g}); it does not extrapolate. {anchor_txt}{same_rule_text(same_rule, n_tested)}

**e–f**, Estimate power to detect an enhancer or variant's effects on nearby genes: the PPP2R5A enhancer ({ELEMENT}) and
every annotated gene within ±1 Mb (the locus's own genes, not the sampled pairs of b–d). Power assumes that the enhancer changes
each evaluated gene by {EFFECT}%; it does not predict which genes are true targets. Predicted by the calculator's cis model (as in d);
a hit is p ≤ {pc:.2g}, the real screen's 10% FDR cutoff, so power is conditional on that cutoff and does not by itself guarantee
10% FDR in a redesigned experiment. Original design, this enhancer's real coverage ({o_cells} cells per guide, {_umis(ld['depth_umis'], o_depth)});
recommended, the screen-wide change of b applied to it ({r_cells} cells per guide, {_umis(ld['depth_umis'], r_depth)}): it keeps the relative
coverage and is not optimized for this locus. **e**, IGV.js view (igv.js 3.8, scripts/figure5/igv_locus.py; SVG for the artwork in igv/): Ensembl GRCh37 gene models (exons of all transcripts; arrow, TSS and
direction) coloured by predicted power at the original design (same colour scale as b); orange, the enhancer; grey ticks,
other perturbed elements of the screen; ✓, ≥ {TARGET:.0%}. **f**, The {len(lt)} genes with an estimate, nearest first, with each gene's {expr}
(the full table, including genes without an estimate, is in the source data); the other {absent} genes are not in the
fit (too lowly expressed to be fitted) and have no estimate. {int((lt['original'] >= TARGET).sum())} of {len(lt)} genes reach {TARGET:.0%} at the original design,
{int((lt['recommended'] >= TARGET).sum())} at the recommended design. Observed results of the real screen are kept in the source table, not shown.

**g–i**, Estimate power to detect a perturbation's effects on a gene set: guides against the {TF} enhancer (chrX.952) and
putative {TF} target genes from CollecTRI ({gd['n_annotated']} targets). CollecTRI integrates signed regulatory evidence; we ignored the
signs. In g–h every eligible target is assumed to decrease by {TRANS_EFFECT:.0f}% (lnFC {TRANS_LFC:.3f}); in i only the targets that respond
decrease by {TRANS_EFFECT:.0f}%. This is the assumed change in the targets, not an inferred {TF} knockdown. {so['n_eligible']} targets are
eligible: {elig.get('not in the fit', 0)} are not in the fit, {elig.get('below 0.1 UMIs per cell', 0)} have < 0.1 UMIs per cell and {elig.get("outside the model's simulated range", 0)} lie outside the model's simulated range
(list with reasons in the source data). Power is predicted by the calculator's gene-set model, learned from simulations of 89
CollecTRI regulons in the Replogle genome-wide screen (all targets changed together, 2,000 control cells, 50 screens per design,
hits at 10% FDR within the set; simulated at lnFC −0.1 and −0.25, so {TRANS_EFFECT:.0f}% is interpolated); {transfer_txt} Original design, the mean coverage of the two {TF}-enhancer guide groups ({gd['designs']['original'][0]} cells per guide;
an approximation, the groups have 684 and 646), {_umis(gd['depth_umis'], 1.0)}; cis-selected, the design chosen in b for {EFFECT}% cis
effects applied to this element ({gd['designs']['recommended'][0]} cells per guide, {_umis(gd['depth_umis'], gd['designs']['recommended'][1])}):
scaling the screen design changes coverage at this element; it does not replace the element's coverage with b's cells per guide.
**g**, Power per target · {so['n_eligible']} eligible CollecTRI {TF} targets: each point is one target at one design.
**h**, Top: expected number of eligible targets called in one screen if all {so['n_eligible']} change by {TRANS_EFFECT:.0f}% (model, within-set
correction; sum of the per-target powers in g: {exp_o:.1f} and {exp_r:.1f}, a model expectation; g's counts are instead the targets with
≥ {TARGET:.0%} power). Bottom: targets called in the real screen by the two guide groups ({obs_txt}; screen-wide correction, q < 0.1, BH
over all tests of the screen). The model assumes that all {so['n_eligible']} genes change by the same amount and uses within-set correction;
the gap to the observed calls cannot be attributed to low power alone. {simple_set_text(gd)}{set_sensitivity_text(gd['settest'])}

Every quantitative panel is made by scripts/figure5/make_figure5.py from the calculator's functions and files; per-panel source tables
in source_data/.
"""
    path.write_text(text)


SINGLE = {  # panel -> (function, size in inches)
    "a_workflow": (lambda ax, sd, ld, gd: panel_a(ax, sd, height=7.0), (1.4, 7.0)),
    "b_design_grid": (lambda ax, sd, ld, gd: panel_b(ax, sd, ax.inset_axes([1.04, 0, 0.04, 0.7])), (2.4, 2.2)),
    "c_power_by_expression": (lambda ax, sd, ld, gd: panel_d(ax, sd, 5), (2.0, 2.2)),
    "d_power_vs_effect_size": (lambda ax, sd, ld, gd: panel_effect(ax, sd), (2.3, 2.4)),
    "e_locus_view": (lambda ax, sd, ld, gd: panel_e(ax, ld), (4.0, 2.4)),
    "f_locus_table": (lambda ax, sd, ld, gd: panel_f(ax, ld), (2.0, 2.6)),
    "g_gene_set_power": (lambda ax, sd, ld, gd: panel_g(ax, gd, names=GENESET_NAMES), (2.4, 2.2)),
    "h_expected_vs_observed": (lambda ax, sd, ld, gd: panel_h_counts(ax, gd, names=GENESET_NAMES), (2.6, 2.0)),
    "i_gene_set_test_both": (lambda ax, sd, ld, gd: panel_i(ax, gd, names=GENESET_NAMES), (2.2, 2.2)),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--x952", type=Path, default=ART / "gasperini_rc13_x952_effects.csv.gz",
                        help="Effects of the two X.952 guide groups from the Gasperini fit (default: the app's artifact)")
    parser.add_argument("--igv", type=Path, default=None, help="IGV.js rendering of panel e (igv_locus.py: locus_igv.png)")
    parser.add_argument("--igv-svg", type=Path, default=None, help="IGV.js SVG of panel e (igv_locus.py: locus_igv.svg); vector")
    args = parser.parse_args()
    out = args.out
    global IGV_PNG, IGV_SVG
    IGV_PNG, IGV_SVG = args.igv, args.igv_svg
    (out / "panels").mkdir(parents=True, exist_ok=True)
    (out / "source_data").mkdir(exist_ok=True)
    for old in list((out / "panels").glob("*")) + [f for f in (out / "source_data").glob("*.csv") if not f.name.startswith("S_")]:  # noqa
        old.unlink()                                     # outputs of earlier layouts (panel letters changed)

    sd = screen_design_data(budget=BUDGET)
    ld = locus_data(sd)
    gd = gene_set_data(sd, args.x952)
    ld["depth_umis"] = gd["depth_umis"] = float(sd["ref"]["mean_umis_per_cell"])   # one 1x depth in every label

    fig = build_figure(sd, ld, gd)
    if getattr(fig, "_igv_axes", None) is not None:
        compose_with_igv(fig, IGV_SVG, out / "figure5_draft")       # panel e as vector from IGV.js
    else:
        for ext in ("pdf", "svg", "png"):
            fig.savefig(out / f"figure5_draft.{ext}", dpi=300 if ext == "png" else None)
    plt.close(fig)
    for name, (fn, size) in SINGLE.items():
        f, ax = plt.subplots(figsize=size, layout="constrained")
        fn(ax, sd, ld, gd)
        # tight bounding box: titles, labels and legends drawn outside the axes (g x label, h group titles, i legend)
        # are kept instead of cut at the fixed figure size
        f.savefig(out / "panels" / f"{name}.pdf", bbox_inches="tight", pad_inches=0.04)
        f.savefig(out / "panels" / f"{name}.png", dpi=200, bbox_inches="tight", pad_inches=0.04)
        plt.close(f)

    # numbers behind each panel
    src = out / "source_data"
    sd["costed"].drop(columns=["screen"], errors="ignore").to_csv(src / "b_design_grid.csv", index=False)
    pd.concat([sd["at_orig"].assign(design="original"), sd["at_rec"].assign(design="recommended")]).to_csv(
        src / "b_c_d_planted_effects.csv", index=False)
    group_table(sd, GROUPS).to_csv(src / "c_expression_quintiles.csv", index=False)
    sd["effect_curve"].to_csv(src / "d_power_vs_effect_size.csv", index=False)
    locus_table(ld).to_csv(src / "e_f_locus_genes_with_observed.csv", index=False)
    allg = ld["results"]["original"][["gene", "gene_symbol", "distance_bp", "status", "reference_expression", "engine_expression"]]
    allg.rename(columns={"reference_expression": "mean_umis_per_cell", "engine_expression": "exp_beta0_model_axis"}).assign(
        expression_basis=expression_basis(str(BASELINE))).to_csv(src / "e_f_all_genes_in_window.csv", index=False)
    lo, hi = ld["start"] - WINDOW_BP - 50_000, ld["end"] + WINDOW_BP + 50_000          # elements for the IGV.js view (igv_locus.py)
    oe = ld["others"].loc[ld["others"]["element_position"].between(lo, hi)]
    pd.concat([pd.DataFrame([{"element": ELEMENT, "label": "PPP2R5A enhancer", "chrom": ld["chrom"], "start": int(ld["start"]),
                              "end": int(ld["end"]), "selected": True}]),
               pd.DataFrame({"element": oe["element"].astype(str), "label": oe["element"].astype(str), "chrom": ld["chrom"],
                             "start": oe["element_position"].astype(int), "end": oe["element_position"].astype(int) + 1,
                             "selected": False})]).to_csv(src / "e_elements_in_window.csv", index=False)
    pd.concat([gd["results"][k].assign(design=k) for k in gd["results"]]).to_csv(src / "g_gene_set_genes.csv", index=False)
    gd["eligibility"].to_csv(src / "g_eligibility_all_targets.csv", index=False)
    if gd["observed"] is not None:
        gd["observed"].to_csv(src / "h_observed_guide_groups.csv", index=False)
    if gd.get("settest") is not None:
        gd["settest"]["curve"].to_csv(src / "i_gene_set_test_power.csv", index=False)
        gd["settest"]["real"].to_csv(src / "i_gene_set_test_real_screen.csv", index=False)
        gd["settest"]["reference"].to_csv(src / "i_gene_set_test_reference_sets.csv", index=False)
        gd["simple"].to_csv(src / "i_gene_set_power_simple.csv", index=False)               # panel i as drawn
        sens = gd["settest"]["sensitivity"]
        sens["real"].to_csv(src / f"i_gene_set_test_real_screen_{len(sens['set_genes'])}.csv", index=False)   # sensitivity
    numbers = {
        "effect_cis": f"{EFFECT}% decrease (lnFC {LFC:.4f})", "effect_trans": f"{TRANS_EFFECT:.0f}% decrease (lnFC {TRANS_LFC:.4f})",
        "target_power": TARGET, "budget_usd": BUDGET,
        "simulation": {"elements": sd["n_elements"], "planted_pairs": sd["n_planted"], "tested_pairs": sd["bh_denominator"],
                       "null_pairs": sd["bh_denominator"] - sd["n_planted"], "replicates": sd["replicates"],
                       "library_priced_guides": int(sd["ref"]["n_units"])},
        "screen_design": {"original_cells_per_guide": round(sd["original_cells"], 1), "original_grid_design": sd["orig_grid"],
                          "recommended": sd["rec"],
                          "average_power_original": float(sd["at_orig"]["pair_power"].mean()),
                          "average_power_recommended": float(sd["at_rec"]["pair_power"].mean())},
        "locus": {"element": ELEMENT, "designs": ld["designs"], "genes_with_estimate": int(len(locus_table(ld))),
                  "meet_target_original": int((locus_table(ld)["original"] >= TARGET).sum()),
                  "meet_target_recommended": int((locus_table(ld)["recommended"] >= TARGET).sum())},
        "gene_set": {"tf": TF, "annotated": gd["n_annotated"], "designs": gd["designs"],
                     "eligibility": gd["eligibility"]["reason"].value_counts().to_dict(),
                     "summaries": {k: {kk: (float(v) if isinstance(v, (int, float, np.floating, np.integer)) else v)
                                       for kk, v in s.items()} for k, s in gd["summaries"].items()},
                     "observed": None if gd["observed"] is None else gd["observed"].to_dict("records")},
    }
    copy_bundled_validation(out)
    same_rule = read_same_rule(out)
    if same_rule is not None:      # panel d: the matched comparison under one detection rule (Luca, 23 Dec)
        same_rule["overall"].to_csv(out / "source_data" / "d_same_rule_by_design.csv", index=False)
    write_legend(out / "figure5_legend_draft.md", sd, ld, gd, model_check=read_model_check(out), same_rule=same_rule)
    (out / "numbers.json").write_text(json.dumps(numbers, indent=1, default=str))
    print(json.dumps(numbers, indent=1, default=str))


if __name__ == "__main__":
    main()
