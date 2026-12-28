#!/usr/bin/env python
"""The Figure 5 supplement: the Replogle screens, then comparisons across screens (Luca, 3 Dec 2026).

Same style and the same calculator functions as make_figure5.py (Gasperini, main figure); revised 7 Dec after the 4 Dec
review (titles, text size, no redundant expression panel, 20 % trans):

  Compare screen designs, Replogle genome-wide      a design grid (power and cost)  b power by expression quintile
                                                    c Gasperini vs genome-wide screen designs
  Gene set: GATA1 in the genome-wide screen         d effect-size heatmap (20 % marked)  e power per gene
                                                    f expected vs observed calls
  Comparisons across screens                        g GATA1 in Gasperini, genome-wide and essential screens
                                                    h every simulated regulon, genome-wide vs essential

    make_figure5_supplement.py --out <folder> [--x952 gasperini_x952_effects.csv.gz]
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_figure5 import (ART, DARK, MIN_FONT_SUPPLEMENT, enforce_min_font, EFFECT, TRANS_EFFECT, TRANS_LFC, GREEN, ORANGE, ORIG_COLOR, REC_COLOR, ROOT, TARGET, TF, X952,  # noqa: E402
                          H_LEFT, _label, gene_set_data, group_table, panel_b, panel_d, panel_g, panel_h_counts, screen_design_data)

from utils_analysis import design as design_model  # noqa: E402
from utils_analysis import fig6  # noqa: E402
from utils_analysis.analysis2 import evaluate_target_program, match_target_genes  # noqa: E402
from utils_analysis.collectri import collectri_targets  # noqa: E402
from utils_analysis.engines import default_engine  # noqa: E402
from utils_analysis.reference_data import load_gene_reference  # noqa: E402

GWPS = ROOT / "baselines" / "replogle_gwps_rc13"
ESSENTIAL = ROOT / "baselines" / "replogle_k562_essential_rc13"
GASPERINI = ROOT / "baselines" / "gasperini_atscale_rc13"
SCREEN_COLORS = {"gasperini": "#0072B2", "gwps": "#009E73", "k562_essential": "#CC79A7"}
SCREEN_NAMES = {"gasperini": "Gasperini (enhancer screen)", "gwps": "Replogle genome-wide", "k562_essential": "Replogle essential"}
# Panels e-f: GATA1 in the genome-wide screen. Its own coverage (46) is below the gene-set model's cells, and Figure 5's
# recommended design applied to it (46 x 100/178 = 26 cells at 4x) is outside the model; so the second design is a named
# scenario, not "recommended" (Jiaqi, 9 Dec): the screen's recommended cells per perturbation at the model's maximum depth.
def gata1_names(designs: dict) -> tuple[dict, dict]:
    """Display names of the two GATA1 designs (panel e legend, panel f bars), from the designs themselves."""
    (rc, rd) = designs["recommended"]
    return ({"original": "original (own coverage)", "recommended": f"screen-recommended cells, {rd:g}×"},
            {"original": "original", "recommended": f"{rc} cells, {rd:g}×"})


# ==== data ============================================================================================================
def observed_gata1(data: dict) -> pd.DataFrame:
    obs = fig6.observed_recovery(data.get("regulon_observed", pd.DataFrame()), TF)
    return obs[["screen", "element", "cells", "n_called", "n_eligible"]]


def predicted_at_coverage(baseline: Path, cells: float) -> dict:
    """Targets of the GATA1 regulon with ≥ 80 % predicted power at a screen's own coverage (20 % decrease, 1x); a coverage
    outside the gene-set model's cells is evaluated at the nearest end of its range and flagged (clipped)."""
    engine = default_engine("replogle")
    lo, hi = engine.support["cells"]
    ref = load_gene_reference(str(baseline))
    targets = collectri_targets(pd.read_csv(ROOT / "data" / "collectri_programs.tsv", sep="\t"), TF)
    match = match_target_genes(targets, ref)
    used = int(np.clip(round(cells), lo, hi))
    r = evaluate_target_program(match.matched, effect_percent=TRANS_EFFECT, cells_per_guide=used, depth_multiplier=1.0,
                                target_power=TARGET, min_reference_expression=0.1, direction="decrease", model=engine)
    est = r.loc[r["power"].notna()]
    from utils_analysis import figure5_example as fx
    elig = fx.target_eligibility(match, r, 0.1).assign(cells_evaluated=used)      # every annotated target with its reason
    return {"cells": float(cells), "cells_used": used, "clipped": used != round(cells), "model_range": (int(lo), int(hi)),
            "eligibility": elig,
            "n_eligible": int(len(est)),
            "n_powered": int((est["power"] >= TARGET).sum()), "eligible_ids": set(est["gene_id"].astype(str))}


OUTSIDE = "outside the model's simulated range"


def shared_targets(eligibility: pd.DataFrame) -> pd.DataFrame:
    """CollecTRI targets eligible in every screen, matched by stable gene ID (the comparison across screens of panel g).

    Eligible by expression = in the screen's fit with a unique symbol and >= 0.1 UMIs per cell: the
    reasons 'eligible' and 'outside the model's simulated range'. Panel g also needs a gene-set-model estimate, so a
    target whose expression lies outside the model's range is shared by expression but has no estimate in that screen.
    One row per gene ID; the two Gasperini guide groups share one gene axis."""
    e = eligibility.dropna(subset=["gene_id"]).drop_duplicates(["screen", "gene_id"])
    out = None
    for screen in dict.fromkeys(e["screen"]):
        x = e.loc[e["screen"].eq(screen) & e["reason"].isin(["eligible", OUTSIDE]),
                  ["gene_id", "gene_symbol", "reference_expression", "reason"]]
        x = x.rename(columns={"reference_expression": f"mean UMIs per cell, {screen}", "reason": f"status, {screen}"})
        out = x if out is None else out.merge(x.drop(columns="gene_symbol"), on="gene_id")
    status = out[[c for c in out.columns if c.startswith("status, ")]]
    out["power estimate in every screen"] = status.eq("eligible").all(axis=1)
    return out.sort_values(["power estimate in every screen", "gene_symbol"], ascending=[False, True]).reset_index(drop=True)


def comparison_data(data: dict, x952: Path | None) -> dict:
    obs = observed_gata1(data)
    rows = []
    cells_of = dict(zip(obs["screen"], obs["cells"]))
    for screen, baseline in (("gwps", GWPS), ("k562_essential", ESSENTIAL)):
        o = obs.loc[obs["screen"].eq(screen)].iloc[0]
        rows.append({"screen": screen, "label": f"{SCREEN_NAMES[screen]}\n{o['element'].split('_')[1]} knockdown",
                     "unit": "cells per perturbation", "pooling": "",
                     "observed_called": int(o["n_called"]), "observed_eligible": int(o["n_eligible"]),
                     **{k: v for k, v in predicted_at_coverage(baseline, cells_of[screen]).items() if k != "eligible_ids"}})
        rows[-1]["row"] = f"{SCREEN_NAMES[screen]}, {o['element'].split('_')[1]} knockdown"
    if x952 is not None and x952.is_file():
        coverage = pd.read_csv(ART / "gasperini_element_coverage.csv").set_index("element")
        eff = pd.read_csv(x952)
        for element in X952:       # cells per guide, as Figure 5g-i (the gene-set model's input for these guide groups)
            cells = float(coverage.loc[element, "cells_per_guide_mean"])
            pred = predicted_at_coverage(GASPERINI, cells)
            pooling = (f"{int(coverage.loc[element, 'n_guides'])} guides; "
                       f"{int(coverage.loc[element, 'cells_any_guide']):,} cells with either")
            eligible = pred.pop("eligible_ids")          # the targets with a power estimate, as in Figure 5h
            e = eff.loc[eff["element"].eq(element) & eff["gene"].astype(str).isin(eligible)]
            rows.append({"screen": "gasperini", "label": f"{SCREEN_NAMES['gasperini']}\n{element.replace('chrX.952_', 'GATA1 enhancer X.952 ')}"
                         .replace("_", " "), "unit": "cells per guide", "pooling": pooling,
                         "observed_called": int((e["q_global"] < 0.1).sum()), "observed_eligible": len(eligible),
                         **pred, "row": f"{SCREEN_NAMES['gasperini']}, {element}"})
    regulons = {}
    for screen in ("gwps", "k562_essential"):
        t = fig6.regulon_table(data["regulon"], screen, "mean_power")      # every regulon at lnFC -0.25, as the gene-set rows
        col = t[fig6.REFERENCE_CELLS] if fig6.REFERENCE_CELLS in t.columns else t.iloc[:, 2]
        regulons[screen] = pd.Series(col.to_numpy(float), index=col.index.astype(str))   # without the table's attrs
    both = pd.concat(regulons, axis=1).dropna()
    sizes = data["regulon"].groupby(["screen", "regulon"])["n_targets"].first()
    regulon_counts = {"per_screen": {k: int(len(v)) for k, v in regulons.items()}, "both": int(len(both)),
                      "only": {k: {r: int(sizes[(k, r)]) for r in sorted(set(v.index) - set(both.index))} for k, v in regulons.items()}}
    curves = {}
    for screen in ("gasperini_cis", "gwps_trans"):
        g = design_model.design_grid(data, screen)
        curves[screen] = g.loc[np.isclose(g["depth"], 1.0)].sort_values("cells_level")[["cells_level", "planted_recovery_mean"]]
    from utils_analysis import figure5_example as fx
    gata1 = pd.DataFrame(rows)
    eligibility = pd.concat([r["eligibility"].assign(screen=r["screen"], row=r["row"], unit=r["unit"],
                                                       source=f"CollecTRI {TF} targets") for r in rows], ignore_index=True)
    summary = fx.eligibility_summary(eligibility, ["screen", "row", "unit", "cells_evaluated"], 0.1)
    order = {r: i for i, r in enumerate(gata1["row"])}
    summary = summary.sort_values("row", key=lambda s: s.map(order)).reset_index(drop=True)
    return {"gata1": gata1.drop(columns="eligibility"), "regulons": both, "curves": curves, "regulon_counts": regulon_counts,
            "eligibility": eligibility, "eligibility_summary": summary, "shared": shared_targets(eligibility)}


# ==== panels ==========================================================================================================
def panel_effect_heatmap(ax, data: dict, screen: str, observed_cells: int | None) -> pd.DataFrame:
    t = fig6.effect_size_table(data.get("regulon_effects", pd.DataFrame()), screen, TF, "mean_power").iloc[::-1]
    im = ax.imshow(t.to_numpy(float), cmap="viridis", vmin=0, vmax=1, aspect="auto")
    for i in range(t.shape[0]):
        for j in range(t.shape[1]):
            v = t.iat[i, j]
            ax.text(j, i, f"{100 * v:.0f}", ha="center", va="center", fontsize=5.4, color="white" if v < 0.6 else DARK)
    ax.set_xticks(range(t.shape[1]), [str(c) for c in t.columns])
    ax.set_yticks(range(t.shape[0]), [lab.split(" (")[0].replace("lnFC ", "") for lab in t.index])
    ax.set_xlabel("Cells per perturbation")
    ax.set_ylabel("True lnFC of every target")
    ax.spines[["top", "right"]].set_visible(True)
    lfcs = np.array([float(lab.split()[1]) for lab in t.index])        # rows top to bottom; mark the 20 % between them
    order = np.argsort(lfcs)
    yi = float(np.interp(TRANS_LFC, lfcs[order], np.arange(len(lfcs))[order]))
    ax.plot(t.shape[1] - 0.42, yi, marker="<", ms=4.5, color=ORANGE, clip_on=False)      # a pointer, not a line over the numbers
    ax.text(t.shape[1] - 0.30, yi, f"{TRANS_EFFECT:.0f}%\n{TRANS_LFC:.2f}".replace("-", "−"), color=ORANGE, fontsize=5.0,
            va="center", ha="left", fontweight="bold", linespacing=0.95)  # between the rows: not the -0.25 (22 %) row
    if observed_cells:
        x = float(np.interp(np.log(observed_cells), np.log(np.asarray(t.columns, float)), np.arange(t.shape[1]), left=-0.45))
        ax.plot(x, -0.75, marker="v", ms=4, color=DARK, clip_on=False)
        ax.text(x + 0.15, -0.8, f"{observed_cells} real cells", fontsize=5.4, va="bottom", ha="left")
    ax.set_xlim(-0.5, t.shape[1] - 0.5)                  # the frame hugs the heatmap (markers outside are not clipped)
    ax.set_ylim(t.shape[0] - 0.5, -0.5)
    cax = ax.inset_axes([1.27, 0.1, 0.04, 0.6])
    cb = plt.colorbar(im, cax=cax)
    cb.set_ticks([0, 0.5, 1.0], labels=["0", "50", "100"])
    cb.set_label("Mean power (%)", fontsize=5.8)
    cb.ax.tick_params(labelsize=5.6, width=0.4, length=1.5)
    cb.outline.set_linewidth(0.4)
    return t


def panel_gata1_screens(ax, c: dict) -> None:
    g = c["gata1"].reset_index(drop=True)
    y = np.arange(len(g))[::-1]
    labels = []
    for yi, r in zip(y, g.itertuples()):
        color = SCREEN_COLORS[r.screen]
        obs = 100 * r.observed_called / r.observed_eligible
        pred = 100 * r.n_powered / max(r.n_eligible, 1)
        ax.barh(yi + 0.17, obs, color=color, height=0.32)                            # observed: called in the real screen
        ax.text(obs + 2, yi + 0.17, f"{r.observed_called}/{r.observed_eligible} called", va="center", fontsize=5.2)
        ax.barh(yi - 0.17, pred, color="white", edgecolor=color, hatch="////" if r.clipped else None, lw=0.8, height=0.32)
        ax.text(pred + 2, yi - 0.17, f"{r.n_powered}/{max(r.n_eligible, 1)} predicted", va="center", fontsize=5.2)
        unit = r.unit.replace("cells per guide", "cells/guide").replace("cells per perturbation", "cells/perturbation")
        cells = f"{r.cells:,.0f} {unit}"
        if r.pooling:                                  # Gasperini: 2 guides; cells with either guide
            cells += f" ({r.pooling.replace(' cells with either', ' with either')})"
        if r.clipped:
            end = "min." if r.cells_used > r.cells else "max."
            cells += f" (model {end} {r.cells_used})"
        labels.append(f"{r.label}\n{cells}")
    ax.set_yticks(y, labels, fontsize=5.0)
    ax.set_ylim(-0.6, len(g) - 0.2)
    ax.set_xlim(0, 105)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel(f"Eligible {TF} targets (%)")
    ax.legend(handles=[patches.Patch(color="#9aa0a6", label="observed: called in the real screen (q < 0.1)"),
                       patches.Patch(facecolor="white", edgecolor="#6b7280", label=f"predicted: ≥ {TARGET:.0%} power ({TRANS_EFFECT:.0f}% decrease)"),
                       patches.Patch(facecolor="white", edgecolor="#6b7280", hatch="////",
                                     label="predicted at the end of the model's cell range (real cells outside it)")],
              loc="upper left", bbox_to_anchor=(-1.25, -0.30), ncol=1, frameon=False, fontsize=5.6, handlelength=1)


def panel_regulons(ax, c: dict) -> None:
    b = c["regulons"]
    ax.scatter(b["gwps"], b["k562_essential"], s=5, color="#5f6368", lw=0, alpha=0.8)
    if TF in b.index:
        ax.scatter([b.loc[TF, "gwps"]], [b.loc[TF, "k562_essential"]], s=16, color=ORANGE, ec=DARK, lw=0.4, zorder=3)
        ax.annotate(TF, (b.loc[TF, "gwps"], b.loc[TF, "k562_essential"]), xytext=(4, -6), textcoords="offset points", fontsize=5.6)
    ax.plot([0, 1], [0, 1], color="#9aa0a6", lw=0.5, ls="--")
    lo = max(0.0, float(np.floor(10 * min(b["gwps"].min(), b["k562_essential"].min())) / 10) - 0.05)
    ax.set_xlim(lo, 1.01)
    ax.set_ylim(lo, 1.01)
    ax.set_xlabel("Genome-wide screen (mean power)")
    ax.set_ylabel("Essential screen (mean power)")


def panel_screen_curves(ax, c: dict) -> None:
    for screen, name, color in (("gasperini_cis", "Gasperini, cis (cells per guide)", SCREEN_COLORS["gasperini"]),
                                ("gwps_trans", "Replogle genome-wide, trans\n(cells per perturbation)", SCREEN_COLORS["gwps"])):
        cu = c["curves"][screen]
        ax.plot(cu["cells_level"], cu["planted_recovery_mean"], marker="o", ms=2.5, lw=1, color=color, label=name)
    ax.axhline(TARGET, color=DARK, lw=0.5, ls=":")
    ax.set_xscale("log")
    ax.set_xticks([25, 50, 100, 200, 500, 1000], ["25", "50", "100", "200", "500", "1,000"])
    ax.set_ylim(0, 1.02)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "25", "50", "75", "100"])
    ax.set_xlabel("Cells (1× depth)")
    ax.set_ylabel("Average power (%)")
    ax.legend(loc="upper left", bbox_to_anchor=(-0.30, -0.30), frameon=False, fontsize=5.6, handlelength=1.5, borderaxespad=0)


# ==== layout (same style as the main figure: a title and one example line per row, descriptions in the legend) ===========
ROW_AXES_TOP = 0.66


def build(sd: dict, gd: dict, data: dict, c: dict) -> plt.Figure:
    W, H = 7.2, 9.2
    fig = plt.figure(figsize=(W, H))
    x0 = 0.25
    row_h = (H - 0.2) / 3
    tops = [H - 0.12 - k * row_h for k in range(3)]
    n_units = int(sd["ref"]["n_units"])
    rows = [("Compare screen designs for power and cost",
             f"Example: Replogle K562 genome-wide · inputs: library of {n_units:,} perturbations, budget \\${sd['budget'] / 1000:,.0f}K"),
            ("Estimate power to detect a perturbation's effects on a gene set",
             f"Example: {TF} knockdown and CollecTRI {TF} targets, Replogle K562 genome-wide"),
            ("Comparisons across screens", "Gasperini · Replogle genome-wide · Replogle essential")]
    for k, (title, label) in enumerate(rows):
        fig.text(x0 / W, tops[k] / H, title, fontsize=7.5, fontweight="bold", va="top", color=DARK)
        fig.text(x0 / W, (tops[k] - 0.19) / H, label, fontsize=6, va="top", color="#5f6368")

    def axes(row, x, w, h=1.40):
        return fig.add_axes([(x0 + x) / W, (tops[row] - ROW_AXES_TOP - h) / H, w / W, h / H])

    ax_a, cax_a = axes(0, 0.50, 1.55), axes(0, 2.09, 0.05, 1.0)
    panel_b(ax_a, sd, cax_a, tile_font=5.4)
    _label(ax_a, "a", "Power and cost per design").set_x(-0.30)
    ax_b = axes(0, 3.05, 1.25)
    panel_d(ax_b, sd)
    _label(ax_b, "b", "Power by expression")
    ax_c = axes(0, 5.15, 1.55)
    panel_screen_curves(ax_c, c)
    _label(ax_c, "c", "Two different tasks at 1× depth")

    obs = observed_gata1(data)
    gw_cells = int(obs.loc[obs["screen"].eq("gwps"), "cells"].iloc[0])
    ax_d = axes(1, 0.55, 1.45)
    heat = panel_effect_heatmap(ax_d, data, "gwps", gw_cells)
    ax_d.set_title(f"$\\bf{{d}}$  {TF}: effect size × cells", loc="left", pad=13).set_x(-0.40)   # room for the ▼ note
    ax_e = axes(1, 3.25, 1.30)
    design_names, bar_names = gata1_names(gd["designs"])
    panel_g(ax_e, gd, names=design_names, unit="cells/perturbation")
    _label(ax_e, "e", f"Power per {TF} target")
    ax_f = axes(1, 5.65, 0.95)
    panel_h_counts(ax_f, gd, obs_heading="Observed: real screen (q < 0.1)", names=bar_names, predicted_word="Predicted")
    _label(ax_f, "f", "Predicted and observed calls").set_x(H_LEFT)

    ax_g = axes(2, 1.85, 1.40)
    panel_gata1_screens(ax_g, c)
    _label(ax_g, "g", f"{TF} across screens").set_x(-1.05)
    ax_h = axes(2, 4.30, 1.45)
    panel_regulons(ax_h, c)
    _label(ax_h, "h", "Regulons in two screens")
    named = (ax_a, cax_a, ax_b, ax_c, ax_d, ax_e, ax_f, ax_g, ax_h)
    for key, axs in (("a", (ax_a, cax_a)), ("b", (ax_b,)), ("c", (ax_c,)),
                     ("d", (ax_d,) + tuple(a for a in fig.axes if a not in named)),     # d's colour bar
                     ("e", (ax_e,)), ("f", (ax_f,)), ("g", (ax_g,)), ("h", (ax_h,))):
        enforce_min_font(axs, MIN_FONT_SUPPLEMENT[key])
    fig.text(0.99, 0.004, "DRAFT", ha="right", va="bottom", fontsize=5, color="#9aa0a6")
    return fig, heat


def write_legend(path: Path, sd: dict, gd: dict, data: dict, c: dict) -> None:
    rec, ref = sd["rec"], sd["ref"]
    bh = int(data["provenance"]["grids"]["gwps_trans"]["bh_denominator"][0])
    so, sr = gd["summaries"]["original"], gd["summaries"]["recommended"]
    g = c["gata1"]
    gtxt = "; ".join(f"{r.label.replace(chr(10), ', ')}: {r.observed_called}/{r.observed_eligible} called, "
                     f"{r.n_powered}/{r.n_eligible} predicted at {r.cells:,.0f} {r.unit}"
                     + (f" ({r.pooling})" if r.pooling else "")
                     + (f" (evaluated at {r.cells_used}, the end of the model's {r.model_range[0]}–{r.model_range[1]} cells)" if r.clipped else "")
                     for r in g.itertuples())
    es = c.get("eligibility_summary")
    out_key = "outside the model's simulated range"
    etxt = "" if es is None else (
        f" Eligible targets, of the {int(es['annotated'].iloc[0])} CollecTRI {TF} targets (not a ChIP-seq-only set), at each row's "
        "evaluated coverage: " + "; ".join(
            f"{r['row']}: {r['eligible']} eligible ({r['not in the fit']} not in the fit, {r['ambiguous gene symbol']} ambiguous, "
            f"{r['below 0.1 UMIs per cell']} below 0.1 UMIs per cell, {r[out_key]} outside the model's range)"
            for _, r in es.iterrows())
        + ". Every target with its reason: S_g_gata1_eligibility_by_screen.csv; counts: S_g_gata1_eligibility_summary.csv.")
    (go, gdepth), (gr, grdepth) = gd["designs"]["original"], gd["designs"]["recommended"]
    transferred = gd.get("own_cells", go) * rec["cells"] / sd["original_cells"]
    gap = 100 * (c["regulons"]["gwps"] - c["regulons"]["k562_essential"]).mean()
    sh = c["shared"]
    est = sh["power estimate in every screen"]
    gas_col = "mean UMIs per cell, gasperini"
    no_est = ", ".join(f"{r['gene_symbol']} ({r[gas_col]:.0f} UMIs per cell in Gasperini)" for _, r in sh.loc[~est].iterrows()
                       ) if gas_col in sh.columns else ""
    shtxt = (f" By stable gene ID, {int(est.sum())} targets are eligible with a power estimate in all three screens; "
             f"{len(sh)} are eligible by expression alone (in the fit, ≥ 0.1 UMIs per cell): the extra "
             f"{'target is' if (~est).sum() == 1 else 'targets are'} {no_est}, expressed above the gene-set model's simulated "
             "range, so without an estimate. List: S_g_gata1_shared_targets.csv.") if gas_col in sh.columns else ""
    # c: the two screen-design simulations described separately; they do not rank the screens (Luca, 16 Dec)
    gp, tp = data["provenance"]["grids"]["gasperini_cis"], data["provenance"]["grids"]["gwps_trans"]
    def _effects(screen):
        x = data["pairs"].loc[data["pairs"]["screen"].eq(screen)].drop_duplicates(["element", "gene_id"])["population_mean_umis"]
        return len(x), float(x.median()), int((x < 0.1).sum())
    (g_n, g_med, g_low), (t_n, t_med, t_low) = _effects("gasperini_cis"), _effects("gwps_trans")
    ctxt = (f"**c**, A comparison of two different tasks, not of two screens: average power at the real depth (1×) against "
            f"cells for the two screen-design simulations; the curves answer different questions and do not rank the screens. Gasperini (cis; Figure 5b): {g_n:,} planted enhancer–gene effects, "
            f"each on a gene drawn at random from its enhancer's candidate genes (median {g_med:.2g} UMIs per cell; {g_low} below "
            f"0.1), among {int(gp['spec']['n_elements']):,} simulated enhancers with 2 guides each; BH over the "
            f"{int(gp['bh_denominator'][0]):,} candidate pairs; cells are counted per guide and a cell carries about "
            f"{gp['reference_screen']['units_per_cell_mean']:.0f} guides. Genome-wide (trans; a): 200 simulated perturbations, "
            f"each lowering the genes the real screen called for one real perturbation ({t_n:,} effects, selected from observed "
            f"discoveries; median {t_med:.2g} UMIs per cell; {t_low} below 0.1); BH over all {int(tp['bh_denominator'][0]):,} "
            "tests; cells are counted per perturbation, one per cell. Units, the choice of true effects (random candidates vs "
            "genes already called) and the testing families differ, so a higher curve does not mean a better screen.")
    rc = c["regulon_counts"]
    only = "; ".join(f"{r} only in the {'genome-wide' if k == 'gwps' else 'essential'} screen ({n} eligible targets there, "
                     f"fewer than 50 in the other)" for k, v in rc["only"].items() for r, n in v.items())
    htxt = (f" Paired denominator: the {rc['both']} regulons simulated in both screens. Each screen simulates the CollecTRI "
            f"regulons with ≥ 50 targets at ≥ 0.1 UMIs per cell in that screen ({rc['per_screen']['gwps']} genome-wide, "
            f"{rc['per_screen']['k562_essential']} essential)" + (f"; {only}." if only else "."))
    fits = {k: json.loads((b / "provenance.json").read_text()) for k, b in (("genome-wide", GWPS), ("essential", ESSENTIAL))}
    sim_v = data["provenance"]["grids"]["gwps_trans"].get("perturbo_version", "2.0.0rc12")
    eng = default_engine("replogle")
    (c_lo, c_hi), (d_lo, d_hi), (e_lo, e_hi) = (eng.support[k] for k in ("cells", "depth", "effect_percent"))
    m_lo, m_hi = np.exp(eng.support["baseline_log_mean"])
    fittxt = ("**Fits, testing and model limits.** Simulations (a–d, h): PerTurbo " + sim_v + " fits of the Replogle K562 "
              "genome-wide and essential screens (commit 503a97a). Predictions (e–g): the gene-set model with the expression "
              "references of the PerTurbo " + "; ".join(f"{fits[k]['perturbo_version']} {k} fit (commit {fits[k]['perturbo_commit'][:7]}, "
              f"fitted.h5mu sha256 {fits[k]['source']['sha256'][:12]}…)" for k in fits) + " and, for Gasperini, the fit of Figure 5. "
              f"Multiple testing: a–c, BH q < 0.1 over all {bh:,} tests of each simulated screen; d, h and the gene-set model "
              "behind e–g, BH q < 0.1 within each regulon in each simulated screen; observed calls (f, g bars), q < 0.1 from "
              "screen-wide BH in the real screen. Gene-set model limits: "
              f"{c_lo:.0f}–{c_hi:.0f} cells per perturbation, {d_lo:g}–{d_hi:g}× depth, {e_lo:.0f}–{e_hi:.0f}% decrease and "
              f"{m_lo:.2g}–{m_hi:.3g} mean UMIs per cell; coverage outside is evaluated at the nearest end (open diamonds in g), "
              "targets outside the expression range get no estimate.")
    text = f"""# Supplementary Figure (Figure 5 supplement)

**The power calculator on the Replogle K562 screens, and comparisons across screens.** Same calculator, style and
defaults as Figure 5: a {EFFECT}% decrease for the screen designs (a–c) and a {TRANS_EFFECT:.0f}% decrease (lnFC {TRANS_LFC:+.3f}) for gene sets
(d–g) unless stated; target power {TARGET:.0%}; hits at 10% FDR. Cells are counted per guide for Gasperini (high MOI, 2 guides per
element; as in Figure 5) and per perturbation for the Replogle screens (one perturbation per cell).

**a–c**, Compare screen designs, Replogle K562 genome-wide screen. Simulated screens with 200 perturbations, each carrying
the trans genes called for one real genome-wide perturbation, lowered by {EFFECT}%; every gene is tested; {sd['replicates']}
simulated screens per design; hits at BH q < 0.1 over all {bh:,} tests. Because the true effects copy the real screen's calls,
these numbers are closer to rediscovery than to a prospective effect on every gene. **a**, Average power (%) and cost of the full
experiment ({int(ref['n_units']):,} perturbations, one per cell; prices as in Figure 5). Dashed line: budget ${sd['budget']:,.0f}.
Red square: original design (~{sd['original_cells']:.0f} cells per perturbation, {ref['mean_umis_per_cell']:,.0f} UMIs per cell). Depth conventions:
in a–c, 1× is the screen's mean total of {ref['mean_umis_per_cell']:,.0f} UMIs per cell over all {int(ref['n_cells']):,} cells; the gene-set
model (d–g) counts depth as the sum of per-gene mean UMIs over the genes in the fit, {gd['depth_umis']:,.0f} per cell at 1×.
Star: recommended design ({rec['cells']} cells per perturbation, {rec['umis_per_cell']:,.0f} UMIs per cell; ${rec['cost']:,.0f}).
**b**, Average power by expression quintile of the {len(sd['at_rec']):,} true effects (the trans genes of the 200 simulated
perturbations; Q1 lowest to Q5 highest), original vs recommended design. {ctxt}

**d–f**, Estimate trans power for a gene set, the {TF} regulon in the genome-wide screen. Simulations change every target of
the regulon together (one ideal guide, 2,000 control cells, 50 screens per cell number); hits at BH q < 0.1 within the set.
**d**, Mean power of the eligible targets for each simulated lnFC of every target (rows) and cells per perturbation (columns); orange
marker, the {TRANS_EFFECT:.0f}% decrease (lnFC {TRANS_LFC:+.3f}) used in e–g and in Figure 5g–i: it lies between the simulated rows −0.10 and −0.25
(the −0.25 row is a 22% decrease, not 20%); ▼, the {TF} perturbation's real cells. **e**, Predicted power per target, cells per perturbation,
for two designs. Original: the {TF} perturbation's own coverage ({gd.get('own_cells', go):.0f} cells, evaluated at {go}, the gene-set model's
minimum), real depth. Second design, a named scenario and not Figure 5's recommended design: the screen-recommended cells per
perturbation ({gr}, from a) at {grdepth:g}× depth, the model's maximum (the screen recommendation is {rec['depth']:g}×). Figure 5's
recommended design applied to {TF} ({gd.get('own_cells', go):.0f} × {rec['cells']}/{sd['original_cells']:.0f} ≈ {transferred:.0f} cells at {rec['depth']:g}×) lies outside the
model's range (50–800 cells, at most 2× depth), so it cannot be evaluated.
**f**, Predicted number of targets called if every eligible target changes by {TRANS_EFFECT:.0f}% (sum of the per-target powers in e) under
the two designs, and the targets called in the real screen (q < 0.1); not directly comparable (see Figure 5h).

**g–h**, Comparisons across screens. **g**, Two separate quantities per screen: {TF} targets called in the real screen (observed,
filled bar) and targets predicted to reach ≥ {TARGET:.0%} power at that screen's own coverage for a {TRANS_EFFECT:.0f}% decrease (predicted,
open bar; hatched, coverage outside the model's 50–800 cells, evaluated at the nearest end of that range, so not a prediction at the
real coverage). They are not comparable counts: one is observed, the other assumes every target changes. Gasperini guide groups use cells per guide, the
gene-set model's input in Figure 5g–i:
{gtxt}.{etxt}{shtxt} **h**, Mean power of every simulated regulon at {fig6.REFERENCE_CELLS} cells per perturbation and lnFC −0.25 (a 22% decrease: the simulated effect
nearest 20%, kept as simulated and not relabelled)
in the genome-wide vs the essential screen ({len(c['regulons'])} regulons; genome-wide {abs(gap):.0f} points {'lower' if gap < 0 else 'higher'} on
average; dashed line, equal power); orange, {TF}.{htxt}

{fittxt}

All numbers come from the PerTurbo power calculator (scripts/figure5/make_figure5_supplement.py).
"""
    path.write_text(text)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--x952", type=Path, default=None)
    args = parser.parse_args()
    out = args.out
    (out / "source_data").mkdir(parents=True, exist_ok=True)
    data = fig6.load(ART)
    sd = screen_design_data("gwps_trans")
    obs = observed_gata1(data)
    gw_cells = float(obs.loc[obs["screen"].eq("gwps"), "cells"].iloc[0])
    lo, hi = default_engine("replogle").support["cells"]   # original = GATA1's own cells in the genome-wide screen
    gdes = {"original": (int(np.clip(round(gw_cells), lo, hi)), 1.0),
            "recommended": (int(np.clip(sd["rec"]["cells"], lo, hi)), design_model.snap_depth(sd["rec"]["depth"], (0.5, 1.0, 2.0)))}
    gd = gene_set_data(sd, None, baseline=GWPS, designs=gdes)
    gd["own_cells"] = gw_cells
    gd["design_names"], bar_names = gata1_names(gd["designs"])
    gd["observed"] = pd.DataFrame([{"element": f"genome-wide {r.element.split('_')[1]}", "n_tested": int(r.n_eligible),
                                    "n_called": int(r.n_called), "n_eligible": int(r.n_eligible), "cells": int(r.cells)}
                                   for r in obs.loc[obs["screen"].eq("gwps")].itertuples()])
    c = comparison_data(data, args.x952)
    fig, heat = build(sd, gd, data, c)
    for ext in ("pdf", "svg", "png"):
        fig.savefig(out / f"figure5_supplement_draft.{ext}", dpi=300 if ext == "png" else None)
    plt.close(fig)
    sd["costed"].drop(columns=["screen"], errors="ignore").to_csv(out / "source_data" / "S_a_design_grid_gwps.csv", index=False)
    heat.to_csv(out / "source_data" / "S_d_gata1_effect_sizes_gwps.csv")
    group_table(sd).to_csv(out / "source_data" / "S_b_expression_quintiles_gwps.csv", index=False)      # panel b
    calls = [{"kind": "predicted", "design": k, "label": bar_names.get(k, k), "cells": gd["designs"][k][0],
              "depth": gd["designs"][k][1], "n_eligible": int(gd["results"][k]["power"].notna().sum()),
              "targets_called": float(gd["results"][k]["power"].dropna().sum())} for k in gd["designs"]]
    calls += [{"kind": "observed (q < 0.1)", "design": "real screen", "label": str(r.element), "cells": int(r.cells),
               "depth": 1.0, "n_eligible": int(r.n_eligible), "targets_called": float(r.n_called)}
              for r in gd["observed"].itertuples()]
    pd.DataFrame(calls).to_csv(out / "source_data" / "S_f_gata1_predicted_observed_calls_gwps.csv", index=False)   # panel f
    pd.concat([gd["results"][k].assign(design=k) for k in gd["results"]]).to_csv(out / "source_data" / "S_e_gata1_genes_gwps.csv", index=False)
    c["gata1"].to_csv(out / "source_data" / "S_g_gata1_across_screens.csv", index=False)
    c["eligibility"].to_csv(out / "source_data" / "S_g_gata1_eligibility_by_screen.csv", index=False)       # every target, reason
    c["eligibility_summary"].to_csv(out / "source_data" / "S_g_gata1_eligibility_summary.csv", index=False)
    c["shared"].to_csv(out / "source_data" / "S_g_gata1_shared_targets.csv", index=False)                  # by stable ID
    c["regulons"].to_csv(out / "source_data" / "S_h_regulons_gwps_vs_essential.csv")
    pd.concat([v.assign(screen=k) for k, v in c["curves"].items()]).to_csv(out / "source_data" / "S_i_screen_curves.csv", index=False)
    numbers = {"gwps_recommended": sd["rec"], "gwps_budget": sd["budget"], "gwps_original_cells": sd["original_cells"],
               "gwps_average_power": {"original": float(sd["at_orig"]["pair_power"].mean()), "recommended": float(sd["at_rec"]["pair_power"].mean())},
               "gata1_gwps_designs": gd["designs"], "gata1_gwps_design_names": gd["design_names"], "gata1_gwps_own_cells": gw_cells, "gata1_gwps_umis_1x": float(gd["depth_umis"]),
               "gata1_gwps_powered": {k: {"n_powered": int(v["n_powered"]), "n_eligible": int(v["n_eligible"])} for k, v in gd["summaries"].items()}, "gata1_across_screens": c["gata1"].to_dict("records"),
               "regulons_compared": int(len(c["regulons"])), "regulon_counts": c["regulon_counts"],
               "gata1_shared_targets": {"eligible_by_expression": int(len(c["shared"])),
                                        "with_estimate": int(c["shared"]["power estimate in every screen"].sum()),
                                        "without_estimate": c["shared"].loc[~c["shared"]["power estimate in every screen"], "gene_symbol"].tolist()}}
    write_legend(out / "figure5_supplement_legend_draft.md", sd, gd, data, c)
    (out / "numbers_supplement.json").write_text(json.dumps(numbers, indent=1, default=str))
    print(json.dumps(numbers, indent=1, default=str))


if __name__ == "__main__":
    main()
