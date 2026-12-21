"""Analysis 3 — screen-wide power, read from repeated PerTurbo v2.0.0rc12 simulations of real screens (Figure 6)."""
from __future__ import annotations

from pathlib import Path

import os

import numpy as np
import pandas as pd
import streamlit as st

from services import charts
from services import design as shared_design
from services.report import Report, download_box
from services.interface import show_method_status, show_navigation
from utils_analysis import cost as cost_model
from utils_analysis import fig6
from utils_analysis.design import snap_cells, snap_depth
from utils_analysis.engines import default_engine
from utils_analysis.settings import env  # noqa: E402

APP_ROOT = Path(__file__).resolve().parent.parent
ARTIFACT_DIR = APP_ROOT / "artifacts"
FDR = 0.10
EFFECT_PERCENT = 35


@st.cache_data(show_spinner=False)
def _load_fig6(directory: str, signature: tuple) -> dict:
    return fig6.load(directory)


report = Report("screen_designs", "Compare screen designs: detection power and experimental cost")


def _show(fig, name: str | None = None) -> None:
    st.plotly_chart(fig, width="stretch", config=charts.PLOT_CONFIG)
    report.figure(fig, name)


st.set_page_config(page_title="Compare screen designs for power and cost", layout="wide")
dataset = show_navigation("Gasperini")
st.title("Compare screen designs for power and cost")
st.markdown("**Detection power and experimental cost of every design**")
st.caption(
    "How many true effects would a whole screen find, how does that change with more cells or deeper "
    "sequencing, and which design gives the most power for your budget? The answers come from PerTurbo "
    "simulations of real screens that were run in advance; changing a setting here does not run new simulations."
)
show_method_status()

source = "user" if dataset == "Custom" else "builtin"
if source == "user":
    st.markdown("Screen-wide power for **your screen** comes from simulating it locally from its fit: run "
                "`scripts/simulate_screen.py` on your `fitted.h5mu` (README, *Simulate your own screen*), then give "
                "the `calculator/` folder it wrote.")
    folder = st.text_input("Folder written by scripts/simulate_screen.py (its calculator/ subfolder; server path)",
                           value=env("SCREEN_SIMULATION", ""), key="a3_user_folder")
    if not fig6.user_available(folder):
        st.info("Give the calculator/ folder that scripts/simulate_screen.py wrote (screen_grid_summary.csv, "
                "screen_pair_power.parquet, screen_provenance.json).")
        st.stop()
    data = fig6.load_user(folder)
    prov = data["provenance"]
    screens = {fig6.USER_SCREEN: prov["grids"][fig6.USER_SCREEN]["label"]}
    _designs, _kind = fig6.user_designs(prov)
    st.caption(
        f"Supported: high-MOI (cis) screens simulated with scripts/simulate_screen.py from a PerTurbo fitted.h5mu (>= 2.0.0rc13); "
        f"low-MOI (trans) screens are not a supported user workflow yet. This simulation has {len(_designs)} designs, "
        + ("every cells x depth combination" if _kind == "full" else
           "a sampled grid (cells at 1x depth, depths at one cell number; use --full-grid for every combination)")
        + ": " + ", ".join(f"{c:,} cells x {d:g}" for c, d in _designs)
        + ". Every comparison and the best design for a budget use these designs only.")
    stories = {fig6.USER_SCREEN: ("Your screen, simulated from its own PerTurbo fit: each true effect is an enhancer lowering "
                                  "the expression of one of its candidate genes (a cis effect).")}
else:
    if not fig6.available(ARTIFACT_DIR):
        st.error("The simulated-screen results are missing from the app's artifacts folder (fig6_rc12_*).")
        st.stop()
    data = _load_fig6(str(ARTIFACT_DIR), fig6.signature(ARTIFACT_DIR))
    prov = data["provenance"]
    screens, stories = fig6.SCREENS, fig6.SCREEN_STORIES

screen = fig6.USER_SCREEN if source == "user" else ("gasperini_cis" if dataset == "Gasperini" else "gwps_trans")
if dataset == "Replogle K562 essential":
    st.info("Screen-wide simulations exist for the Gasperini enhancer screen and the Replogle genome-wide screen; "
            "showing the genome-wide screen.")
st.caption(f"**{screens[screen]}** (change it under *Fitted screen* in the sidebar).")
is_cis = screen in ("gasperini_cis", fig6.USER_SCREEN)
lfc = float((prov["grids"][screen].get("lfc") or [np.log(0.65)])[0])
EFFECT_PERCENT = round(100 * (1 - np.exp(lfc)))
ref = fig6.reference_screen(prov, screen)
grid = data["grid"].loc[data["grid"]["screen"].eq(screen)].copy()
if source == "builtin":
    # 2,000 cells was simulated at the real depth only, so it cannot be compared across depths: left out (Jiaqi, 2 Dec)
    grid = grid.loc[grid["cells_level"].lt(2000)]
    data = {**data, "pairs": data["pairs"].loc[~(data["pairs"]["screen"].eq(screen) & data["pairs"]["cells_level"].ge(2000))]}
grid["umis_per_cell"] = (grid["depth"] * ref["mean_umis_per_cell"]).round(-2)
pairs = data["pairs"]
unit = str(grid["cells_unit"].iloc[0])
unit_word = unit.split()[-1]  # guide / target
replicates = int(grid["replicates"].max())
n_planted = int(prov["grids"][screen].get("planted_pairs", 0))
ref_umis = float(round(ref["mean_umis_per_cell"], -2))
effect_noun = "enhancer–gene pairs" if is_cis else "perturbation–gene pairs"

with st.expander("What was simulated", expanded=False):
    st.markdown(
    f"{stories[screen]} PerTurbo was fitted to the real screen "
    f"({ref['n_cells']:,} cells, {ref['mean_umis_per_cell']:,.0f} UMIs per cell on average). From that fit, "
    f"{replicates} new screens were simulated for each design. In every simulated screen, the same {n_planted:,} "
    f"{effect_noun} carry a true {EFFECT_PERCENT} % decrease in expression; every other pair has no effect. "
    f"PerTurbo then analysed each simulated screen as it would a real one, calling hits at {FDR:.0%} FDR. "
    "*Power* below is how often the true effects were found."
)

# ---- sidebar: the selected design, power settings, budget and cost --------------------------------
st.sidebar.header("Designs to compare")
_all_cells = sorted(grid["cells_level"].astype(int).unique())
_all_depths = sorted(grid["depth"].astype(float).unique())
if len(_all_cells) > 1:
    c_lo, c_hi = st.sidebar.select_slider(
        f"Cells per {unit_word}: range", options=_all_cells, value=(_all_cells[0], _all_cells[-1]), key=f"a3_cells_range_{screen}",
        format_func=lambda c: f"{c:,}",
        help="Only the simulated designs in this range are shown and compared; the best design within budget is chosen "
             "among them.")
else:
    c_lo = c_hi = _all_cells[0]
if len(_all_depths) > 1:
    d_lo, d_hi = st.sidebar.select_slider(
        "Sequencing depth: range", options=_all_depths, value=(_all_depths[0], _all_depths[-1]), key=f"a3_depth_range_{screen}",
        format_func=lambda d: f"{d * ref['mean_umis_per_cell']:,.0f} UMIs", help="UMIs per cell; the real screen is 1×.")
else:
    d_lo = d_hi = _all_depths[0]
grid = grid.loc[grid["cells_level"].between(c_lo, c_hi) & grid["depth"].between(d_lo, d_hi)]
_keep = set(zip(grid["cells_level"].astype(int), grid["depth"].astype(float)))
_scr = data["pairs"]["screen"].eq(screen)
_in_range = np.fromiter(((int(c), float(d)) in _keep for c, d in zip(data["pairs"]["cells_level"], data["pairs"]["depth"])),
                        dtype=bool, count=len(data["pairs"]))
data = {**data, "pairs": data["pairs"].loc[~_scr.to_numpy() | _in_range]}
st.sidebar.caption(f"{len(grid)} simulated designs in this range.")

umis_of = {(int(c), float(d)): float(u) for c, d, u in zip(grid["cells_level"], grid["depth"], grid["umis_per_cell"])}
cells_options = sorted(grid["cells_level"].astype(int).unique())
ref_cells = fig6.REFERENCE_CELLS if fig6.REFERENCE_CELLS in cells_options else cells_options[len(cells_options) // 2]
real_cells = float(ref["n_cells"]) * float(ref["units_per_cell_mean"]) / float(ref["n_units"])  # the real screen's coverage
state = st.session_state
TILES_KEY = f"a3_tiles_{screen}"
design_key = dataset                 # the design is shared with the other two applications, per fitted screen


def _on_tile_click() -> None:
    points = (state.get(TILES_KEY) or {}).get("selection", {}).get("points", [])
    if points and points[0].get("customdata"):
        c, u = points[0]["customdata"][:2]
        match = [d for (cc, d), uu in umis_of.items() if cc == int(c) and abs(uu - float(u)) < 1]
        if match:
            shared_design.set_manual(design_key, int(c), match[0])
            st.toast(f"Selected {int(c):,} {unit} · {float(u):,.0f} UMIs per cell: details in section 2 below.", icon="👇")


st.sidebar.header("Design")
st.sidebar.caption("Start from the original screen or the recommended design, or set one by hand (clicking a tile in the "
                   "chart does the same). The design carries over to the other two applications.")
design_box = st.sidebar.container()

st.sidebar.header("Power settings")
target_pct = shared_design.target_power(
    "a3", label="Target power (%)", help=f"An effect counts as reliably detected when it is found in at least this share of "
                                         f"the {replicates} simulated screens.")
target = target_pct / 100.0
min_umis = st.sidebar.number_input(
    "Minimum expression of the affected gene (mean UMIs per cell)", min_value=0.0, value=0.0, step=0.05, format="%.2f",
    key=f"a3_min_umis_{screen}",
    help="Count only true effects on genes at least this expressed in the screen; 0 keeps all of them. Applies to every "
         "number and chart on this page.")
st.sidebar.caption(f"Fixed by the simulations: a {EFFECT_PERCENT} % decrease for every true effect, and hits called at "
                   f"{FDR:.0%} FDR (Benjamini–Hochberg).")

st.sidebar.header("Budget and cost")
st.sidebar.caption("These change only the cost of each design and which designs you can afford, not their power.")
defaults = cost_model.CostParameters()
UNITS_KEY, MOI_KEY = f"a3_units_{screen}", f"a3_moi_{screen}"


def _params() -> cost_model.CostParameters:
    return cost_model.CostParameters(
        kit_cost=state.get("a3_cost_kit", defaults.kit_cost), reactions_per_kit=int(state.get("a3_cost_rxn", defaults.reactions_per_kit)),
        cells_per_reaction=int(state.get("a3_cost_cells", defaults.cells_per_reaction)),
        flow_cell_cost=state.get("a3_cost_fc", defaults.flow_cell_cost),
        reads_per_flow_cell=state.get("a3_cost_reads", int(defaults.reads_per_flow_cell / 1e6)) * 1e6,
        saturation=state.get("a3_cost_sat", int(defaults.saturation * 100)) / 100)


_ref_cost = cost_model.design_costs(grid, n_units=int(state.get(UNITS_KEY, ref["n_units"])),
                                    units_per_cell=float(state.get(MOI_KEY, round(ref["units_per_cell_mean"], 1))), params=_params())
_ref_row = _ref_cost.loc[_ref_cost["cells_level"].eq(ref_cells) & np.isclose(_ref_cost["depth"], 1.0), "cost"]
reference_cost = float(_ref_row.iloc[0]) if len(_ref_row) else float(_ref_cost["cost"].median())   # depth range may exclude 1x
from utils_analysis.engines import EXAMPLE   # the paper's example screen starts at its configured budget (configs/figure5.json)
_start_budget = (float(EXAMPLE["screen_design"]["budget_usd"]) if screen == EXAMPLE["screen_design"]["screen"]
                 else float(cost_model.nice_budget(reference_cost)))
budget = st.sidebar.number_input(
    "Budget (USD)", min_value=0.0, value=_start_budget, step=1000.0, format="%.0f",
    key=f"a3_budget_{screen}", help="Money for library preparation and sequencing.")
n_units = st.sidebar.number_input(
    f"{ref['unit_name'].capitalize()} in your screen", min_value=1, value=int(ref["n_units"]), step=100,
    key=UNITS_KEY, help=f"Including controls; the real screen had {ref['n_units']:,}.")
units_per_cell = st.sidebar.number_input(
    f"{ref['unit_name'].capitalize()} per cell", min_value=0.1, value=float(round(ref["units_per_cell_mean"], 1)), step=1.0,
    key=MOI_KEY, help=f"Multiplicity of infection; the real screen had {ref['units_per_cell_mean']:.1f}.")
with st.sidebar.expander("Prices", expanded=False):
    st.number_input("10x kit price (USD)", min_value=0.0, value=defaults.kit_cost, step=100.0, format="%.2f",
                    key="a3_cost_kit", help="Chromium GEM-X Single Cell 3' Kit v4, 16 reactions: \\$27,575.58 list price.")
    st.number_input("Reactions per kit", min_value=1, value=defaults.reactions_per_kit, step=1, key="a3_cost_rxn")
    st.number_input("Cells per reaction", min_value=1, value=defaults.cells_per_reaction, step=1_000, key="a3_cost_cells",
                    help="GEM-X recovers up to 20,000 cells per reaction.")
    st.number_input("Flow cell price (USD)", min_value=0.0, value=defaults.flow_cell_cost, step=500.0, format="%.0f",
                    key="a3_cost_fc", help="NovaSeq X 25B flow cell, about \\$20,000 at a core facility.")
    st.number_input("Reads per flow cell (millions)", min_value=1, value=int(defaults.reads_per_flow_cell / 1e6),
                    step=1_000, key="a3_cost_reads")
    st.slider("Sequencing saturation (%)", 0, 95, int(defaults.saturation * 100), 5, key="a3_cost_sat",
              help="Reads per cell = UMIs per cell ÷ (1 − saturation).")
    st.caption("Cost = library preparation + sequencing (scPower cost function, Schmid et al. 2021); US list prices, "
               "Nov 2026. Replace them with your own quotes.")

# ---- every result below comes from the per-pair table, so the expression filter applies to all of it ------
pairs = fig6.eligible_pairs(data["pairs"], screen, min_umis)
n_eligible = int(pairs.drop_duplicates(["element", "gene_id"]).shape[0])
if n_eligible == 0:
    st.warning(f"No true effect is on a gene with at least {min_umis:g} UMIs per cell; lower the minimum expression.")
    st.stop()
filtered = min_umis > 0
grid["planted_recovery_mean"] = [fig6.recovery_by_design(pairs).get((int(c), float(d)), np.nan)
                                 for c, d in zip(grid["cells_level"], grid["depth"])]
denominator = (f"{n_eligible:,} of the {n_planted:,} simulated true effects" + (f" (genes with ≥ {min_umis:g} UMIs per cell)" if filtered else ""))
costed = cost_model.design_costs(grid, n_units=n_units, units_per_cell=units_per_cell, params=_params())
costed["affordable"] = costed["cost"] <= budget
best = cost_model.best_under_budget(costed, budget)
if best is not None:
    _best_depth = float(costed.loc[costed["cells_level"].eq(best["cells_level"]) & np.isclose(costed["umis_per_cell"], best["umis_per_cell"]), "depth"].iloc[0])
    shared_design.store_recommended(design_key, {
        "cells": int(best["cells_level"]), "depth": _best_depth, "umis_per_cell": float(best["umis_per_cell"]), "budget": float(budget),
        "cost": float(best["cost"]), "power": float(best["planted_recovery_mean"]), "source": "Compare screen designs"})
else:
    shared_design.store_recommended(design_key, None, budget=float(budget))   # no design fits: no recommended design anywhere
design = shared_design.design_controls(
    "a3", design_key, cells_name=f"Cells per {unit_word}", cells_options=cells_options,
    depth_options=sorted(grid["depth"].astype(float).unique()), umis_at_1x=float(ref["mean_umis_per_cell"]),
    original_override={"cells": real_cells, "depth": 1.0, "label": "the real screen"}, container=design_box)
cells = int(design.cells)
_depths_here = sorted(grid.loc[grid["cells_level"].eq(cells), "depth"].astype(float).unique())
depth = snap_depth(design.depth, _depths_here)
if depth != design.depth:
    design_box.caption(f"{cells:,} {unit} was not simulated at {design.depth:g}× depth; showing {depth:g}×.")
point = (cells, depth)
umis = umis_of[point]
row = fig6.point_summary(grid, screen, cells, depth)
powered_here = fig6.fraction_powered(pairs, screen, target, depth=depth, cells=cells).iloc[0]
recovery = float(row["planted_recovery_mean"])
color = charts.SCREEN_COLORS.get(screen, charts.SINGLE)

# ---- 1. every design: power, cost and the budget -----------------------------------------------------
def best_power_ok(design) -> bool:
    """Whether most true effects reach the target power at this design (median pair power >= target)."""
    here = fig6.fraction_powered(pairs, screen, target, depth=float(design["depth"]), cells=int(design["cells_level"]))
    return bool(len(here)) and float(here["median_pair_power"].iloc[0]) >= target

st.header("1 · Power and cost of every simulated design")
if best is None:
    cheapest = costed.sort_values("cost").iloc[0]
    st.warning(f"Your budget of \\${budget:,.0f} is below the cheapest simulated design: {int(cheapest['cells_level']):,} {unit} at "
               f"{cheapest['umis_per_cell']:,.0f} UMIs per cell costs \\${cheapest['cost']:,.0f}. Raise the budget, or lower the "
               "number of guides or raise the guides per cell under *Budget and cost*.")
else:
    below = "" if best_power_ok(best) else (f" It is the best you can afford, but it stays below your {target_pct} % target "
                                             "for most effects; more budget would find more.")
    st.success(
        f"**Recommended design within \\${budget:,.0f}: {int(best['cells_level']):,} {unit} at {best['umis_per_cell']:,.0f} UMIs per cell.** "
        f"It finds {best['planted_recovery_mean']:.0%} of the true effects in one screen and costs \\${best['cost']:,.0f}: "
        f"{best['n_cells']:,.0f} cells in {best['kits']} kit(s) (\\${best['library_cost']:,.0f}) and "
        f"{best['reads_per_cell']:,.0f} reads per cell on {best['flow_cells']} flow cell(s) (\\${best['sequencing_cost']:,.0f})." + below)
    if (int(best["cells_level"]), _best_depth) != point:
        st.button("Use the recommended design", type="primary", on_click=shared_design.choose, args=(shared_design.RECOMMENDED,),
                  help="Select the best affordable design here and on the other two applications.")
show_cost = st.toggle("Show the cost in every tile", key="a3_show_cost",
                      help="Writes each design's total cost (library preparation + sequencing) under its average power.")
left, right = st.columns([3, 2], gap="large")
with left:
    heatmap = charts.budget_heatmap_chart(costed, unit=unit, best=None if best is None else (best["cells_level"], best["umis_per_cell"]),
                                          selected=(cells, umis), replicates=replicates, show_cost=show_cost,
                                          real=(real_cells, ref_umis) if (c_lo <= real_cells <= c_hi and d_lo <= 1.0 <= d_hi) else None)
    st.plotly_chart(heatmap, width="stretch", config=charts.PLOT_CONFIG, key=TILES_KEY, on_select=_on_tile_click, selection_mode="points")
    report.figure(heatmap, "Average power of every design (cells x depth), budget, original and recommended designs")
    st.caption(
        f"Every simulated design (paper Figure 5b): sequencing depth across, {unit} up. Each tile shows the **average "
        f"power**: the power of each true effect (the fraction of the {replicates} simulated screens that detected it), "
        "averaged over all true effects; equivalently, the fraction of the true effects one screen finds. Designs left of "
        "and below the dashed line fit your budget (cost of the full experiment: every guide of your library at this "
        "coverage, not the simulated screen). The star marks the **recommended design**: the affordable design with the "
        "highest average power (ties go to the cheaper design); there is one for every budget above the cheapest design, "
        f"even if it stays below your target power. The red square marks the **original design**, the real screen "
        f"(~{real_cells:,.0f} {unit}, {ref_umis:,.0f} UMIs per cell; outlined at the nearest simulated design); the dark "
        "square marks the selected design, shown below. Click a tile to select it.")
with right:
    _show(charts.budget_power_chart(cost_model.max_power_vs_budget(costed), budget=budget), "Best average power vs budget")
    st.caption(f"The highest share of true effects found among the {len(grid)} simulated designs, as the budget grows. "
               f"The best design is the best **among the {len(grid)} simulated designs**, ranked by the share of true "
               "effects found per screen (not by the share above your target power). Changing the number of perturbations "
               "or the MOI changes the cost only: the simulated power, and its multiple-testing burden, are not recomputed.")

# ---- original vs recommended: by expression and by effect size (Figure 5c-d) ------------------------------
@st.cache_resource(show_spinner=False)
def _cis_engine():
    return default_engine("gasperini")


_depth_values = sorted(grid["depth"].astype(float).unique())
orig_point = (snap_cells(real_cells, cells_options), 1.0) if any(np.isclose(_depth_values, 1.0)) else None
rec_point = None if best is None else (int(best["cells_level"]), _best_depth)
compare = {}
if orig_point is not None:
    compare["original"] = fig6.pairs_at(pairs, screen, *orig_point)
if rec_point is not None:
    compare["recommended"] = fig6.pairs_at(pairs, screen, *rec_point)
compare = {k: v for k, v in compare.items() if len(v)}
if compare:
    st.markdown("#### Original and recommended design: by expression and by effect size")
    left, right = st.columns(2, gap="large")
    with left:
        quint = fig6.expression_quantile_table(compare, 5)
        _show(charts.expression_groups_chart(quint, list(compare), target), "Average power by expression quintile, original and recommended")
        report.table(quint, "Average power by expression quintile (original and recommended designs)")
        st.caption(f"The same true effects in five equal groups ({int(quint['n'].iloc[0])} each) by the affected gene's mean UMIs per "
                   "cell: " + "; ".join(f"Q{i + 1} {r.umis_min:.2g}–{r.umis_max:.2g}" for i, r in enumerate(quint.itertuples()))
                   + ". Error bars: standard error of the group mean over its effects (variation between effects, not between "
                   "simulated screens).")
    with right:
        if screen == "gasperini_cis":
            engine = _cis_engine()
            designs = {k: (v, (orig_point if k == "original" else rec_point)[0], (orig_point if k == "original" else rec_point)[1])
                       for k, v in compare.items()}
            curve = fig6.effect_size_curve(designs, engine)
            # the points average the same true effects as the lines: those passing the expression filter (Luca, 16 Dec)
            sims = {k: (fig6.effect_anchor_points(data.get("effect_anchors"), screen, *(orig_point if k == "original" else rec_point),
                                                  anchor_pairs=data.get("effect_anchor_pairs"), keep=v if filtered else None)
                        or [(EFFECT_PERCENT, float(v["pair_power"].mean()))]) for k, v in compare.items()}
            _show(charts.effect_size_chart(curve, sims, fig6.simulated_effect_sizes(engine), target, mark_effect=EFFECT_PERCENT),
                  "Average power vs assumed effect, original and recommended")
            report.table(curve, "Average power vs assumed effect (power model), original and recommended designs")
            st.caption("Lines: the calculator's cis power model for the same true effects; it interpolates between the effect "
                       "sizes it was simulated at (triangles) and gives no estimate outside them. Circles: screens simulated "
                       f"directly at each effect size with the same true effects and design ({EFFECT_PERCENT} %: the grid above), "
                       f"{replicates} per point: a check of the model across effect sizes."
                       + (f" Lines and circles both average the {n_eligible:,} true effects on genes with ≥ {min_umis:g} UMIs "
                          "per cell." if filtered else ""))
        else:
            st.caption("Power against the assumed effect needs the cis power model; it is shown for the Gasperini screen.")

# ---- 2. the selected design ---------------------------------------------------------------------------
sel_cost = costed.loc[costed["cells_level"].eq(cells) & np.isclose(costed["depth"], depth)].iloc[0]
st.header(f"2 · Selected design: {fig6.design_label(cells, umis, unit)}")
st.caption(f"Costs \\${sel_cost['cost']:,.0f} ({'within' if sel_cost['affordable'] else 'over'} your budget): "
           f"{sel_cost['n_cells']:,.0f} cells in {int(sel_cost['kits'])} kit(s), {sel_cost['reads_per_cell']:,.0f} reads per "
           f"cell on {int(sel_cost['flow_cells'])} flow cell(s).")
m = st.columns(4)
m[0].metric("Average power", f"{recovery:.1%}",
            help=f"The power of one true effect is the fraction of the {replicates} simulated screens that detected it; this is "
                 f"its average over the {denominator}. Equivalently: one screen finds this fraction of the true effects.")
m[1].metric(f"Effects found in ≥ {target_pct} % of screens", f"{powered_here['fraction_powered']:.1%}",
            help="Share of true effects this design detects reliably."
                 + (f" 95 % range {row['fraction_pairs_ge_target_lo']:.0%}–{row['fraction_pairs_ge_target_hi']:.0%}."
                    if target_pct == 80 and not filtered else ""))
m[2].metric("Power of the typical effect (median)", f"{powered_here['median_pair_power']:.0%}",
            help="Half of the true effects are detected more often than this.")
m[3].metric("False-positive rate", f"{row['null_element_fpr_p05']:.1%}",
            help="Share of no-effect tests with p < 0.05; about 5 % means the test is well calibrated.")
st.markdown(
    f"With **{cells:,} {unit}** and **{umis:,.0f} UMIs per cell**, one screen finds on average **{recovery:.0%}** of "
    f"true {EFFECT_PERCENT} % decreases. **{powered_here['fraction_powered']:.0%}** of the true effects are found in at "
    f"least {target_pct} % of screens.")
spec_ = prov["grids"][screen].get("spec", {})
scope = (f"one planted cis effect on each of {n_planted:,} enhancers among {int(spec_.get('n_elements', 0)) or 'the'} simulated "
         f"enhancers; BH over all {int(row['bh_denominator']):,} candidate enhancer–gene pairs tested"
         if is_cis else
         f"200 simulated perturbations, each carrying the trans genes of a real GWPS perturbation, tested against every gene "
         f"({int(row['bh_denominator']):,} tests)")
st.caption(f"**Denominator:** {denominator}. The true effects are a sample, not every pair in the real screen: {scope}.")

at_design = fig6.pairs_at(pairs, screen, cells, depth)
PAIR_KEY, PAIR_CLICK = f"a3_pair_{screen}", f"a3_pair_click_{screen}"
pair_keys = [f"{e}|{g}" for e, g in zip(at_design["element"].astype(str), at_design["gene_id"].astype(str))]
pair_label = {k: f"{s} · {k.split('|')[0]}" for k, s in zip(pair_keys, at_design.get("gene_symbol", at_design["gene_id"]).astype(str))}
if state.get(PAIR_KEY) not in pair_keys and pair_keys:      # start on the true effect closest to the median expression
    mid = (at_design["population_mean_umis"] - at_design["population_mean_umis"].median()).abs().idxmin()
    state[PAIR_KEY] = pair_keys[at_design.index.get_loc(mid)]


def _on_pair_click() -> None:
    points = (state.get(PAIR_CLICK) or {}).get("selection", {}).get("points", [])
    if points and points[0].get("customdata"):
        key = f"{points[0]['customdata'][0]}|{points[0]['customdata'][1]}"
        if key in pair_keys:
            state[PAIR_KEY] = key


left, right = st.columns(2, gap="large")
with left:
    st.markdown("**Power of each true effect** (this design)")
    _show(charts.power_histogram_chart(at_design["pair_power"], target, low_power=0.10), "Power of each true effect, selected design")
    st.caption(f"Power of each of the {len(at_design):,} true effects = the fraction of the {replicates} simulated "
               f"screens that detected it; the dashed line is the {target_pct} % target. Counts above the chart: effects "
               f"almost never detected (≤ 10 %) and effects detected reliably (≥ {target_pct} %).")
with right:
    st.markdown("**Power by expression of the affected gene** (this design; click a dot)")
    sel_pair = tuple(state[PAIR_KEY].split("|", 1)) if state.get(PAIR_KEY) else None
    scatter = charts.pair_power_scatter_chart(at_design, fig6.power_by_expression(at_design, n_bins=8), target_power=target,
                                              selected=sel_pair, replicates=replicates)
    st.plotly_chart(scatter, width="stretch", config=charts.PLOT_CONFIG, key=PAIR_CLICK, on_select=_on_pair_click, selection_mode="points")
    report.figure(scatter, "Power vs expression of the affected gene, selected design")
    st.caption(f"Each dot is one of the same {len(at_design):,} true effects, at its gene's expression; colour is the gene's "
               "dispersion θ (low θ = noisier gene, harder to detect at the same expression); the line is the mean in eight "
               "expression groups. Effects on lowly expressed genes make up the low-power tail. Click a dot to follow "
               "that true effect below.")
    quart = at_design.assign(group=pd.qcut(at_design["population_mean_umis"].rank(method="first"), 5,
                                            labels=["Q1 (lowest)", "Q2", "Q3", "Q4", "Q5 (highest)"]))
    qtab = quart.groupby("group", observed=True).agg(
        expression=("population_mean_umis", lambda s: f"{s.min():.2g}–{s.max():.2g}"), true_effects=("pair_power", "size"),
        average_power=("pair_power", "mean"), reliably=("pair_power", lambda s: (s >= target - 1e-12).mean())).reset_index()
    report.table(qtab, "Average power by expression group (quintiles of mean UMIs per gene), selected design")
    st.markdown("**Average power by expression group** (this design)")
    st.dataframe(qtab.rename(columns={"group": "Expression group", "expression": "UMIs per cell", "true_effects": "True effects",
                                      "average_power": "Average power", "reliably": f"Found in ≥ {target_pct} % of screens"})
                 .style.format({"Average power": "{:.0%}", f"Found in ≥ {target_pct} % of screens": "{:.0%}"}),
                 hide_index=True, width="stretch")

# ---- one true effect across designs (zoom from the heatmap to a single gene) ------------------------------
if pair_keys:
    st.markdown("### One true effect across designs")
    chosen = st.selectbox("True effect (gene · enhancer or perturbation)", pair_keys, key=PAIR_KEY, format_func=pair_label.get,
                          help="Click a dot in the chart above, or type a gene name to search.")
    element_id, gene_id = chosen.split("|", 1)
    one = fig6.eligible_pairs(data["pairs"], screen, 0.0)
    one = one.loc[one["element"].astype(str).eq(element_id) & one["gene_id"].astype(str).eq(gene_id)]
    one = one.assign(umis_per_cell=[umis_of.get((int(c), float(d)), np.nan) for c, d in zip(one["cells_level"], one["depth"])])
    row1 = one.iloc[0]
    st.markdown(f"**{pair_label[chosen]}**: the affected gene has {float(row1['population_mean_umis']):.3g} UMIs per cell in the "
                f"screen (θ {float(row1['baseline_theta']):.3g}); true effect: a {EFFECT_PERCENT} % decrease.")
    g1, g2 = st.columns(2, gap="large")
    with g1:
        vs_cells = one.loc[np.isclose(one["depth"], depth)].sort_values("cells_level")
        _show(charts.band_curves_chart([{"name": "power", "frame": vs_cells, "color": "#d62728"}], "cells_level",
                                       unit.capitalize(), y_col="pair_power", ylabel="Power", unit=unit, lo_col=None,
                                       hi_col=None, target_power=target, current_x=cells))
        st.caption(f"Power of this true effect as {unit} change, at {umis:,.0f} UMIs per cell.")
    with g2:
        vs_depth = one.loc[one["cells_level"].eq(cells)].sort_values("depth")
        if len(vs_depth) > 1:
            _show(charts.band_curves_chart([{"name": "power", "frame": vs_depth, "color": "#d62728"}], "umis_per_cell",
                                           "Mean UMIs per cell", y_col="pair_power", ylabel="Power", unit="UMIs per cell",
                                           lo_col=None, hi_col=None, x_format=",.0f", target_power=target, current_x=umis))
            st.caption(f"Power of this true effect as sequencing depth changes, at {cells:,} {unit}.")
        else:
            st.info(f"{cells:,} {unit} was simulated at the real screen's depth only; choose fewer cells to compare depths.")

export = at_design.assign(
    screen=screen, simulation=prov.get("perturbo", ""), reference_screen=ref.get("source", ""),
    pair_family=("candidate enhancer-gene cis pairs" if is_cis else "perturbation x gene trans pairs"),
    cells_unit=unit, cells_per_unit=int(cells), umis_per_cell=float(umis), effect_lnfc=float(lfc),
    effect=f"{EFFECT_PERCENT} % decrease", decision=f"BH q < {FDR:g} over {int(row['bh_denominator']):,} tests",
    replicates=replicates, min_umis_filter=float(min_umis), target_power=target)
report.table(export, "Every true effect at the selected design, with its power")
st.download_button(f"Download these {len(at_design):,} true effects with their power (CSV)", export.to_csv(index=False).encode("utf-8"),
                   file_name=f"screen_power_{screen}_c{cells}_umis{umis:.0f}_pairs.csv", mime="text/csv", key="a3_pairs_download",
                   help="The same pairs as the two charts above, with the simulation, design units, effect, test and number "
                        "of simulated screens on every row.")

# ---- 3. more views -------------------------------------------------------------------------------------
with st.expander("3 · How power changes with cells, depth and expression (more views)", expanded=False):
    left, right = st.columns(2, gap="large")
    with left:
        st.markdown(f"**More cells** (at {umis:,.0f} UMIs per cell)")
        curve = fig6.cells_curve(grid, screen, depth)
        _show(charts.band_curves_chart(
            [{"name": "true effects found", "frame": curve, "color": color}], "cells_level", unit.capitalize(),
            y_col="planted_recovery_mean", ylabel="Average power", unit=unit, lo_col=None, hi_col=None, current_x=cells))
        st.caption(f"Each point is the average over {replicates} simulated screens. The simulation error is below ± 1 "
                   "percentage point, too small to draw as a band.")
    with right:
        st.markdown(f"**Deeper sequencing** (at {cells:,} {unit})")
        dcurve = fig6.depth_curve(grid, screen, cells)
        if len(dcurve) > 1:
            _show(charts.band_curves_chart(
                [{"name": "true effects found", "frame": dcurve, "color": color}], "umis_per_cell", "Mean UMIs per cell",
                y_col="planted_recovery_mean", ylabel="Average power", unit="UMIs per cell", lo_col=None, hi_col=None,
                x_format=",.0f", current_x=umis))
            st.caption(f"{min(_depth_values):g}× to {max(_depth_values):g}× the real screen's depth ({ref_umis:,.0f} UMIs per cell at 1×).")
        else:
            st.info(f"{cells:,} {unit} was simulated at the real screen's depth only; choose fewer cells to compare depths.")

    left, right = st.columns(2, gap="large")
    with left:
        st.markdown("**By expression of the affected gene** (quintiles)")
        quart, edges = fig6.quartile_curves(pairs, screen, depth, n=5)
        qs = [f"Q{i}" for i in range(1, 6)]
        names = {q: (f"{q} lowest (< {edges[1]:.2g} UMIs/cell)" if i == 0 else f"{q} highest (> {edges[-2]:.2g})" if i == 4
                     else f"{q} ({edges[i]:.2g}–{edges[i + 1]:.2g})") for i, q in enumerate(qs)}
        _show(charts.band_curves_chart(
            [{"name": names[q], "frame": quart[q], "color": charts.QUINTILE_COLORS[q]} for q in qs],
            "cells_level", unit.capitalize(), y_col="recovery", ylabel="Average power", unit=unit,
            lo_col=None, hi_col=None, current_x=cells))
        st.caption(f"The simulated true effects of the whole screen (not one locus) split into five equal groups "
                   f"({int(quart['Q1']['n_pairs'].iloc[0])} each) by how strongly the affected gene is expressed, at "
                   f"{umis:,.0f} UMIs per cell.")
    with right:
        st.markdown(f"**Effects found reliably** (in ≥ {target_pct} % of screens)")
        fp = fig6.fraction_powered(pairs, screen, target, depth=depth)
        if target_pct == 80 and not filtered:
            band = grid.loc[np.isclose(grid["depth"], depth), ["cells_level", "fraction_pairs_ge_target_lo", "fraction_pairs_ge_target_hi"]]
            fp = fp.merge(band, on="cells_level", how="left").rename(columns={"fraction_pairs_ge_target_lo": "lo", "fraction_pairs_ge_target_hi": "hi"})
        _show(charts.band_curves_chart(
            [{"name": "effects found reliably", "frame": fp, "color": color}], "cells_level", unit.capitalize(),
            y_col="fraction_powered", ylabel=f"Found in ≥ {target_pct} % of screens", unit=unit, current_x=cells))
        st.caption(
            f"Share of the true effects found in at least {target_pct} % of the {replicates} simulated screens, at "
            f"{umis:,.0f} UMIs per cell"
            + (". The shaded band is the 95 % bootstrap interval; drawn only for the 80 % target." if target_pct == 80 and not filtered else "."))

    left, right = st.columns(2, gap="large")
    with left:
        st.markdown(f"**Found reliably vs depth** (at {cells:,} {unit})")
        by_depth = fig6.fraction_powered(pairs, screen, target, depth=None, cells=cells)
        by_depth["umis_per_cell"] = [umis_of[(cells, float(d))] for d in by_depth["depth"]]
        if len(by_depth) > 1:
            _show(charts.band_curves_chart(
                [{"name": "effects found reliably", "frame": by_depth, "color": color}], "umis_per_cell", "Mean UMIs per cell",
                y_col="fraction_powered", ylabel=f"Found in ≥ {target_pct} % of screens", unit="UMIs per cell",
                lo_col=None, hi_col=None, x_format=",.0f", current_x=umis, height=320))
        else:
            st.info(f"{cells:,} {unit} was simulated at the real screen's depth only.")
    with right:
        st.markdown("**Found reliably by expression** (this design)")
        by_expr = fig6.powered_by_expression(at_design, target)
        _show(charts.band_curves_chart(
            [{"name": "effects found reliably", "frame": by_expr, "color": color}], "median_umis",
            "Expression of the affected gene (mean UMIs per cell)", y_col="fraction_powered",
            ylabel=f"Found in ≥ {target_pct} % of screens", unit="UMIs per cell", lo_col=None, hi_col=None,
            x_format=".3g", height=320))
        st.caption(f"Five equal groups of the {len(at_design):,} effects by expression; points at each group's median.")

with st.expander("Cost of every simulated design", expanded=False):
    table = costed.sort_values("cost")[["cells_level", "umis_per_cell", "reads_per_cell", "n_cells", "kits", "flow_cells",
                                        "library_cost", "sequencing_cost", "cost", "planted_recovery_mean", "affordable"]]
    st.dataframe(table.rename(columns={
        "cells_level": unit.capitalize(), "umis_per_cell": "UMIs per cell", "reads_per_cell": "Reads per cell",
        "n_cells": "Cells to load", "kits": "Kits", "flow_cells": "Flow cells", "library_cost": "Library prep (USD)",
        "sequencing_cost": "Sequencing (USD)", "cost": "Total (USD)", "planted_recovery_mean": "Average power",
        "affordable": "Within budget"}).style.format({
        "UMIs per cell": "{:,.0f}", "Reads per cell": "{:,.0f}", "Cells to load": "{:,.0f}", "Library prep (USD)": "${:,.0f}",
        "Sequencing (USD)": "${:,.0f}", "Total (USD)": "${:,.0f}", "Average power": "{:.1%}"}),
        hide_index=True, width="stretch")

# ---- details --------------------------------------------------------------
with st.expander("Simulation details and downloads", expanded=False):
    gprov = prov["grids"].get(screen, {})
    spec = gprov.get("spec", {})
    family = ("all candidate enhancer–gene pairs of the simulated enhancers (about 1 % carry a true effect, as in the real screen)"
              if is_cis else "every perturbation × every gene in the screen")
    st.markdown(
        f"- **Model:** PerTurbo, fitted to the full {ref['source']} screen.\n"
        f"- **True effects:** {n_planted:,} {effect_noun}, each a natural-log fold change of {spec.get('lfc', np.log(0.65)):.3f} "
        f"({EFFECT_PERCENT} % decrease), with fully active guides; the same pairs at every design.\n"
        f"- **Simulated screens:** {replicates} per design, {len(grid)} designs.\n"
        f"- **Hit calling:** PerTurbo's conditional randomization test, Benjamini–Hochberg at {FDR:.0%} FDR over "
        f"{int(row['bh_denominator']):,} tests ({family}).\n"
        f"- **Depth:** each simulated cell keeps the library size of a real cell, scaled by 0.5 to 4; 1× = "
        f"{ref['mean_umis_per_cell']:,.0f} UMIs per cell on average (median {ref['median_umis_per_cell']:,.0f}).\n"
        f"- **False-positive check:** tests without a true effect reach p < 0.05 in "
        f"{grid['null_element_fpr_p05'].min():.1%}–{grid['null_element_fpr_p05'].max():.1%} of cases across designs (5 % expected).")
    summary = grid.drop(columns=["screen"]).sort_values(["depth", "cells_level"])
    st.download_button("Download the design summary (CSV)", summary.to_csv(index=False).encode("utf-8"),
                       file_name=f"screen_power_{screen}_designs.csv", mime="text/csv")
    st.caption("The power of every true effect at the selected design is downloaded under *Selected design*.")
report.table(costed.drop(columns=["screen"], errors="ignore").sort_values(["depth", "cells_level"]),
             "Every simulated design: power, cost and whether it fits the budget")
report.settings(
    fitted_screen=dataset, simulation=screens[screen], perturbo=prov.get("perturbo", ""), reference_screen=ref,
    effect=f"{EFFECT_PERCENT} % decrease (lnFC {lfc:.4f}), fixed by the simulations", hit_calling=f"BH q < {FDR:g}",
    simulated_screens_per_design=replicates, true_effects=denominator,
    design={"preset": design.preset, "cells_per_unit": cells, "cells_unit": unit, "depth": depth, "umis_per_cell": umis},
    original_design={"cells_per_unit": real_cells, "umis_per_cell": ref_umis},
    recommended_design=None if best is None else {"cells_per_unit": int(best["cells_level"]), "umis_per_cell": float(best["umis_per_cell"]),
                                                  "cost_usd": float(best["cost"]), "rule": "highest average power within budget; ties: cheaper"},
    target_power=target, min_expression_umis=float(min_umis), cells_range=[c_lo, c_hi], depth_range=[d_lo, d_hi],
    budget_usd=float(budget), library={"units": int(n_units), "unit_name": ref["unit_name"], "units_per_cell": float(units_per_cell)},
    prices=_params().__dict__)
download_box(report, f"screen_designs_{screen}_c{cells}_umis{umis:.0f}")
