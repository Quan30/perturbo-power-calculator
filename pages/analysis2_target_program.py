"""Estimate trans power for a gene set: a pathway, a regulon or any list of genes (meeting 2 Dec 2026)."""

from __future__ import annotations

from io import StringIO
import os
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from utils_analysis.analysis2 import (
    available_builtin_tfs,
    baseline_expression_overview,
    evaluate_target_program,
    fraction_powered_program_vs_cells,
    fraction_powered_program_vs_depth,
    match_target_genes,
    observed_recovery,
    parse_target_gene_table,
    parse_target_gene_text,
    select_builtin_target_program,
    summarize_target_program,
    summarize_power_by_expression_bins,
)
from utils_analysis.collectri import collectri_tfs, collectri_targets
from utils_analysis.reference_data import (
    counts_to_depth_multiplier,
    load_gene_reference,
    reference_depth_from_gene_reference,
)
from utils_analysis.engines import SIMULATION_LABELS
from services.baseline_catalog import (
    baseline_catalog_signature,
    discover_baselines,
    order_baseline_choices,
    source_signature,
)
from services.dataset_labels import dataset_label
from services.interface import (
    method_text, select_simulation_reference, show_analysis_support, show_baseline_summary, show_engine_caption, show_method_status,
    show_navigation,
)
from services.file_selection import choose_file, file_label
from services import charts
from services import design as shared_design
from services.report import Report, download_box
from utils_analysis import fig6
from services.dataset_labels import cells_label
from utils_analysis.engines import DEFAULT_TRANS_EFFECT, DEPTH_CHOICES, EFFECT_CHOICES, EXAMPLE, default_effect_percent
from utils_analysis.settings import env  # noqa: E402

EXAMPLE_TF = EXAMPLE["trans"]["tf"]   # GATA1, the worked example of Figure 5 (configs/figure5.json)


st.set_page_config(page_title="Estimate trans power for a perturbation on a gene set", layout="wide")

_APP_ROOT = Path(__file__).resolve().parent.parent
_DATASETS = {
    "Replogle": env("REPLOGLE_BASELINE",
        str(_APP_ROOT / "baselines" / "replogle_gwps_rc13"),
    ),
    # Labelled comparison only (completion plan C4): the main A2 vignette uses GWPS.
    "Replogle K562 essential": env("K562_ESSENTIAL_BASELINE",
        str(_APP_ROOT / "baselines" / "replogle_k562_essential_rc13"),
    ),
    "Gasperini": env("GASPERINI_BASELINE",
        str(_APP_ROOT / "baselines" / "gasperini_atscale_rc13"),
    ),
}

_COLLECTRI_PATH = _APP_ROOT / "data" / "collectri_programs.tsv"
_X952_PATH = _APP_ROOT / "artifacts" / "gasperini_rc13_x952_effects.csv.gz"     # the GATA1 enhancer's two guide groups
_COVERAGE_PATH = _APP_ROOT / "artifacts" / "gasperini_element_coverage.csv"
# perturbations of the Gasperini screen whose screen-wide calls are bundled (observed calls and the gene-set test)
GASPERINI_PERTURBATIONS = {"GATA1 enhancer (chrX.952, two guide groups)": ("chrX.952_top_two", "chrX.952_second_two")}
NEGATIVE_CONTROL_DEFAULT = "MYOD1"     # a muscle TF not expressed in K562 (Figure 5i)


@st.cache_data(show_spinner="Running the gene-set test on the real calls and simulating screens…")
def _set_test(_matched: pd.DataFrame, _engine, _programs: pd.DataFrame, _reference: pd.DataFrame, key: tuple, set_name: str,
              set_ids: tuple | None, groups: tuple, original: tuple, floor: float, shares: tuple, negative: str,
              target: float) -> dict:
    """The matched-set gene-set test of Figure 5i (utils_analysis.gene_set_test.matched_set_test, the same function and
    settings as the figure: configs/figure5.json) for the perturbation's guide groups, at the original design. ``key``
    identifies the fit, the gene-set source and the engine (cache key)."""
    from utils_analysis import gene_set_test as gst
    from utils_analysis.figure5_example import set_test_lfcs
    effects = _enhancer_effects(str(_X952_PATH), source_signature(_X952_PATH))
    t = EXAMPLE["trans"]["set_test"]
    return gst.matched_set_test(effects, set_name, _matched, _programs, _reference, groups, original, _engine, floor=floor,
                                lfcs=set_test_lfcs(EXAMPLE), shares=shares, n_sim=int(t["n_sim"]), seed=int(t["seed"]),
                                target_power=target, n_matched=int(t.get("n_matched", gst.N_MATCHED)),
                                min_set=int(t.get("min_set", 10)), negative_set=negative, set_ids=set_ids)


@st.cache_data(show_spinner=False)
def _enhancer_effects(path: str, signature: tuple) -> pd.DataFrame:
    return pd.read_csv(path, dtype={"element": str, "gene": str})


@st.cache_data(show_spinner=False)
def _element_cells(path: str, signature: tuple, elements: tuple) -> float:
    cov = pd.read_csv(path).set_index("element")
    return float(cov.loc[list(elements), "cells_per_guide_mean"].mean())

_BUNDLED_K562_PROGRAMS = _APP_ROOT / "data" / "K562_M2Kb_replogle_programs.parquet"
_REPO_K562_PROGRAMS = (
    _APP_ROOT.parent
    / "benchmarks"
    / "replogle"
    / "resources"
    / "k562_m2kb"
    / "chip_seq_regulons"
    / "data"
    / "regulons"
    / "K562_M2Kb_replogle_programs.parquet"
)
_DEFAULT_K562_PROGRAMS = (
    _BUNDLED_K562_PROGRAMS if _BUNDLED_K562_PROGRAMS.exists() else _REPO_K562_PROGRAMS
)
_K562_PROGRAMS_PATH = env("K562_M2KB_PROGRAMS",
    str(_DEFAULT_K562_PROGRAMS),
)

@st.cache_data(show_spinner=False)
def _load_gene_reference(path: str, signature: tuple) -> pd.DataFrame:
    return load_gene_reference(path)


@st.cache_data(show_spinner=False)
def _load_builtin_programs(path: str, signature: tuple) -> pd.DataFrame:
    frame = pd.read_parquet(path)
    # Validate the schema immediately so a stale artifact fails clearly.
    available_builtin_tfs(frame)
    return frame


@st.cache_data(show_spinner=False)
def _load_collectri(path: str, signature: tuple) -> pd.DataFrame:
    return pd.read_csv(path, sep="\t")


@st.cache_data(show_spinner=False)
def _discover_baselines_cached(root: str, signature: tuple) -> list[Path]:
    return discover_baselines(Path(root))


report = Report("gene_set_power", "Estimate trans power for a perturbation on a gene set")


def _show(fig, name: str | None = None) -> None:
    st.plotly_chart(fig, width="stretch", config=charts.PLOT_CONFIG)
    report.figure(fig, name)


@st.cache_data(show_spinner=False)
def _load_fig6(directory: str, signature: tuple) -> dict:
    return fig6.load(directory)


REGULON_METRIC_NOUN = {"mean_power": "mean power of the targets", "median_power": "median power of the targets",
                       "fraction_at_80pct": "share of targets with ≥ 80 % power"}


def _regulon_data() -> dict | None:
    folder = _APP_ROOT / "artifacts"
    return _load_fig6(str(folder), fig6.signature(folder)) if fig6.available(folder) else None


SCREEN_OF_DATASET = {"Replogle": "gwps", "Replogle K562 essential": "k562_essential"}


def _tf_in_simulations(data: dict, highlight: str, *, dataset: str, lfc: float, cells: int, n_annotated: int | None) -> tuple[str, str]:
    """The selected TF in the regulon simulations (Figure 6h-i): effect x coverage, real screens, per-target power.

    The screen follows the sidebar Dataset (a Replogle screen); the tile matching the sidebar effect and cells is
    outlined; the real screen's cells for this TF are marked with a triangle, as in the paper.
    """
    st.markdown(f"### {highlight} in the regulon simulations and the real screens")
    st.caption("PerTurbo simulations of the real Replogle screen in which every CollecTRI target of the TF carries the "
               "same effect (50 simulated screens per column; hits at 10 % FDR within the regulon; targets with at least "
               "0.1 UMIs per cell). The red outline marks the effect and cells per guide chosen in the sidebar.")
    screens = list(fig6.REGULON_SCREENS)
    c1, c2 = st.columns(2)
    if dataset in SCREEN_OF_DATASET:
        screen = SCREEN_OF_DATASET[dataset]
        c1.markdown(f"Screen: **{fig6.REGULON_SCREENS[screen]}** (the *Fitted screen* in the sidebar)")
    else:                                   # Gasperini or your own fit: choose which Replogle simulation to show
        screen = c1.radio("Screen", screens, index=screens.index("k562_essential"), format_func=fig6.REGULON_SCREENS.get,
                          horizontal=True, key="a2_reg_screen")
    metrics = list(fig6.REGULON_METRICS)
    metric = c2.radio("Tile", metrics, index=metrics.index("mean_power"), format_func=fig6.REGULON_METRICS.get,
                      horizontal=True, key="a2_reg_metric")
    effect_table = fig6.effect_size_table(data.get("regulon_effects", pd.DataFrame()), screen, highlight, metric)
    if len(effect_table):
        effect_table = effect_table.iloc[::-1]          # as in the paper: -1 at the top, +1 at the bottom
        lfcs = [float(i.split()[1]) for i in effect_table.index]
        row = effect_table.index[int(np.argmin(np.abs(np.asarray(lfcs) - lfc)))]
        observed_here = fig6.observed_recovery(data.get("regulon_observed", pd.DataFrame()), highlight)
        observed_here = observed_here.loc[observed_here["screen"].eq(screen)] if len(observed_here) else observed_here
        real_cells = int(observed_here["cells"].iloc[0]) if len(observed_here) else None
        eligible = effect_table.attrs["n_targets"]
        st.markdown(f"**{highlight}: how strong must the effect be?** {fig6.REGULON_METRICS[metric]} (%) · "
                    f"{eligible} of {n_annotated} targets eligible" if n_annotated else
                    f"**{highlight}: how strong must the effect be?** {fig6.REGULON_METRICS[metric]} (%) · {eligible} targets")
        _show(charts.regulon_heatmap_chart(effect_table, metric_label=fig6.REGULON_METRICS[metric].lower(), row_height=34,
                                            left_margin=240, plain_numbers=True,
                                            mark_cells=real_cells, mark_label=f"{real_cells} observed cells" if real_cells else "",
                                            selected=(row, cells)))
        st.caption(
            f"As in the Figure 5 supplement (panel d), for any transcription factor: every {highlight} target changed by the effect on the left "
            "(natural-log fold change of the target, not of the TF; negative = lower expression), at each number of cells "
            "per guide; numbers are percent. ▼ marks the cells the real screen had for this TF. Effects of ±0.1 are rarely "
            "detected at these cell numbers; ±0.5 or more are found almost always.")
    else:
        st.caption(f"{highlight} is not among the simulated regulons (at least 50 eligible targets); use the calculation above.")
    observed = fig6.observed_recovery(data.get("regulon_observed", pd.DataFrame()), highlight)
    st.markdown(f"**{highlight} in the real screens** (targets called at q < 0.1 / eligible targets)")
    if observed.empty:
        st.caption(f"{highlight} was not perturbed in either Replogle screen, so there is no observed recovery to compare.")
    else:
        cols = st.columns(len(fig6.REGULON_SCREENS))
        for col, (key, label) in zip(cols, fig6.REGULON_SCREENS.items()):
            hit = observed.loc[observed["screen"].eq(key)]
            if hit.empty:
                col.metric(label, "not perturbed")
            else:
                r = hit.iloc[0]
                col.metric(label, f"{int(r['n_called'])} / {int(r['n_eligible'])}",
                           help=f"Construct {r['element']}, {int(r['cells'])} cells.")
                col.caption(f"{int(r['cells'])} cells carried the {highlight} perturbation"
                            + ".")
        st.caption("Observed calls stay fixed when you change the simulated design: they come from the real experiment, "
                   "whose knockdown strength and biology also shape them. Compare them with the heatmap at the observed "
                   "number of cells.")
    targets = fig6.regulon_targets(data["regulon_pairs"], screen, highlight)
    if len(targets):
        called = data.get("regulon_observed_targets", pd.DataFrame())
        if len(called):
            elem = observed.loc[observed["screen"].eq(screen), "element"]
            mask = called["screen"].eq(screen) & called["regulon"].eq(highlight) & called["element"].isin(elem)
            targets = targets.assign(**{"Called in the real screen": targets.index.map(
                called.loc[mask].set_index("target")["called"].map({True: "yes", False: "no"})).fillna("—")})
        with st.expander(f"{highlight}: simulated power for each target ({len(targets)} targets)", expanded=False):
            power_cols = [c for c in targets.columns if c != "Called in the real screen"]
            st.dataframe(targets.style.format("{:.0%}", subset=power_cols), width="stretch", height=min(500, 80 + 35 * len(targets)))
            st.download_button(f"Download {highlight} per-target power (CSV)", targets.to_csv().encode("utf-8"),
                               file_name=f"regulon_{highlight}_{screen}_per_target_power.csv", mime="text/csv")
    return screen, metric


def _regulon_browser(data: dict, highlight: str, screen: str, metric: str) -> None:
    """All simulated regulons at once (Figure 6 / S4 overview), for browsing other programs."""
    st.header("Regulon overview")
    st.caption(
        f"If a transcription factor is knocked down and all of its known target genes (its CollecTRI regulon) drop by "
        f"{int(fig6.regulon_overview_rows(data, screen)['effect_percent'].iloc[0])} %, how many of those targets would a screen detect? "
        "Each row is one regulon; each column is a number of "
        "cells per guide (PerTurbo simulations of the real screen, 50 simulated screens per column, hits at 10 % FDR "
        "within each regulon; regulons with at least 50 targets of at least 0.1 UMIs per cell). Screen and tile follow "
        "the choice above.")
    table = fig6.regulon_table(fig6.regulon_overview_rows(data, screen), screen, metric)
    with st.container(height=560):
        _show(charts.regulon_heatmap_chart(table, metric_label=fig6.REGULON_METRICS[metric].lower(), highlight=highlight,
                                           n_targets=table.attrs.get("n_targets")))
    st.caption(f"{len(table)} regulons, best-detected first (by the value at 200 cells per guide); the number in brackets "
               f"is how many targets each regulon has. The orange outline marks {highlight}; choose another TF in the sidebar.")
    diff = fig6.regulon_comparison(data["regulon"], metric)
    if len(diff):
        gap = 100 * diff["difference"].mean()
        st.markdown(
            f"**Why the two screens give different numbers.** In the genome-wide screen the {REGULON_METRIC_NOUN[metric]} is "
            f"on average **{abs(gap):.1f} percentage points {'lower' if gap < 0 else 'higher'}** than in the essential-gene "
            f"screen ({diff['regulon'].nunique()} regulons in both; per regulon and cell number from "
            f"{100 * diff['difference'].min():+.0f} to {100 * diff['difference'].max():+.0f} points). A likely reason is "
            "sequencing depth: the genome-wide screen has fewer UMIs per cell (about 11,900 vs 14,100 on average).")


def _read_uploaded_targets(uploaded) -> list[str]:
    raw = uploaded.getvalue().decode("utf-8-sig")
    suffix = Path(uploaded.name).suffix.lower()
    if suffix == ".txt":
        return parse_target_gene_text(raw)

    sep = "\t" if suffix == ".tsv" else ","
    try:
        frame = pd.read_csv(StringIO(raw), sep=sep)
    except Exception:
        return parse_target_gene_text(raw)

    preferred = {"target_gene", "gene", "gene_id", "gene_symbol", "target"}
    if any(str(c).lower() in preferred for c in frame.columns):
        return parse_target_gene_table(frame)

    # No recognizable header: preserve the first line as data.
    try:
        no_header = pd.read_csv(StringIO(raw), sep=sep, header=None)
        return parse_target_gene_table(no_header)
    except Exception:
        return parse_target_gene_text(raw)


st.title("Estimate trans power for a perturbation on a gene set")
st.caption("If a perturbation changed every gene of a set (a pathway, a TF's regulon, or your own list), how many of "
           "those genes could the design detect? GATA1's regulon is the worked example; any gene set works.")
top = st.container()          # the results come first; explanations are in "About this analysis" below them
about = st.expander("About this analysis: the target set, the data and the method", expanded=False)
with about:
    st.markdown(
        """
        Choose a gene set: a curated CollecTRI regulon, a precomputed K562 ChIP-seq target program, or your own list
        (for example the genes of a pathway). The app does **not infer a GRN**. It asks whether those genes are sufficiently
        measurable under the chosen design.

        Power is the **empirical probability that PerTurbo's conditional randomization test detects**
        the assumed effect at 10 % FDR, with the Benjamini–Hochberg correction applied **within the
        target set** (as when a perturbation's hits are tested against a known target program). It is
        learned from PerTurbo simulations of the genome-wide Replogle screen in which every target
        of a CollecTRI regulon carries the effect (8 effect sizes, 50–800 cells per target, 0.5–2x depth,
        50 simulated screens each), and interpolated smoothly over baseline expression. Correcting
        across the whole screen instead (millions of tests) needs larger effects or more cells.
        Inputs are limited to the simulated designs.

        **Counts.** *Annotated* targets are those in the program; *represented* targets are found in
        the baseline's gene universe; *eligible* targets also pass the expression filter and lie
        inside the simulated designs, so they have a power estimate. Mean power, median power and
        the fraction of eligible targets at or above the target power are different statistics and
        are shown separately. Annotation sets are candidates, not confirmed targets.

        **Reference expression** is the gene's mean UMIs per cell in the screen at 1x depth, from the
        fitted baseline (mean over the fitted cells of exp(beta_0 + size factor + covariates)).
        """
    )
    st.markdown(method_text())

dataset = show_navigation("Replogle")

# ---- sidebar: the TF and its target set (drives every result on the page) ----------------------------
builtin_path = Path(_K562_PROGRAMS_PATH)
builtin_available = dataset == "Replogle" and builtin_path.exists()
source_options = ["Custom gene list"]
if builtin_available:
    source_options.insert(0, "K562 built-in TF program")
if _COLLECTRI_PATH.exists():
    source_options.insert(0, "CollecTRI curated regulon")      # the regulons simulated for Figure 6 come first
regulon_data = _regulon_data()
_simulated = set(regulon_data["regulon"]["regulon"].astype(str)) if regulon_data is not None else set()
_observed_tfs = {}
if regulon_data is not None and len(regulon_data.get("regulon_observed", pd.DataFrame())):
    for scr, reg in regulon_data["regulon_observed"][["screen", "regulon"]].astype(str).itertuples(index=False):
        _observed_tfs.setdefault(reg, set()).add(scr)


def _tf_label(tf: str) -> str:
    tags = (["simulated"] if tf in _simulated else []) + (["observed"] if tf in _observed_tfs else [])
    return f"{tf}  ({' · '.join(tags)})" if tags else tf
st.sidebar.header("Gene set")
program_source = st.sidebar.radio("Gene set source", source_options, format_func=lambda o: {
                                      "CollecTRI curated regulon": "A TF's regulon (CollecTRI)",
                                      "K562 built-in TF program": "A TF's ChIP-seq targets (K562)",
                                      "Custom gene list": "My own gene list (e.g. a pathway)"}.get(o, o),
                                  help="A bundled regulon, or any list of genes you expect to change together.")
min_support = 1
if program_source == "CollecTRI curated regulon":
    programs = _load_collectri(str(_COLLECTRI_PATH), source_signature(_COLLECTRI_PATH))
    tfs = collectri_tfs(programs)
    if _simulated and st.sidebar.checkbox(f"Only the {len(_simulated)} TFs with regulon simulations", key="a2_only_simulated",
                                          help="These TFs have the effect-size heatmap and the regulon overview; "
                                               "'observed' marks TFs that were perturbed in a Replogle screen."):
        tfs = [tf for tf in tfs if tf in _simulated]
    perturbation = st.sidebar.selectbox(
        "CollecTRI transcription factor / complex", tfs, index=tfs.index(EXAMPLE_TF) if EXAMPLE_TF in tfs else 0, key="a2_collectri_tf",
        format_func=_tf_label,
        help=f"Type to search. GATA1 is the paper's example. 'simulated' = one of the {len(_simulated)} TFs with regulon "
             "simulations; 'observed' = perturbed in a Replogle screen, so observed hits can be shown.")
elif program_source == "K562 built-in TF program":
    try:
        builtin_programs = _load_builtin_programs(str(builtin_path), source_signature(builtin_path))
    except Exception as exc:
        st.error(f"Could not load the K562 TF-program resource: {exc}")
        st.stop()
    tfs = available_builtin_tfs(builtin_programs)
    if not tfs:
        st.error("The K562 TF-program resource contains no TF programs.")
        st.stop()
    perturbation = st.sidebar.selectbox(
        "K562 transcription factor", options=tfs, index=tfs.index(EXAMPLE_TF) if EXAMPLE_TF in tfs else 0, key="a2_builtin_tf",
        format_func=_tf_label,
        help="Type to search. Only TF perturbations present in both the K562 ReMap regulon and the Replogle dataset.")
    min_support = st.sidebar.number_input(
        "Minimum supporting ChIP peaks", min_value=1, value=1, step=1,
        help="1 keeps the original M2Kb program. Higher counts apply a stricter support filter; peak count is not a calibrated probability of regulation.")
else:
    perturbation = st.sidebar.text_input(
        "Name of the gene set", value="my gene set",
        help="Labels the results; paste or upload the genes on the page.")

active_dataset = dataset          # chosen under Dataset in the sidebar (shared by every page)
with st.popover('Change baseline file'):
    with st.expander("Advanced: baseline folder"):
        data_folder = Path(st.text_input("Server baseline folder", value=env("DATA_ROOT", str(_APP_ROOT / "baselines")), help="Folder containing fitted baseline parameter files.")).expanduser()
    found_baselines = _discover_baselines_cached(
        str(data_folder), baseline_catalog_signature(data_folder)
    )
    initial_path = st.session_state.get("gpu_baseline_path") if dataset == active_dataset else None
    default_path = _DATASETS.get(dataset, "")
    default_choice = Path(default_path) if default_path and Path(default_path).exists() else None
    choices = order_baseline_choices(
        preferred=Path(initial_path) if initial_path else default_choice,
        discovered=found_baselines,
        default=default_choice,
    )
    if choices:
        baseline_path = str(st.selectbox("Baseline file in folder", choices, key=f"program_file_{dataset}", format_func=file_label, help="The baseline parameter file used for this calculation."))
    else:
        st.info("No baseline found in this folder. Use Data Setup to fit/upload data or select another folder.")
        baseline_path = default_path
    baseline_path = choose_file("Baseline parameters", baseline_path, {".npz", ".h5mu"}, _APP_ROOT / "baselines" / "uploads", key=f"program_baseline_{dataset}", accept_bundle=True)

if not Path(baseline_path).exists():
    st.warning(
        f"Baseline parameters were not found at `{baseline_path}`. Choose a server folder or use Data Setup."
    )
    st.stop()

try:
    gene_reference = _load_gene_reference(baseline_path, source_signature(Path(baseline_path)))
    reference_depth = reference_depth_from_gene_reference(gene_reference)
except Exception as exc:
    st.error(f"Could not load baseline gene parameters: {exc}")
    st.stop()

show_baseline_summary(baseline_path, dataset, n_genes=len(gene_reference))
if dataset == 'Custom':
    show_analysis_support(dataset)
with st.expander('Inspect baseline expression distribution'):
    overview = baseline_expression_overview(gene_reference)
    intro_a, intro_b, intro_c = st.columns(3)
    intro_a.metric("Genes in baseline", f"{overview['n_genes']:,}")
    intro_b.metric("Genes with positive expression", f"{overview['n_expressed']:,}")
    intro_c.metric("Median reference expression", f"{overview['median_expression']:.2f} counts/cell")
    expression = pd.to_numeric(gene_reference["reference_expression"], errors="coerce")
    expression = expression[np.isfinite(expression) & (expression > 0)]
    if len(expression):
        _show(charts.expression_histogram_chart(expression))
    st.caption("Distribution of expected gene counts in the selected baseline. Genes farther left have lower expression and generally require more cells or sequencing depth to detect an effect.")

family, engine = select_simulation_reference(Path(baseline_path).name + " " + str(dataset), "replogle", key="a2_engine")
support = engine.support
default_effect = default_effect_percent(family)
cells_name = cells_label(family)  # "Cells per target" (Replogle-like) or "Cells per guide" (Gasperini-like)
cells_lc = cells_name.lower()
_cells_lo, _cells_hi = int(np.ceil(support["cells"][0])), int(np.floor(support["cells"][1]))
# the original design: the real screen; for a perturbed TF, the cells its perturbation had in that screen
OBSERVED_SCREEN = {"Replogle": "gwps", "Replogle K562 essential": "k562_essential"}
tf_original = None
enhancer_groups = None
if dataset == "Gasperini" and _X952_PATH.is_file() and _COVERAGE_PATH.is_file():
    _options = ["none: the screen's average guide"] + list(GASPERINI_PERTURBATIONS)
    _choice = st.sidebar.selectbox(
        "Perturbation in the screen", _options, index=1 if perturbation == "GATA1" else 0, key="a2_gasperini_perturbation",
        help="The perturbation whose effect on the gene set you ask about. Its own coverage is the original design, and "
             "its calls in the real screen are shown next to the prediction and used by the gene-set test.")
    if _choice in GASPERINI_PERTURBATIONS:
        enhancer_groups = GASPERINI_PERTURBATIONS[_choice]
        tf_original = {"cells": _element_cells(str(_COVERAGE_PATH), source_signature(_COVERAGE_PATH), enhancer_groups),
                       "depth": 1.0, "label": f"{_choice.split(' (')[0]} in the real screen (mean of its guide groups)"}
if regulon_data is not None and dataset in OBSERVED_SCREEN:
    _obs = fig6.observed_recovery(regulon_data.get("regulon_observed", pd.DataFrame()), perturbation)
    _obs = _obs.loc[_obs["screen"].eq(OBSERVED_SCREEN[dataset])] if len(_obs) else _obs
    if len(_obs):
        tf_original = {"cells": float(_obs["cells"].iloc[0]), "depth": 1.0, "label": f"{perturbation} in the real screen"}
st.sidebar.header("Design")
design = shared_design.design_controls(
    "a2", dataset, cells_name=cells_name, cells_range=(_cells_lo, _cells_hi), depth_options=DEPTH_CHOICES,
    umis_at_1x=float(reference_depth), original_override=tf_original, element=True,
    original_note=(("The mean cells per guide of the perturbation's guide groups in the real screen; the recommended "
                    "design applies the screen-wide recommended change to it." if enhancer_groups else
                    f"The cells that carried the {perturbation} perturbation in the real screen.") if tf_original else ""))
cells_per_guide = int(design.cells)
expected_counts_per_cell = float(reference_depth * design.depth)
st.sidebar.header("Assumed effect and power")
effect_percent, direction = shared_design.assumed_effect("a2", EFFECT_CHOICES, DEFAULT_TRANS_EFFECT, kind="trans")
target_power_percent = shared_design.target_power("a2", help="A gene meets the target when its chance of being detected is at least this high.")
st.sidebar.caption(f"The effect is the change in each gene of the set, not the knockdown of the perturbed gene. Depth is UMIs "
                   f"per cell, not sequencing reads.")
depth_multiplier = counts_to_depth_multiplier(expected_counts_per_cell, reference_depth)
min_reference_expression = st.sidebar.number_input(
    "Minimum expression (mean UMI/cell)", min_value=0.0, value=0.1, step=0.05, format="%.3f",
    help="Genes whose reference expression (mean UMIs/cell at 1x depth) is below this are excluded after identifier matching. Default 0.1."
)
show_engine_caption(engine, effect_percent, cells_per_guide, depth_multiplier)

about.markdown("**The target set**")

if dataset == "Replogle" and not builtin_available:
    about.warning(
        "The precomputed K562 TF-program resource was not found, so only custom target lists are available. "
        "Set `PERTURBO_CALC_K562_M2KB_PROGRAMS` to `K562_M2Kb_replogle_programs.parquet` to enable built-in programs."
    )


program_metadata = None
if program_source == "CollecTRI curated regulon":
    targets = collectri_targets(programs, perturbation)
    about.caption(
        "Human CollecTRI from OmniPath, downloaded 28 October 2026. Unique target symbols; "
        "self-targets excluded; complexes retained as named regulons. "
        "Evidence and regulatory signs are not filtered. "
        "These curated interactions may be active in different cellular contexts."
    )
    about.caption(
        "Power uses the selected baseline and assumed change. It does not establish that this "
        "TF is expressed, was perturbed, or regulates every listed target in this dataset."
    )
    about.download_button(
        "Download selected regulon (CSV)",
        pd.DataFrame({"tf": perturbation, "target_gene": targets}).to_csv(index=False).encode("utf-8"),
        file_name=f"collectri_{perturbation}_targets.csv", mime="text/csv",
    )
elif program_source == "K562 built-in TF program":
    selected_program = select_builtin_target_program(
        builtin_programs, tf=perturbation, min_supporting_peaks=min_support
    )
    full_program = select_builtin_target_program(
        builtin_programs, tf=perturbation, min_supporting_peaks=1
    )
    about.markdown("Peak support before filtering (horizontal: supporting peaks; vertical: target genes)")
    about.bar_chart(full_program['n_supporting_peaks'].value_counts().sort_index().rename('Number of targets'))
    targets = selected_program["ensembl_gene_id"].astype(str).tolist()
    program_metadata = selected_program[["ensembl_gene_id", "n_supporting_peaks"]].copy()

    c1, c2, c3 = about.columns(3)
    c1.metric("M2Kb targets", f"{len(full_program):,}")
    c2.metric("Targets used", f"{len(selected_program):,}")
    c3.metric("Minimum peak support", min_support)
    about.caption(
        "K562-specific program precomputed from ReMap2022 ChIP-seq peaks and K562 ENCODE RNA-seq; "
        "targets are restricted to genes measurable in the Replogle baseline."
    )
else:
    custom_source = top.radio(
        "Provide target set", ["Paste gene list", "Upload CSV/TSV/TXT"], horizontal=True,
        help="Choose how to supply the target-gene identifiers."
    )
    if custom_source == "Paste gene list":
        text = top.text_area(
            "Gene symbols or Ensembl IDs",
            value="",
            height=150,
            placeholder="GATA2\nMYC\nENSG00000102145",
            help="Separate identifiers with new lines, commas, spaces, or semicolons.",
        )
        targets = parse_target_gene_text(text)
    else:
        uploaded = top.file_uploader("Target-gene file", type=["csv", "tsv", "txt"], help="Upload gene symbols or Ensembl IDs in a text or tabular file.")
        targets = _read_uploaded_targets(uploaded) if uploaded is not None else []

if not targets:
    top.info("Paste or upload the target genes above to see their power.")
    st.stop()

match = match_target_genes(targets, gene_reference)
if program_metadata is not None and not match.matched.empty:
    support_map = dict(
        zip(
            program_metadata["ensembl_gene_id"].astype(str),
            program_metadata["n_supporting_peaks"].astype(int),
        )
    )
    match.matched["n_supporting_peaks"] = (
        match.matched["gene_id"].astype(str).map(support_map).astype("Int64")
    )
if match.matched.empty:
    st.error("None of the supplied genes matched the selected baseline dataset.")
    if match.unmatched:
        st.write("Unmatched:", ", ".join(match.unmatched[:50]))
    if match.ambiguous:
        st.write("Ambiguous symbols:", ", ".join(match.ambiguous[:50]))
    st.stop()

target_power = target_power_percent / 100.0
result = evaluate_target_program(
    match.matched,
    effect_percent=float(effect_percent),
    cells_per_guide=int(cells_per_guide),
    depth_multiplier=float(depth_multiplier),
    target_power=target_power,
    min_reference_expression=float(min_reference_expression),
    direction=direction,
    model=engine,
)
summary = summarize_target_program(
    result,
    target_power,
    n_requested=len(targets),
    n_matched_before_filter=len(match.matched),
    n_unmatched=len(match.unmatched),
    n_ambiguous=len(match.ambiguous),
)

def _pct(value):
    return "—" if not np.isfinite(value) else f"{value * 100:.1f}%"


with top:
    st.header(f"{perturbation}: {summary['n_powered']} of {summary['n_eligible']} eligible genes meet the "
              f"{target_power_percent} % power target")
    st.caption(f"**Design:** {cells_per_guide:,} {cells_lc} and {expected_counts_per_cell:,.0f} UMIs per cell ({design.label}); "
               f"**assumed effect:** every gene of the set changes by {effect_percent} % ({direction}). This is the change in "
               "the genes, not the knockdown of the perturbed gene itself: how strongly a knockdown moves its targets is a "
               "separate assumption. Power is per gene; it is not the power of a test on the set as a whole.")
    program_label = perturbation or "unnamed perturbation"
    if program_source == "K562 built-in TF program":
        program_label += f" · K562 M2Kb · support ≥{min_support}"
    if program_source == "CollecTRI curated regulon":
        program_label += " · CollecTRI"
    st.caption(f"Target set: {program_label} · {dataset_label(dataset)}. The fraction meeting the target answers: if every "
               "target changed this much, how many could the screen detect? It is not the fraction that will respond.")
    # ---- predicted next to observed (real screen, anchored to the experiment) ---------------------------------
    if regulon_data is not None and dataset in OBSERVED_SCREEN:
        obs_screen = OBSERVED_SCREEN[dataset]
        obs_rows = fig6.observed_recovery(regulon_data.get("regulon_observed", pd.DataFrame()), perturbation)
        obs_rows = obs_rows.loc[obs_rows["screen"].eq(obs_screen)] if len(obs_rows) else obs_rows
        st.markdown(f"**Predicted and observed in the {fig6.REGULON_SCREENS[obs_screen].lower()}**")
        if obs_rows.empty:
            st.caption(f"{perturbation} was not perturbed in this screen, so there are no observed calls to put next to the prediction.")
        else:
            r = obs_rows.iloc[0]
            called_table = regulon_data.get("regulon_observed_targets", pd.DataFrame())
            called = set(called_table.loc[called_table["screen"].eq(obs_screen) & called_table["element"].eq(r["element"])
                                          & called_table["called"].astype(bool), "target"].astype(str))
            powered = set(result.loc[result["powered"], "gene_symbol"].astype(str))
            eligible_here = set(result["gene_symbol"].astype(str))
            both = powered & called
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Eligible targets", summary["n_eligible"], help="In the fit, above the expression floor, inside the simulated designs.")
            c2.metric(f"Predicted to meet {target_power_percent} %", summary["n_powered"], help="At the design in the sidebar.")
            c3.metric("Called in the real screen", f"{int(r['n_called'])} / {int(r['n_eligible'])}",
                      help=f"q < 0.1 (BH over every tested pair of the screen), construct {r['element']}, {int(r['cells'])} cells; "
                           "denominator = the targets eligible in the regulon simulations.")
            c4.metric("Both predicted and called", len(both), help=", ".join(sorted(both)) or "none")
            st.caption(
                f"The real screen had {int(r['cells'])} cells with the {perturbation} perturbation. Observed calls stay fixed when "
                "you move the design sliders; they depend on the real knockdown strength and biology as well as on power. "
                f"{len(called - eligible_here)} called targets are not eligible here (expression floor or identifier)."
                " A target with high predicted power can still be missed, and a low-power target can be called: power is a "
                "probability under the stated assumptions.")
    elif dataset in ("Gasperini", "Custom"):
        st.caption("Observed calls for TF perturbations come from the Replogle screens; choose one under *Fitted screen* to see "
                   "them next to the prediction, or add your own below.")
    st.markdown("**Targets**")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Annotated", summary["n_annotated"], help="Unique targets in the program.")
    m2.metric("Represented", summary["n_represented"], help="Annotated targets found in the baseline's gene universe.")
    m3.metric("Eligible", summary["n_eligible"],
              help="Represented targets that pass the expression filter and lie inside the simulated designs (have a power estimate).")
    m4.metric("Powered", summary["n_powered"], help=f"Eligible targets with predicted power ≥ {target_power_percent}%.")
    st.markdown(f"**Predicted power over the {summary['n_eligible']} eligible targets** (simulated; same assumed effect for every target)")
    p1, p2, p3 = st.columns(3)
    p1.metric(f"Fraction ≥ {target_power_percent}% power", _pct(summary["fraction_powered"]))
    p2.metric("Median per-target power", _pct(summary["median_power"]))
    p3.metric("Mean per-target power", _pct(summary["mean_power"]))
    not_eligible = []
    if summary["n_unmatched"] or summary["n_ambiguous"]:
        not_eligible.append(f"{summary['n_unmatched']} unmatched and {summary['n_ambiguous']} ambiguous identifiers")
    if summary["n_represented"] - summary["n_after_expression_filter"]:
        not_eligible.append(f"{summary['n_represented'] - summary['n_after_expression_filter']} below {min_reference_expression:g} UMIs/cell")
    if summary["n_not_estimated"]:
        not_eligible.append(f"{summary['n_not_estimated']} with expression outside the simulated range (no estimate)")
    st.caption(
        "Not eligible: " + ("; ".join(not_eligible) if not_eligible else "none") + ". "
        f"Simulation reference: {SIMULATION_LABELS[family]}; {cells_per_guide:,} {cells_lc}; "
        f"{expected_counts_per_cell:,.0f} counts/cell."
    )

    # ---- per-gene power with expression, and the original vs the recommended design (D09, D10) -------------------
    g_left, g_right = st.columns([3, 2], gap="large")
    with g_left:
        st.markdown("**Power of each gene in the set** (this design; one point per gene)")
        _show(charts.expression_scatter_chart(result, target_power, None, float(min_reference_expression)),
              "Power of each gene in the set vs its expression")
        st.caption(f"Each point is one eligible gene of the set at its expression in the screen (mean UMIs per cell); the "
                   f"dashed line is the {target_power_percent} % target, the dotted line the minimum expression. Lowly "
                   "expressed genes are the hardest to detect. Hover for the gene name.")
    with g_right:
        st.markdown("**Original vs recommended design**")
        rows, design_results = [], {}
        for name, d in (("Original", design.original), ("Recommended", design.recommended), ("This page", None)):
            if name == "This page":
                c, dep = cells_per_guide, design.depth
            elif d:
                c, dep = int(np.clip(round(float(d["cells"])), _cells_lo, _cells_hi)), float(min(DEPTH_CHOICES, key=lambda x: abs(np.log(x / float(d["depth"])))))
            else:
                continue
            r_ = evaluate_target_program(match.matched, effect_percent=float(effect_percent), cells_per_guide=c,
                                         depth_multiplier=dep, target_power=target_power,
                                         min_reference_expression=float(min_reference_expression), direction=direction, model=engine)
            design_results[name] = (r_, c, dep)
            sm = summarize_target_program(r_, target_power, n_requested=len(targets), n_matched_before_filter=len(match.matched),
                                          n_unmatched=len(match.unmatched), n_ambiguous=len(match.ambiguous))
            rows.append({"Design": name, cells_name: f"{c:,}", "UMIs per cell": f"{dep * reference_depth:,.0f}",
                         f"Genes ≥ {target_power_percent} %": f"{sm['n_powered']} of {sm['n_eligible']}",
                         "Mean power": _pct(sm["mean_power"])})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        report.table(pd.DataFrame(rows), "Original vs recommended design for this gene set")
        st.caption("Predicted for the same gene set and assumed effect. *Original* = the real screen"
                   + (f" ({perturbation}'s own cells)" if tf_original else "") + "; *Recommended* = the best design within "
                   "budget on *Compare screen designs*; designs outside this model's simulated range are moved to the "
                   f"nearest one ({_cells_lo:,}–{_cells_hi:,} {cells_lc}, 0.5–2× depth). Observed calls (above) do not "
                   "change with the design.")

    # ---- expected vs observed calls, and the gene set as a whole (Figure 5h-i) -----------------------------------
    eligible_ids = tuple(sorted(result.loc[result["power"].notna(), "gene_id"].astype(str)))
    predicted = [(n.lower(), float(v[0]["power"].dropna().sum())) for n, v in design_results.items() if n in ("Original", "Recommended")]
    observed_calls = []
    if enhancer_groups:
        _eff = _enhancer_effects(str(_X952_PATH), source_signature(_X952_PATH))
        for i, g in enumerate(enhancer_groups, 1):
            e = _eff.loc[_eff["element"].eq(g) & _eff["gene"].isin(set(eligible_ids))]
            observed_calls.append((f"guide group {i}", float((e["q_global"] < 0.1).sum())))
    elif regulon_data is not None and dataset in OBSERVED_SCREEN:
        _o = fig6.observed_recovery(regulon_data.get("regulon_observed", pd.DataFrame()), perturbation)
        _o = _o.loc[_o["screen"].eq(OBSERVED_SCREEN[dataset])] if len(_o) else _o
        if len(_o):
            observed_calls.append((f"{perturbation} knockdown", float(_o["n_called"].iloc[0])))
    if predicted and direction == "decrease":
        st.markdown("#### Expected and observed calls")
        calls_fig = charts.expected_observed_calls_chart(predicted, observed_calls, summary["n_eligible"], f"{effect_percent} %")
        _show(calls_fig, "Expected calls (every target changes) and observed calls")
        st.caption("Expected calls: the sum of the per-target powers if every eligible target changes by the assumed effect, "
                   "at the original and recommended designs; the counts of genes reaching the target power are above. "
                   "Observed: targets called (q < 0.1, BH over every test of the screen) for the real perturbation"
                   + (" by each of its guide groups." if enhancer_groups else
                      " (denominator: the targets eligible in the regulon simulations).")
                   + " Predictions and observations are not directly comparable: incomplete or heterogeneous responses of the "
                     "targets and the different testing rules may both contribute.")

    st.markdown("#### The gene set as a whole")
    _ss = EXAMPLE["trans"]["set_test_simple"]
    bg_pct = st.number_input(
        "Assumed proportion of background genes that are DE (%)", min_value=0.1, max_value=50.0,
        value=float(100 * _ss["background_fraction"]), step=0.5, format="%.1f", key="a2_set_background",
        help="The share of all other genes the perturbation is expected to call. The gene set is detected when its own DE "
             "proportion is clearly higher (one-sided Fisher test). In the real Gasperini screen the GATA1-enhancer guide "
             "groups called 1.9 % and 2.6 % of the other genes.")
    _powers = {k.lower(): v[0]["power"].dropna().to_numpy(float) for k, v in design_results.items() if k in ("Original", "Recommended")}
    if _powers:
        from utils_analysis import gene_set_test as _gst
        _shares = np.round(np.arange(float(_ss["share_from"]), float(_ss["share_to"]) + 1e-9, float(_ss["share_step"])), 4)
        simple = _gst.simple_set_curve(_powers, bg_pct / 100, len(gene_reference) - len(match.matched), float(_ss["alpha"]), _shares)
        _show(charts.simple_set_chart(simple, target_power, float(effect_percent)), "Power to detect the gene set as a whole")
        report.table(simple, "Gene-set test (two proportions): power against the share of targets that respond")
        _k, _n = int(simple["critical_calls"].iloc[0]), int(simple["n_set"].iloc[0])
        st.caption(
            f"Is the proportion of the set that is DE clearly higher than the proportion of the background that is DE "
            f"({bg_pct:g} %, assumed; background = the {len(gene_reference) - len(match.matched):,} other genes in the fit)? "
            f"One-sided Fisher test at p < {float(_ss['alpha']):g}: at least {_k} of the {_n} eligible genes must be called. "
            f"A share of the genes respond with the assumed effect and are called with their predicted power (above) at each "
            f"design; the rest at the background proportion. Dotted red: the analytical null, where nothing responds (odds "
            f"ratio 1) and the test passes by chance. It assumes independent calls and is not an empirical calibration; on "
            f"real calls genes respond in groups, so a plain Fisher test flags unrelated sets more often (see the check on "
            f"the real calls below, where available).")

    st.markdown("#### Check on the real calls (matched-set test, original design)")
    if not enhancer_groups or direction != "decrease":
        st.caption("Is the set called more often than the other genes tested for the same perturbation? The test needs "
                   "every tested gene's call for the perturbation; it is available here for the GATA1 enhancer of the "
                   "Gasperini screen (choose it under *Perturbation in the screen*), for decreases.")
    else:
        all_programs = _load_collectri(str(_COLLECTRI_PATH), source_signature(_COLLECTRI_PATH))
        neg_options = [t for t in collectri_tfs(all_programs) if t != perturbation]
        c1, c2 = st.columns(2)
        share_pct = c1.slider("Share of the targets that respond (%)", 5, 100, 10, 5, key="a2_set_share",
                              help="Shown next to all and a third of the targets. Which targets respond is random in each "
                                   "simulated screen; the others and every gene outside the set keep the background call "
                                   "rate. Real TFs usually move only part of their annotated targets.")
        neg_tf = c2.selectbox("Negative-control gene set (CollecTRI targets of)", neg_options,
                              index=neg_options.index(NEGATIVE_CONTROL_DEFAULT) if NEGATIVE_CONTROL_DEFAULT in neg_options else 0,
                              key="a2_set_negative", help="A TF not active in these cells: its targets should not change, so "
                                                          "the test should not detect its set on the real calls.")
        _ids = match.matched["gene_id"].astype(str)
        _elig = _ids[(pd.to_numeric(match.matched["reference_expression"], errors="coerce") >= float(min_reference_expression)).to_numpy()]
        _shares = tuple(dict.fromkeys([float(x) for x in EXAMPLE["trans"]["set_test"]["responding"][:2]] + [share_pct / 100]))
        _orig = design_results.get("Original")
        if _orig is None:
            st.info("The gene-set test is shown at the original design, which is not available here.")
        else:
            try:
                res = _set_test(match.matched, engine, all_programs, gene_reference,
                                (str(baseline_path), program_source, family), str(perturbation),
                                None if program_source == "CollecTRI curated regulon" else (tuple(_elig), tuple(_ids)),
                                tuple(enhancer_groups), (int(_orig[1]), float(_orig[2])), float(min_reference_expression),
                                _shares, neg_tf, float(target_power))
            except ValueError as exc:
                res = None
                st.info(f"The gene-set test cannot be run for this set: {exc}")
        if _orig is not None and res is not None:
            curve, real = res["curve"], res["real"]
            mean_curve = curve.loc[curve["guide_group"].eq("mean of the guide groups") & curve["design"].eq("original")]
            n_set = int(mean_curve["n_set"].iloc[0]) if len(mean_curve) else 0
            set_fig = charts.gene_set_test_chart(mean_curve, res["false_positive"], n_set, target_power,
                                                 mark_lfc=float(np.log(1 - effect_percent / 100)))
            _show(set_fig, "Power to detect the gene set as a whole (original design)")
            report.table(curve, "Gene-set test: power against the targets' lnFC (simulated, original design)")
            report.table(real, "Gene-set test on the real screen's calls")
            report.table(res["reference"], "Gene-set test: reference sets on the real calls")
            thr = " and ".join(f"{v:.1f}" for v in res["thresholds"].values())
            st.caption(
                f"Test (matched-set rule; it replaces the χ² of earlier versions, which on real calls detected unrelated "
                f"sets far too often when genes respond together): for one guide group, the set's one-sided Fisher statistic "
                f"(−log10 p; set vs every other tested gene not among its targets; calls at q < 0.1) is compared with "
                f"{res['n_reference']} reference sets on the same guide group's real calls: "
                f"{int(EXAMPLE['trans']['set_test'].get('n_matched', 100))} random sets matched in size and expression, and "
                f"every other CollecTRI regulon with ≥ {int(EXAMPLE['trans']['set_test'].get('min_set', 10))} eligible "
                f"targets. The set is detected when it ranks in the top 5 % (−log10 p above {thr} for the guide groups) and "
                f"its call rate is above the background's ({100 * res['background_rate']:.1f} %, {res['n_background']:,} "
                f"genes). Lines: the share of {int(EXAMPLE['trans']['set_test']['n_sim']):,} simulated screens per guide "
                f"group (mean of the groups) in which the set beats the real threshold, when all, a third or the share "
                f"chosen above of the targets respond (which ones at random) and are called with their predicted power; "
                f"every other gene at the background rate. Genes are independent in the simulation; the dependence is in the "
                f"threshold. Red dotted: false positives on the real guide groups, the {res['n_neg']} regulons of TFs not in "
                f"the fit (not expressed), each judged against its own matched reference: detected in "
                f"{100 * res['false_positive']:.1f} % of cases. The reference exists only on the real screen's calls, so "
                f"power is shown at the original design ({int(_orig[1])} {cells_lc}, {float(_orig[2]):g}x depth) only.")
            shown = real.loc[real["set"].isin([str(perturbation), neg_tf])]
            st.dataframe(shown.assign(set=shown["set"].map({str(perturbation): f"{perturbation} targets",
                                                            neg_tf: f"{neg_tf} targets"}))
                         .rename(columns={"guide_group": "Guide group", "set": "Gene set", "set_called": "Set called",
                                          "set_size": "Set size", "background_called": "Background called",
                                          "background_size": "Background size", "fisher_mlog10p": "Fisher −log10 p",
                                          "reference_sets": "Reference sets", "threshold_mlog10p": "Threshold −log10 p",
                                          "p_matched": "Matched p", "detected": "Detected"})
                         .style.format({"Fisher −log10 p": "{:.1f}", "Threshold −log10 p": "{:.1f}", "Matched p": "{:.4f}"}),
                         hide_index=True, width="stretch")
            st.caption(f"The same test on the real screen's calls, for each guide group: the {perturbation} targets and the "
                       f"{neg_tf} targets (negative control; {neg_tf} is not expressed in K562 when it is not in the fit). "
                       f"Matched p = (1 + reference sets at or above the set) / (1 + reference sets).")

    if program_source == "CollecTRI curated regulon":
        st.caption(
            f"Whole-regulon coverage: {summary['n_powered']} / {summary['n_annotated']} annotated targets "
            f"({100 * summary['n_powered'] / summary['n_annotated']:.1f}%) reach the power target. "
            "This denominator counts unrepresented and ineligible targets as not powered; "
            "the metrics above use eligible targets only."
        )


if match.unmatched or match.ambiguous:
    with st.expander("Identifier matching details", expanded=False):
        if match.unmatched:
            st.markdown(f"**Unmatched ({len(match.unmatched)}):** " + ", ".join(match.unmatched))
        if match.ambiguous:
            st.markdown(
                f"**Ambiguous symbols ({len(match.ambiguous)}):** " + ", ".join(match.ambiguous)
                + "  \nUse stable Ensembl IDs for these genes so the app does not silently choose among duplicate symbols."
            )

if result.empty:
    st.info("All matched genes were removed by the minimum-expression filter.")
    st.stop()

display = result.copy()
display["power_percent"] = 100 * display["power"]
# a gene outside the model's simulated range has no estimate, not "below target" (Luca's 16 Dec review)
display["status"] = np.select([display["power"].isna(), display["powered"].astype(bool)],
                              ["No estimate (outside the simulated range)", "Powered"], "Below target")
display_columns = [
    "gene_symbol", "reference_expression"
]
display_columns += ["power_percent", "status"]
show = display[display_columns].rename(
    columns={
        "query": "Input",
        "gene_symbol": "Gene symbol",
        "gene_id": "Stable gene ID",
        "match_source": "Matched by",
        "reference_expression": "Reference expression",
        "n_supporting_peaks": "Supporting ChIP peaks",
        "power_percent": "Power (%)",
        "status": "Status",
    }
)
if regulon_data is not None:
    _lfc_sidebar = float(np.log(1 - effect_percent / 100) if direction == "decrease" else np.log(1 + effect_percent / 100))
    try:
        _n_annotated = len(collectri_targets(_load_collectri(str(_COLLECTRI_PATH), source_signature(_COLLECTRI_PATH)), perturbation))
    except Exception:  # noqa: BLE001 - a label that is not a CollecTRI TF
        _n_annotated = None
    reg_screen, reg_metric = _tf_in_simulations(regulon_data, perturbation, dataset=dataset, lfc=_lfc_sidebar,
                                                cells=int(cells_per_guide), n_annotated=_n_annotated or None)

st.markdown("### How the design changes coverage of the set")
left, right = st.columns(2, gap="large")
cell_grid = np.unique(np.round(np.geomspace(support["cells"][0], support["cells"][1], 12)).astype(int))
cells_curve = fraction_powered_program_vs_cells(
    match.matched,
    float(effect_percent),
    cell_grid,
    float(depth_multiplier),
    target_power,
    float(min_reference_expression),
    direction,
    engine,
)
with left:
    _show(charts.curve_chart(
        cells_curve, "cells_per_guide", cells_name,
        ylabel=f"Target genes reaching ≥{target_power * 100:.0f}% power", unit=cells_lc,
        log_x=True, current_x=cells_per_guide, noun="target genes",
    ))
    st.caption(f"Fraction of target genes meeting the power target as {cells_lc} change; sequencing depth is held at {expected_counts_per_cell:,.0f} expected counts per cell.")

depth_grid = np.unique(np.round(np.geomspace(support["depth"][0], support["depth"][1], 9), 2))
depth_curve = fraction_powered_program_vs_depth(
    match.matched,
    float(effect_percent),
    int(cells_per_guide),
    depth_grid,
    target_power,
    float(min_reference_expression),
    direction,
    engine,
)
with right:
    _show(charts.curve_chart(
        depth_curve, "depth_multiplier", "UMIs per cell",
        ylabel=f"Genes reaching ≥{target_power * 100:.0f}% power", unit="UMIs per cell",
        x_scale=reference_depth, current_x=expected_counts_per_cell, noun="genes",
    ))
    st.caption(f"Share of the set's genes meeting the target as sequencing depth changes; {cells_lc} are held at {cells_per_guide:,}.")

st.markdown("### Observed recovery in a screen (optional, separate layer)")
with st.expander("Add observed calls for this perturbation", expanded=False):
    st.caption(
        "Upload the screen's own result table: a PerTurbo effects table (element, gene, q_global or crt_saddlepoint_q_value or "
        "crt_q_value) as parquet or CSV, or a table with element, gene and empirical_fdr. Observed recovery is the "
        "fraction of eligible targets the screen called. It comes from the screen's own testing family (BH over every "
        "pair that run tested), not the family behind the predicted power, so it is shown next to the prediction and "
        "is not a calibration of it. Effects transferred from another screen are a conditional scenario."
    )
    observed_file = st.file_uploader("Observed results", type=["parquet", "csv"], key="a2_observed")
    observed_q = st.number_input("Observed q-value threshold", min_value=0.001, max_value=1.0, value=0.1, step=0.01, key="a2_observed_q")
    if observed_file is not None:
        try:
            observed = (pd.read_parquet(observed_file) if observed_file.name.endswith(".parquet")
                        else pd.read_csv(observed_file))
            from utils_analysis.observed import ELEMENT_COLUMNS
            element_column = next((c for c in ELEMENT_COLUMNS if c in observed.columns), None)
            if element_column is None:
                raise ValueError("Observed results need an element column (" + "/".join(ELEMENT_COLUMNS) + ")")
            elements = sorted(observed[element_column].astype(str).unique())
            guess = next((e for e in elements if str(perturbation).upper() in e.upper()), elements[0])
            chosen_element = st.selectbox("Perturbation in the uploaded table", elements, index=elements.index(guess),
                                          key="a2_observed_element")
            per_target, recovery = observed_recovery(result, observed, chosen_element, observed_q)
            o1, o2, o3 = st.columns(3)
            o1.metric("Eligible targets with an observed result", f"{recovery['n_with_observed_result']} / {recovery['n_eligible']}")
            o2.metric(f"Observed calls (q ≤ {observed_q:g})", recovery["n_called"])
            o3.metric("Observed recovery (of eligible)", _pct(recovery["fraction_called_of_eligible"]))
            st.caption(f"Observed q-values from column {recovery['q_source']} for {chosen_element}. "
                       "Predicted power above and observed recovery here use different testing families.")
            st.download_button(
                "Download predicted power with observed calls (CSV)",
                per_target.to_csv(index=False).encode("utf-8"),
                file_name=f"analysis2_{chosen_element}_observed_recovery.csv", mime="text/csv",
            )
        except (ValueError, KeyError, TypeError, OSError) as exc:
            st.error(f"Cannot use observed results: {exc}")

st.markdown("### Tables and supporting details")
with st.expander("Target-gene results and download", expanded=False):
    st.dataframe(
        show.style.format({"Reference expression": "{:.3f}", "Power (%)": "{:.1f}"}, na_rep="No estimate"),
        width="stretch",
        hide_index=True,
        height=min(650, 80 + 35 * len(show)),
    )
    safe_label = "".join(c if c.isalnum() or c in "-_" else "_" for c in (perturbation or "program"))
    download = result.assign(
        design=design.label, effect_percent=int(effect_percent),
        program=program_label, n_annotated=summary["n_annotated"], n_represented=summary["n_represented"],
        n_eligible=summary["n_eligible"], target_power=target_power, direction=direction,
        cells_per_guide_or_target=int(cells_per_guide), cells_unit=cells_lc,
        depth_multiplier=float(depth_multiplier), expected_counts_per_cell=float(expected_counts_per_cell),
        min_reference_expression=float(min_reference_expression), simulation_reference=SIMULATION_LABELS[family],
        baseline=Path(baseline_path).name,
        reference_expression_basis=str(gene_reference["expression_basis"].iloc[0]) if "expression_basis" in gene_reference else "",
    )
    report.table(download, "Every gene of the set: predicted power, status (with the settings)")
    st.download_button(
        "Download target-gene results (CSV)",
        data=download.to_csv(index=False).encode("utf-8"),
        file_name=f"analysis2_{safe_label}_target_power.csv",
        mime="text/csv",
    )
with st.expander("Gene identifiers"):
    detail_columns = ["query", "gene_symbol", "gene_id", "match_source"]
    if "n_supporting_peaks" in display.columns:
        detail_columns.append("n_supporting_peaks")
    st.dataframe(display[detail_columns].rename(columns={"query": "Input", "gene_symbol": "Gene", "gene_id": "Stable gene ID", "match_source": "Matched by", "n_supporting_peaks": "Supporting ChIP peaks"}), width="stretch", hide_index=True)

with st.expander("Power by target expression — summary table", expanded=False):
    expression_summary = summarize_power_by_expression_bins(result, target_power)
    if not expression_summary.empty:
        expression_display = expression_summary.copy()
        expression_display["fraction_powered"] = 100 * expression_display["fraction_powered"]
        expression_display["expression_range"] = expression_display.apply(
            lambda row: f"{row['expression_min']:.3g}–{row['expression_max']:.3g}", axis=1
        )
        expression_display = expression_display[
            ["expression_group", "expression_range", "n_targets", "n_powered", "fraction_powered"]
        ].rename(
            columns={
                "expression_group": "Expression group",
                "expression_range": "Reference-expression range",
                "n_targets": "Targets",
                "n_powered": "≥ target power",
                "fraction_powered": "Fraction powered (%)",
            }
        )
        st.dataframe(
            expression_display.style.format({"Fraction powered (%)": "{:.1f}"}),
            width="stretch",
            hide_index=True,
        )
        st.caption(
            "Targets are split into three equal-count groups after the expression filter. "
            "This makes the expression dependence of detectability easier to interpret."
        )

if regulon_data is not None:
    with st.expander("Browse other programs: every simulated regulon", expanded=False):
        _regulon_browser(regulon_data, perturbation, reg_screen, reg_metric)

# ---- save this analysis (meeting 2 Dec, D14) ------------------------------------------------------------
report.settings(
    fitted_screen=dataset, baseline=Path(baseline_path).name, gene_set=program_label, gene_set_source=program_source,
    genes_given=len(targets), genes_eligible=int(summary["n_eligible"]),
    design={"preset": design.preset, "cells": int(cells_per_guide), "cells_unit": cells_lc,
            "depth_multiplier": float(depth_multiplier), "umis_per_cell": float(expected_counts_per_cell)},
    effect={"percent": int(effect_percent), "direction": direction}, target_power=target_power,
    min_expression_umis=float(min_reference_expression), power_model=SIMULATION_LABELS[family],
    power_definition="per gene: share of simulated screens in which the gene was called at 10 % FDR within the gene set")
download_box(report, f"gene_set_power_{''.join(c if c.isalnum() else '_' for c in str(perturbation))}_c{int(cells_per_guide)}")
