"""Analysis 1 — enhancer/variant to nearby-gene cis-regulatory power."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from utils_analysis.analysis1 import (
    EVALUATED,
    cells_to_reach_target,
    engine_expression,
    STATUS_LABELS,
    evaluate_all_pairs,
    evaluate_cis_element,
    fraction_powered_vs_cells,
    fraction_powered_vs_depth,
    gene_power_curves,
    locus_download_table,
    locus_status_breakdown,
    overview_vs_cells,
    overview_vs_effect,
    power_vs_expression,
    select_variant_nearby,
    significant_pairs_per_gene,
    summarize_cis_power,
)
from utils_analysis.engines import (DEPTH_CHOICES, EFFECT_CHOICES, SIMULATION_LABELS, default_effect_percent,
                                    power_definition)
from utils_analysis.reference_data import (
    GASPERINI_GENOME_BUILD,
    available_gasperini_elements,
    build_gasperini_cis_reference,
    counts_to_depth_multiplier,
    expression_basis,
    reference_depth_counts,
)
from services.baseline_catalog import source_signature
from services.interface import (
    select_simulation_reference, show_baseline_summary, show_engine_caption, show_method_status, show_navigation,
)
from services.file_selection import choose_file
from services import charts
from services import design as shared_design
from services.report import Report, download_box
from utils_analysis import allgene, fig6
from services.dataset_labels import cells_label
from utils_analysis.settings import env  # noqa: E402


st.set_page_config(page_title="Estimate cis power for an enhancer or variant on nearby genes", layout="wide")

_APP_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_BASELINE = env("GASPERINI_BASELINE",
    str(_APP_ROOT / "baselines" / "gasperini_atscale_rc13"),
)
_DEFAULT_PAIR_TABLE = env("GASPERINI_PAIR_TABLE",
    str(_APP_ROOT / "artifacts" / "GSE120861_gene_gRNAgroup_pair_table.at_scale.txt.gz"),
)
_DEFAULT_DETECTION = env("GASPERINI_DETECTION_SUMMARY",
    str(_APP_ROOT / "artifacts" / "gene_detection_summary.parquet"),
)

@st.cache_data(show_spinner=False)
def _load_reference(pair_table_path: str, baseline_path: str, detection_path: str, signatures: tuple) -> pd.DataFrame:
    return build_gasperini_cis_reference(
        pair_table_path=pair_table_path,
        baseline_path=baseline_path,
        detection_path=detection_path,
    )


report = Report("cis_power", "Estimate cis power for an enhancer or variant on nearby genes")


def _show(fig, name: str | None = None) -> None:
    st.plotly_chart(fig, width="stretch", config=charts.PLOT_CONFIG)
    report.figure(fig, name)


@st.cache_data(show_spinner=False)
def _load_fig6(directory: str, signature: tuple) -> dict:
    return fig6.load(directory)


@st.cache_data(show_spinner=False)
def _load_allgene(directory: str, signature: tuple) -> dict:
    return allgene.load(directory)


_OBSERVED_CIS = _APP_ROOT / "artifacts" / "gasperini_rc13_observed_cis.parquet"
_GENE_MODELS = _APP_ROOT / "artifacts" / "gasperini_gene_models.parquet"


@st.cache_data(show_spinner=False)
def _read_gene_models(path: str, signature: tuple) -> pd.DataFrame:
    """Ensembl GRCh37 gene models of the Gasperini genes (scripts/rc13/export_gene_models.py)."""
    return pd.read_parquet(path)


def _gene_models() -> pd.DataFrame | None:
    return _read_gene_models(str(_GENE_MODELS), source_signature(_GENE_MODELS)) if _GENE_MODELS.is_file() else None
_COVERAGE = _APP_ROOT / "artifacts" / "gasperini_element_coverage.csv"


@st.cache_data(show_spinner=False)
def _element_coverage(path: str, signature: tuple) -> dict:
    """Real cells per guide and unique cells (either guide) of every Gasperini enhancer, from the manuscript fit."""
    from types import SimpleNamespace
    table = pd.read_csv(path)
    return {str(r["element"]): SimpleNamespace(**r) for r in table.to_dict("records")}


@st.cache_data(show_spinner=False)
def _bundled_observed(path: str, signature: tuple) -> pd.DataFrame:
    """Observed cis results of the canonical rc13 Gasperini fit (effect = posterior mean; q = q_cis over the declared cis pairs)."""
    return pd.read_parquet(path, columns=["element", "gene", "effect_lfc", "q_value"])


def _observed_frame(uploaded) -> tuple[pd.DataFrame | None, str]:
    """The uploaded observed results when given, otherwise the bundled rc13 Gasperini results."""
    if uploaded is not None:
        uploaded.seek(0)
        frame = pd.read_parquet(uploaded) if uploaded.name.endswith(".parquet") else pd.read_csv(uploaded)
        return frame, f"your uploaded file ({uploaded.name})"
    if _OBSERVED_CIS.is_file():
        return _bundled_observed(str(_OBSERVED_CIS), source_signature(_OBSERVED_CIS)), "the real Gasperini screen"
    return None, ""


def _observed_for_locus(frame: pd.DataFrame | None, element: str, threshold: float) -> pd.DataFrame | None:
    """Observed effects of the selected element: gene, log2FC, q < threshold."""
    if frame is None:
        return None
    from utils_analysis.observed import standardize_observed_results
    obs = standardize_observed_results(frame)
    obs = obs.loc[obs["element"].astype(str).eq(str(element))]
    if obs.empty:
        return None
    return pd.DataFrame({"gene": obs["gene"].astype(str), "effect_log2fc": obs["effect_lfc"] / np.log(2),
                         "q_value": obs["q_value"], "significant": obs["q_value"].lt(threshold).fillna(False)})


st.title("Estimate cis power for an enhancer or variant on nearby genes")
st.caption(
    "For a selected Gasperini enhancer or genomic position, estimate which nearby genes are detectable "
    "at a chosen effect size, cells per guide, and sequencing depth."
)

with st.expander("What this analysis means", expanded=False):
    st.markdown(
        """
        Power is the **chance that PerTurbo finds the effect** in a screen like this one. It comes
        from simulated screens: every gene of the Gasperini fit was given the same effect by one
        enhancer (2 guides; 10/25/50 % up or down; 50-2,000 cells per guide; 0.5-2x depth; 10,000
        control cells; 10 screens per design), and a gene counted as found when
        its p-value passed the cutoff the real screen used for its hits (p ≤ 8.4 × 10⁻⁴, 10 % FDR).
        A model learned from these screens predicts power from a gene's expression, the cells, the
        depth and the effect. Inputs are limited to the simulated designs; a gene outside the
        simulated expression range gets no estimate rather than an extrapolated one.

        **Reference expression** is the gene's mean UMIs per cell in the screen at 1x depth,
        from the fitted baseline model (mean over the fitted cells of
        exp(beta_0 + size factor + covariates)). **Detected in cells** is the fraction of
        quality-filtered Gasperini screen cells with nonzero expression for the gene; it is not
        an NTC-only detection rate because the screen contains too few clean NTC-only cells for that.

        **Gene status at a locus.** Every annotated gene in the window is counted once:
        *absent* (annotated nearby but not in the fitted baseline, so not measured or not
        modelled), *filtered* (below the detection filter), *not estimated* (expression outside
        the simulated range) or *evaluated* (below or at the power target). "X of Y" uses the
        evaluated genes as Y. Gene coordinates are single-base TSS positions in
        {build} from the Gasperini pair table; distance is element start to TSS.

        **Your own screen** needs, for each element, its coordinates and for each candidate
        gene a stable ID matching the fit, its TSS coordinates in the same genome build, and its
        per-gene detection; supply them as a pair table and detection summary like the
        bundled Gasperini files.
        """.replace("{build}", GASPERINI_GENOME_BUILD)
    )

dataset = show_navigation("Gasperini")
show_method_status()
if dataset.startswith("Replogle"):
    st.info("The locus analysis needs an enhancer screen with genomic coordinates; the Replogle screen perturbs "
            "genes, not enhancers. Showing the Gasperini enhancer screen. Choose your own enhancer-screen fit under "
            "*Fitted screen* in the sidebar to use it here.")

with st.popover('Change data files'):
    selected_baseline = st.session_state.get("gpu_baseline_path") if dataset in ("Gasperini", "Custom") else None
    baseline_path = choose_file("Baseline parameters", selected_baseline or _DEFAULT_BASELINE, {".npz", ".h5mu"}, _APP_ROOT / "baselines" / "uploads", key="cis_baseline", accept_bundle=True)
    pair_table_path = choose_file("Gasperini pair table", _DEFAULT_PAIR_TABLE, {".tsv", ".txt", ".gz"}, _APP_ROOT / "data" / "uploads", key="cis_pairs")
    detection_path = choose_file("Gene detection summary", _DEFAULT_DETECTION, {".parquet", ".csv", ".tsv", ".txt"}, _APP_ROOT / "data" / "uploads", key="cis_detection")
    st.caption("Supporting data: " + Path(pair_table_path).name + " · " + Path(detection_path).name)

paths = {
    "Baseline parameters": baseline_path,
    "Gasperini pair table": pair_table_path,
    "Gene detection summary": detection_path,
}
missing = [f"{name}: {path}" for name, path in paths.items() if not Path(path).exists()]
if missing:
    st.warning(
        "Analysis 1 needs three local precomputed artifacts. Choose files on this page or "
        "the documented environment variables.\n\n" + "\n".join(f"- {item}" for item in missing)
    )
    st.stop()

try:
    with st.spinner("Loading Gasperini reference data..."):
        signatures = tuple(source_signature(Path(p)) for p in (pair_table_path, baseline_path, detection_path))
        reference = _load_reference(pair_table_path, baseline_path, detection_path, signatures)
        reference_depth = reference_depth_counts(baseline_path)
except Exception as exc:
    st.error(f"Could not load Analysis 1 reference data: {exc}")
    st.stop()

show_baseline_summary(baseline_path, "Gasperini")

elements = available_gasperini_elements(reference)
if not elements:
    st.error("No eligible enhancer elements were found after excluding NTC/TSS/positive controls.")
    st.stop()

full_reference = reference
from utils_analysis.engines import EXAMPLE
DEFAULT_ELEMENT = EXAMPLE["cis"]["element"]   # the PPP2R5A enhancer, the worked example of Figure 5 (configs/figure5.json)
genome_build_used = env("GASPERINI_GENOME_BUILD", GASPERINI_GENOME_BUILD)

# ---- sidebar: the locus, then the assumed effect and design --------------------------------------
st.sidebar.header("Locus")
locus_type = st.sidebar.radio("Locus type", ["Enhancer", "Variant (SNP position)"], horizontal=True, key="a1_locus_type",
                              help="Enhancers use the measured Gasperini loci. A variant uses only its genomic position.")
if locus_type == "Enhancer":
    element = st.sidebar.selectbox(
        "Enhancer", elements, index=elements.index(DEFAULT_ELEMENT) if DEFAULT_ELEMENT in elements else 0, key="a1_element",
        help=f"Type to search the {len(elements):,} perturbed Gasperini enhancers. Default: the enhancer near PPP2R5A.")
else:
    exemplar = full_reference.loc[pd.to_numeric(full_reference["gene_position"], errors="coerce").notna()].iloc[0]
    chromosome = st.sidebar.text_input("Variant chromosome", value=str(exemplar["gene_chr"]), help="Chromosome of the variant.")
    position = st.sidebar.number_input("Variant position (1-based)", min_value=1, value=int(exemplar["gene_position"]), step=1000,
                                       help="One-based genomic coordinate in the selected genome build.")
    selected_build = st.sidebar.selectbox("Variant genome build", ["GRCh37", "GRCh38"],
                                          index=["GRCh37", "GRCh38"].index(genome_build_used) if genome_build_used in {"GRCh37", "GRCh38"} else 0,
                                          help="Must match the genome build of the reference gene coordinates.")
    element = f"chr{str(chromosome).removeprefix('chr')}:{position}"
window_kb = st.sidebar.number_input(
    "Genomic window (kb)", min_value=10, max_value=2000, value=1000, step=50,
    help="Include genes whose TSS lies within this distance of the locus.")

st.sidebar.header("Design")
family, engine = select_simulation_reference(Path(baseline_path).name + " " + str(st.session_state.get("gpu_dataset", "")), "gasperini", key="a1_engine")
support = engine.support
default_effect = default_effect_percent(family)
cells_name = cells_label(family)  # "Cells per target" (Replogle-like) or "Cells per guide" (Gasperini-like)
cells_lc = cells_name.lower()
_cells_lo, _cells_hi = int(np.ceil(support["cells"][0])), int(np.floor(support["cells"][1]))
coverage = _element_coverage(str(_COVERAGE), source_signature(_COVERAGE)) if _COVERAGE.is_file() else {}
real_cov = coverage.get(str(element)) if locus_type == "Enhancer" else None
design_dataset = dataset if dataset in ("Gasperini", "Custom") else "Gasperini"
enhancer_original = None
if real_cov is not None:
    enhancer_original = {"cells": float(real_cov.cells_per_guide_mean), "depth": 1.0,
                         "label": f"this enhancer in the real screen"}
design = shared_design.design_controls(
    "a1", design_dataset, cells_name=cells_name, cells_range=(_cells_lo, _cells_hi), depth_options=DEPTH_CHOICES,
    umis_at_1x=float(reference_depth), original_override=enhancer_original, element=True,
    original_note=(f"In the real screen {int(real_cov.cells_any_guide):,} cells carry either of its {int(real_cov.n_guides)} "
                   f"guides (~{float(real_cov.cells_per_guide_mean):,.0f} per guide); the whole screen averaged "
                   f"~{(shared_design.original('Gasperini') or {}).get('cells', float('nan')):,.0f} per guide."
                   if real_cov is not None else ""))
cells_per_guide = int(design.cells)
expected_counts_per_cell = float(reference_depth * design.depth)
st.sidebar.header("Assumed effect and power")
effect_percent, direction = shared_design.assumed_effect("a1", EFFECT_CHOICES, default_effect, kind="cis")
target_power_percent = shared_design.target_power("a1")
min_detection_percent = st.sidebar.slider(
    "Minimum cells detecting gene (%)", min_value=0, max_value=100, value=0, step=1,
    help="Leave out genes detected in fewer than this percentage of the screen's cells.")

target_power = target_power_percent / 100.0
depth_multiplier = counts_to_depth_multiplier(expected_counts_per_cell, reference_depth)
eligible_reference = full_reference.loc[full_reference["element"].astype(str).isin(elements)]
window_bp = float(window_kb) * 1000.0
cell_grid = np.unique(np.round(np.geomspace(support["cells"][0], support["cells"][1], 12)).astype(int))
depth_grid = np.unique(np.round(np.geomspace(support["depth"][0], support["depth"][1], 9), 2))
if locus_type != "Enhancer":
    if selected_build != genome_build_used:
        st.warning(f"Variant build {selected_build} differs from the reference build {genome_build_used}.")
        st.stop()
    reference = select_variant_nearby(full_reference, chromosome, int(position), int(window_kb * 1000),
                                      reference_build=genome_build_used, variant_build=selected_build)
calc = dict(window_bp=window_bp, effect_percent=float(effect_percent), depth_multiplier=float(depth_multiplier),
            target_power=target_power, min_detection_fraction=min_detection_percent / 100.0, direction=direction)
result = evaluate_cis_element(reference=reference, element=element, cells_per_guide=int(cells_per_guide), model=engine, **calc)
if result.empty:
    st.info(f"No annotated genes lie within {window_kb:,} kb of {element}.")
    st.stop()
summary = summarize_cis_power(result, target_power)

# ---- 1. the locus: genome-browser view and a compact table (meeting 2 Dec, D06) ---------------------------
st.header(f"{element}: {summary['n_powered']} of {summary['n_evaluable']} nearby genes meet the "
          f"{target_power_percent} % power target")
st.caption(
    f"**Design:** {cells_per_guide:,} {cells_lc} and {expected_counts_per_cell:,.0f} UMIs per cell ({design.label}); "
    f"**assumed effect:** a {effect_percent} % {direction} in each nearby gene; **window:** ±{window_kb:,} kb around the "
    f"locus (TSS distance, {genome_build_used}). This says which effects the design could detect, not which genes the "
    f"enhancer regulates. Denominator: genes with an estimate ({summary['n_nearby']} annotated in the window minus "
    f"{summary['n_absent']} not in the fit, {summary['n_filtered']} filtered and {summary['n_not_estimated']} outside the "
    "simulated expression range).")
show_engine_caption(engine, effect_percent, cells_per_guide, depth_multiplier)

observed_file, observed_threshold = None, 0.1
with st.popover("Observed results shown on the track"):
    st.caption("By default, the results of the real Gasperini screen from the manuscript's PerTurbo fit (q-value "
               "over the 84,725 declared enhancer–gene cis pairs). Replace them with your own: the effects table of a "
               "PerTurbo fit (element, gene, q_cis or another q-value, optionally posterior_mean) as CSV/parquet, or a CSV "
               "with element, gene (stable gene ID) and q_value. Pairs without a q-value count as not tested.")
    observed_file = st.file_uploader("Your own observed cis-pair results (optional)", type=["csv", "parquet"])
    observed_threshold = st.number_input("FDR threshold for a measured hit", min_value=0.0, max_value=1.0, value=0.1, step=0.01)
    show_observed = st.toggle("Show the measured hits (★) on the view and in the table beside it", value=False, key="a1_show_observed",
                              help="Off by default (Figure 5e–f): the view shows predicted power only; it does not say which genes "
                                   "the element regulates. The measured results stay in the full table below.")

locus_observed, observed_source, observed_frame = None, "", None
if locus_type == "Enhancer":
    try:
        observed_frame, observed_source = _observed_frame(observed_file)
        locus_observed = _observed_for_locus(observed_frame, element, observed_threshold)
    except (ValueError, TypeError, KeyError, OSError) as exc:
        st.caption(f"Observed results not shown: {exc}")

# ---- the gene table (compact beside the view; every column below) ------------------------------------------
display = result.copy()
display["distance_kb"] = display["distance_bp"] / 1000.0
display["detected_percent"] = 100 * pd.to_numeric(display["fraction_cells_detected"], errors="coerce")
display["power_percent"] = 100 * display["power"]
display["meets"] = np.where(display["status"].eq("powered"), "✓", np.where(display["status"].eq("below_target"), "", "—"))
needed = cells_to_reach_target(result, float(effect_percent), direction, float(depth_multiplier), target_power, model=engine)
evaluated_mask = display["status"].isin(["below_target", "powered"])
display["cells_needed"] = np.where(~evaluated_mask, "—",
                                   np.where(needed.notna(), needed.map(lambda v: f"{v:,.0f}" if np.isfinite(v) else ""),
                                            f"above {_cells_hi:,} (tested range)"))
if locus_observed is not None and len(locus_observed):
    obs_q = locus_observed.drop_duplicates("gene").set_index("gene")
    display["observed_q"] = display["gene"].astype(str).map(obs_q["q_value"])
    display["observed_hit"] = np.where(display["gene"].astype(str).isin(obs_q.index[obs_q["significant"]]), "★",
                                       np.where(display["observed_q"].notna(), "", "not tested"))
    display["observed_q_text"] = display["observed_q"].map(lambda q: f"{q:.3g}" if pd.notna(q) else "not tested")
else:
    display["observed_hit"], display["observed_q_text"] = "—", "—"
display["status_label"] = display["status"].map(STATUS_LABELS).str.split(":").str[0]
real_hits = display.loc[display["observed_hit"].eq("★"), "gene_symbol"].astype(str).tolist()
n_tested = int(display["observed_hit"].isin(["★", ""]).sum())

labels = dict(zip(result["gene"].astype(str), result["gene_symbol"].astype(str)))
detail_genes = result.loc[~result["status"].isin(["absent"]), "gene"].astype(str).tolist()
gene_key = f"a1_detail_gene_{element}"
if detail_genes and st.session_state.get(gene_key) not in detail_genes:
    observed_hits = display.loc[display["observed_hit"].eq("★"), "gene"].astype(str).tolist()
    st.session_state[gene_key] = next((g for g in observed_hits if g in detail_genes), detail_genes[0])


def _on_gene_click() -> None:
    points = (st.session_state.get("a1_browser") or {}).get("selection", {}).get("points", [])
    if points and points[0].get("customdata"):
        gene = str(points[0]["customdata"][0])
        if gene in detail_genes:
            st.session_state[gene_key] = gene
            st.toast(f"Selected {labels.get(gene, gene)}: details under *One nearby gene in detail*.", icon="👇")


st.markdown(
    f"<span style='color:#08306b'>▬</span> gene, coloured by predicted power &nbsp;·&nbsp; "
    f"<span style='color:#1a7f37'>**✓**</span> meets the {target_power_percent} % target (predicted) &nbsp;·&nbsp; "
    f"**★** significant in the real screen (q < {observed_threshold:g}) &nbsp;·&nbsp; "
    "<span style='color:#9aa0a6'>┅</span> no estimate &nbsp;·&nbsp; <span style='color:#E69F00'>■</span> the perturbed "
    "element &nbsp;·&nbsp; <span style='color:#9aa0a6'>|</span> other perturbed elements &nbsp;·&nbsp; ↱ TSS and direction",
    unsafe_allow_html=True)
here = full_reference.loc[full_reference["element"].astype(str).eq(str(element))]
if locus_type == "Enhancer" and len(here):
    chrom_here = str(here["element_chr"].iloc[0])
    e_start = float(pd.to_numeric(here["element_position"], errors="coerce").iloc[0])
    e_end = float(pd.to_numeric(here["element_end"], errors="coerce").iloc[0]) if "element_end" in here else np.nan
else:
    chrom_here = f"chr{str(chromosome).removeprefix('chr')}" if locus_type != "Enhancer" else ""
    e_start = float(position) if locus_type != "Enhancer" else np.nan
    e_end = np.nan
others = full_reference.loc[full_reference["element"].astype(str).isin(elements)
                            & full_reference["element_chr"].astype(str).eq(chrom_here)
                            & ~full_reference["element"].astype(str).eq(str(element)),
                            ["element", "element_position"]].drop_duplicates("element").rename(columns={"element_position": "position"})
view_col, table_col = st.columns([3, 2], gap="medium")
with view_col:
    browser = charts.locus_browser_chart(result, _gene_models(), target_power=target_power, element_label=str(element),
                                         element_start=e_start, element_end=e_end, other_elements=others,
                                         observed=locus_observed if show_observed else None,
                                         selected_gene=st.session_state.get(gene_key),
                                         chrom=chrom_here, build=genome_build_used)
    st.plotly_chart(browser, width="stretch", config=charts.PLOT_CONFIG, key="a1_browser", on_select=_on_gene_click,
                    selection_mode="points")
    report.figure(browser, f"Locus view of {element}: predicted power of each nearby gene")
with table_col:
    compact = display.sort_values("distance_kb")[["gene_symbol", "reference_expression", "distance_kb", "power_percent", "meets"]
                                                 + (["observed_hit"] if show_observed else [])]
    st.dataframe(compact.rename(columns={
        "gene_symbol": "Gene", "reference_expression": "Mean UMIs/cell", "distance_kb": "kb", "power_percent": "Power (%)",
        "meets": f"✓ ≥ {target_power_percent} %", "observed_hit": "★ Real screen"}).style.format(
            {"Mean UMIs/cell": "{:.3g}", "kb": "{:.0f}", "Power (%)": "{:.0f}"}, na_rep="—"),
        width="stretch", hide_index=True, height=min(460, 40 + 35 * len(compact)))
    st.caption(f"Every gene in the window, nearest first. *Mean UMIs/cell* = the gene's mean in the fitted screen at 1× "
               f"depth; *kb* = TSS distance from the element; *Power* = predicted, "
               f"at this design; — = no estimate" + ("; *not tested* = the real screen did not test this pair." if show_observed
                                                     else ". Measured hits: under *Observed results shown on the track*."))
observed_text = ""
if locus_observed is not None and not show_observed:
    observed_text = (" Measured results of the real screen are not drawn (switch them on under *Observed results shown on the "
                     "track*); power assumes the element changes each evaluated gene by the stated amount and does not predict "
                     "which genes are true targets.")
elif locus_observed is not None:
    observed_text = (f" ★ = this enhancer's effect on the gene was called at q < {observed_threshold:g} in {observed_source}; "
                     f"at this enhancer **{len(real_hits)} of {n_tested} tested genes** "
                     + (f"{'is' if len(real_hits) == 1 else 'are'} significant: {', '.join(real_hits)}." if real_hits else "are significant."))
elif locus_type == "Enhancer":
    observed_text = " No measured results are available for this enhancer."
else:
    observed_text = " A variant position has no measured results."
st.caption(
    f"Genes are drawn from their Ensembl GRCh37 annotation (body, exons of all transcripts, an arrow at the TSS pointing "
    f"in the direction of transcription); overlapping genes go on separate rows. Colour = predicted power to detect a "
    f"{effect_percent} % {direction} at {cells_per_guide:,} {cells_lc} and {expected_counts_per_cell:,.0f} UMIs per cell; "
    f"✓ = at least {target_power_percent} %. Grey dotted genes have no estimate (not in the fitted model, filtered out, "
    "or outside the simulated expression range). Hover for the numbers; click a gene to show it in detail below."
    + observed_text + (" Changing the design changes the predicted power, never the ★: those are observations from the real "
                       "screen." if show_observed else ""))

with st.expander("All columns of the gene table, and download", expanded=False):
    table = display.sort_values(["distance_kb"])[[
        "gene_symbol", "distance_kb", "reference_expression", "detected_percent", "power_percent", "meets", "cells_needed",
        "observed_q_text", "observed_hit", "status_label"]].rename(columns={
        "gene_symbol": "Gene", "distance_kb": "Distance (kb)", "reference_expression": "Expression (mean UMIs per cell)",
        "detected_percent": "Detected in cells (%)", "power_percent": "Predicted power (%)",
        "meets": f"✓ Meets {target_power_percent} % target", "cells_needed": f"Fewest {cells_lc} to meet the target",
        "observed_q_text": "Observed q (this locus)", "observed_hit": f"★ Significant in the real screen (q < {observed_threshold:g})",
        "status_label": "Status"})
    st.dataframe(table.style.format({"Distance (kb)": "{:.1f}", "Expression (mean UMIs per cell)": "{:.3f}",
                                     "Detected in cells (%)": "{:.1f}", "Predicted power (%)": "{:.0f}"}, na_rep="—"),
                 width="stretch", hide_index=True, height=min(420, 40 + 35 * len(table)))
    st.caption(
        f"Predicted power comes from the calculator's model; *Meets {target_power_percent} % target* is that prediction, not "
        "a guaranteed detection. *Fewest cells* is the smallest number of "
        f"{cells_lc} at which the gene reaches the target at this depth and effect (within the simulated "
        f"{_cells_lo:,}–{_cells_hi:,}). *Observed q* is this locus's result in {observed_source or 'the real screen'}; a gene "
        "with high predicted power and no observed hit is not proof that the enhancer does not regulate it.")
    download = locus_download_table(result.assign(cells_to_meet_target=needed), {
        "genome_build": genome_build_used, "window_bp": window_bp, "distance_definition": "element start to gene TSS",
        "direction": direction, "target_power": target_power, "cells_per_guide_or_target": int(cells_per_guide),
        "cells_unit": cells_lc, "design": design.label, "depth_multiplier": float(depth_multiplier),
        "expected_umis_per_cell": float(expected_counts_per_cell),
        "min_detection_fraction": min_detection_percent / 100.0, "simulation_reference": SIMULATION_LABELS[family],
        "baseline": Path(baseline_path).name, "reference_expression_basis": expression_basis(baseline_path),
        "power_definition": power_definition("gasperini"),
        "denominator": "evaluated genes (absent, filtered and not-estimated genes excluded and listed by status)",
    })
    st.download_button("Download the gene table (CSV)", data=download.to_csv(index=False).encode("utf-8"),
                       file_name=f"locus_power_{element.replace(':', '_')}.csv", mime="text/csv")
report.table(download, f"Every gene in the window of {element}: predicted power, observed q, status (with the settings)")

# ---- enhancers x genes in this region (paper Figure 6g) -----------------------------------------------------
if locus_type == "Enhancer" and coverage:
    here = full_reference.loc[full_reference["element"].astype(str).eq(str(element))]
    chrom = str(here["element_chr"].iloc[0]) if len(here) else None
    centre = float(pd.to_numeric(here["element_position"], errors="coerce").iloc[0]) if len(here) and "element_position" in here else np.nan
    evaluated_genes = result.loc[result["status"].isin(["below_target", "powered"])].copy()
    if chrom is not None and np.isfinite(centre) and len(evaluated_genes):
        evaluated_genes["gene_position"] = pd.to_numeric(evaluated_genes["gene_position"], errors="coerce")
        el = full_reference.loc[full_reference["element"].astype(str).isin(elements) & full_reference["element_chr"].astype(str).eq(chrom),
                                ["element", "element_position"]].drop_duplicates("element")
        el["element_position"] = pd.to_numeric(el["element_position"], errors="coerce")
        el = el.loc[el["element"].astype(str).isin(coverage)]
        if st.session_state.get("a1_map_region", "figure") == "figure":
            # as in Figure 6g: the region starts at the selected enhancer and runs downstream (a shifted window)
            genes_map = evaluated_genes.loc[evaluated_genes["gene_position"] >= centre].nsmallest(10, "gene_position")
            el = el.loc[el["element_position"] >= centre - 1].nsmallest(8, "element_position")
        else:                                    # centred on the selected enhancer
            genes_map = evaluated_genes.assign(_d=(evaluated_genes["gene_position"] - centre).abs()).nsmallest(10, "_d")
            lo_pos, hi_pos = genes_map["gene_position"].min(), genes_map["gene_position"].max()
            el = el.loc[el["element_position"].between(lo_pos, hi_pos)]
            el = el.assign(_d=(el["element_position"] - centre).abs()).nsmallest(8, "_d")
        genes_map, el = genes_map.sort_values("gene_position"), el.sort_values("element_position")
        if len(el) >= 1:
            lfc_assumed = float(np.log(1 - effect_percent / 100) if direction == "decrease" else np.log(1 + effect_percent / 100))
            cells_el = np.array([float(coverage[str(e)].cells_per_guide_mean) for e in el["element"]])
            mu = engine_expression(genes_map)
            power = engine.power(np.asarray(mu, float)[None, :], np.clip(cells_el, _cells_lo, _cells_hi)[:, None], lfc_assumed,
                                 float(depth_multiplier))
            grid6g = pd.DataFrame([(e, g, s, power[i, j]) for i, e in enumerate(el["element"].astype(str))
                                   for j, (g, s) in enumerate(zip(genes_map["gene"].astype(str), genes_map["gene_symbol"].astype(str)))],
                                  columns=["element", "gene", "gene_symbol", "power"])
            try:
                from utils_analysis.observed import standardize_observed_results
                obs_all = standardize_observed_results(observed_frame) if locus_observed is not None or observed_frame is not None else None
            except (ValueError, TypeError, KeyError, NameError):
                obs_all = None
            if obs_all is not None and len(obs_all):
                o = obs_all.loc[obs_all["element"].astype(str).isin(grid6g["element"])].drop_duplicates(["element", "gene"])
                o = o.assign(effect_log2fc=o["effect_lfc"] / np.log(2), significant=o["q_value"].lt(observed_threshold))
                grid6g = grid6g.merge(o[["element", "gene", "effect_log2fc", "significant"]], on=["element", "gene"], how="left")
            else:
                grid6g = grid6g.assign(effect_log2fc=np.nan, significant=False)
            with st.expander(f"Compare with the nearby enhancers: {len(el)} enhancers × {len(genes_map)} genes",
                             expanded=False):
                st.radio("Region", ["figure", "centred"], horizontal=True, key="a1_map_region",
                         format_func={"figure": "From the enhancer onward",
                                      "centred": "Centred on the enhancer"}.get,
                         help="Which nearby genes and enhancers the map shows: a window that starts at the selected enhancer, "
                              "or one centred on it.")
                st.markdown("**Enhancers × genes in this region**")
                st.markdown(
                    "Square size = predicted power at **each enhancer's real coverage** &nbsp;·&nbsp; colour = measured effect "
                    f"(log2 fold change) &nbsp;·&nbsp; **★** significant in the real screen (q < {observed_threshold:g}) &nbsp;·&nbsp; "
                    "<span style='color:#9aa0a6'>□</span> pair not tested in the real screen &nbsp;·&nbsp; bars: gene expression "
                    "(top) and cells per guide (right) &nbsp;·&nbsp; orange outline: the selected enhancer", unsafe_allow_html=True)
                _show(charts.locus_map_chart(grid6g, genes_map.assign(expression=genes_map["reference_expression"])[["gene", "gene_symbol", "expression"]],
                                             el.assign(cells_per_guide=cells_el)[["element", "cells_per_guide"]],
                                             target_power=target_power, selected_element=str(element)))
                links = grid6g.loc[grid6g["significant"].fillna(False).astype(bool), ["element", "gene_symbol"]]
                _show(charts.locus_arc_strip_chart(genes_map.assign(position=genes_map["gene_position"])[["gene_symbol", "position"]],
                                                   el.rename(columns={"element_position": "position"})[["element", "position"]],
                                                   links, selected_element=str(element)))
                st.caption("Below the grid: the genes (top) and the enhancers (bottom) at their positions on the chromosome; "
                           "each arc joins an enhancer to a gene it significantly changes in the real screen "
                           f"(q < {observed_threshold:g}). The selected enhancer is orange.")
                st.caption(f"The {len(el)} perturbed enhancers nearest to {element} and the {len(genes_map)} nearest genes with an "
                           f"estimate; power assumes a {effect_percent} % {direction} at {expected_counts_per_cell:,.0f} UMIs per cell. "
                           "A gene can be detectable for one enhancer and called for another: compare the rows.")
m1, m2, m3, m4, m5, m6 = st.columns(6)
fraction_text = "—" if not np.isfinite(summary["fraction_powered"]) else f"{summary['fraction_powered'] * 100:.1f}%"
m1.metric("Annotated nearby", summary["n_nearby"])
m2.metric("Absent from fit", summary["n_absent"], help=STATUS_LABELS["absent"])
m3.metric("Filtered", summary["n_filtered"], help=STATUS_LABELS["filtered_detection"])
m4.metric("Not estimated", summary["n_not_estimated"], help=STATUS_LABELS["outside_simulated_range"])
m5.metric("Evaluated", summary["n_evaluable"])
m6.metric("Meet the target (of evaluated)", f"{summary['n_powered']} ({fraction_text})")
with st.expander("Which genes are absent, filtered, not estimated or evaluated", expanded=False):
    breakdown = locus_status_breakdown(result, target_power)
    st.dataframe(breakdown[["label", "n_genes", "genes"]].rename(columns={"label": "Status", "n_genes": "Genes", "genes": "Gene symbols"}),
                 width="stretch", hide_index=True)
    st.dataframe(display[["gene_symbol", "gene", "n_cells_detected"]].rename(columns={"gene_symbol": "Gene", "gene": "Stable gene ID", "n_cells_detected": "Cells detected"}),
                 width="stretch", hide_index=True)

# ---- 2. one gene, and the locus, as the design changes -----------------------------------------------
st.markdown("### One nearby gene in detail")
if detail_genes:
    gene_id = st.selectbox("Gene", detail_genes, key=gene_key, format_func=lambda g: f"{labels[g]} ({g})",
                           help="One nearby gene: its power as cells or depth change. Defaults to the locus's observed hit.")
    gene_cells, gene_depths = gene_power_curves(
        reference, element, gene_id, cell_grid, depth_grid, float(effect_percent), direction,
        int(cells_per_guide), float(depth_multiplier), engine)
    need = needed.loc[result["gene"].astype(str).eq(gene_id)]
    need_text = (f"reaches the {target_power_percent} % target from **{need.iloc[0]:,.0f} {cells_lc}**" if len(need) and np.isfinite(need.iloc[0])
                 else f"stays below the {target_power_percent} % target up to {_cells_hi:,} {cells_lc} (above the tested range)")
    st.markdown(f"At {expected_counts_per_cell:,.0f} UMIs per cell, **{labels[gene_id]}** {need_text}.")
    left_gene, right_gene = st.columns(2)
    for container, curve, x, label, selected in [
        (left_gene, gene_cells, "cells_per_guide", cells_name, cells_per_guide),
        (right_gene, gene_depths, "depth_multiplier", "Sequencing depth (UMIs per cell)", expected_counts_per_cell),
    ]:
        with container:
            _show(charts.curve_chart(
                curve, x, label, y_col="power", ylabel="Power", unit=cells_lc if x == "cells_per_guide" else "UMIs per cell",
                x_scale=reference_depth if x == "depth_multiplier" else 1.0, log_x=(x == "cells_per_guide"),
                target_power=target_power, current_x=selected, k_col=None, n_col=None))
            varied = cells_lc if x == "cells_per_guide" else "UMIs per cell"
            held = f"depth is held at {expected_counts_per_cell:,.0f} UMIs per cell" if x == "cells_per_guide" else f"{cells_lc} are held at {cells_per_guide:,}"
            st.caption(f"Power for {labels[gene_id]} as {varied} change; {held}. Lines mark the current design and the target.")

st.markdown("### How design changes power at this locus")
curve_left, curve_right = st.columns(2, gap="large")
cells_curve = fraction_powered_vs_cells(reference, element, window_bp, float(effect_percent), cell_grid, float(depth_multiplier),
                                        target_power, min_detection_percent / 100.0, direction, engine)
depth_curve = fraction_powered_vs_depth(reference, element, window_bp, float(effect_percent), int(cells_per_guide), depth_grid,
                                        target_power, min_detection_percent / 100.0, direction, engine)
with curve_left:
    _show(charts.curve_chart(cells_curve, "cells_per_guide", cells_name, ylabel=f"Genes reaching ≥{target_power * 100:.0f}% power",
                             unit=cells_lc, log_x=True, current_x=cells_per_guide, noun="genes"))
    st.caption(f"Share of this locus's nearby genes meeting the target as {cells_lc} change; depth held at {expected_counts_per_cell:,.0f} UMIs per cell.")
with curve_right:
    _show(charts.curve_chart(depth_curve, "depth_multiplier", "Sequencing depth (UMIs per cell)",
                             ylabel=f"Genes reaching ≥{target_power * 100:.0f}% power", unit="UMIs per cell",
                             x_scale=reference_depth, current_x=expected_counts_per_cell, noun="genes"))
    st.caption(f"Share of this locus's nearby genes meeting the target as depth changes; {cells_lc} held at {cells_per_guide:,}.")

# ---- 3. the whole screen (all enhancers), for context ---------------------------------------------------
st.markdown("### The whole screen, for context")
st.caption("Everything below summarises all enhancers of the screen, not only the locus above.")
pairs_args = dict(reference=eligible_reference, window_bp=window_bp, effect_percent=float(effect_percent),
                  cells_per_guide=int(cells_per_guide), depth_multiplier=float(depth_multiplier), target_power=target_power,
                  min_detection_fraction=min_detection_percent / 100.0, direction=direction)
if st.toggle("Show how many enhancer–gene pairs of the whole screen meet the target (takes a few seconds)",
             key="a1_whole_screen"):
    all_pairs = evaluate_all_pairs(**pairs_args, model=engine)
    o1, o2, o3, o4, o5 = st.columns(5)
    o1.metric("Eligible enhancers", f"{eligible_reference['element'].nunique():,}")
    o2.metric("Annotated genes", f"{eligible_reference['gene'].nunique():,}")
    o3.metric("In fitted baseline", f"{eligible_reference.loc[eligible_reference['in_baseline'].eq(True), 'gene'].nunique():,}"
              if "in_baseline" in eligible_reference else f"{eligible_reference['gene'].nunique():,}")
    o4.metric(f"Cis pairs within {window_kb:,} kb", f"{len(all_pairs):,}")
    o5.metric("Median reference expression", f"{pd.to_numeric(all_pairs['reference_expression'], errors='coerce').median():.2f}" if len(all_pairs) else "—")
    if len(all_pairs) and all_pairs["status"].isin(EVALUATED).any():
        frac = all_pairs.loc[all_pairs["status"].isin(EVALUATED), "powered"].mean()
        st.markdown(f"**{100 * frac:.1f}% of {int(all_pairs['status'].isin(EVALUATED).sum()):,} evaluated cis pairs of the "
                    f"whole screen reach ≥{target_power_percent}% power for a {effect_percent}% {direction}.**")
    ov1, ov2, ov3 = st.columns(3, gap="large")
    with ov1:
        cdf = overview_vs_cells(pairs_args, cell_grid, engine)
        cdf["n_powered"] = (cdf["fraction_powered"] * cdf["n_evaluable"]).round()
        _show(charts.curve_chart(cdf, "cells_per_guide", cells_name, ylabel=f"Pairs reaching ≥{target_power_percent}% power",
                                 unit=cells_lc, log_x=True, current_x=cells_per_guide, noun="pairs"))
        st.caption(f"All cis pairs of the screen vs {cells_lc}.")
    with ov2:
        egrid = np.geomspace(max(1e-3, float(np.exp(support["baseline_log_mean"][0]))), float(np.exp(support["baseline_log_mean"][1])), 60)
        expr_curves = {float(e): power_vs_expression(egrid, e, cells_per_guide, depth_multiplier, direction, engine) for e in EFFECT_CHOICES}
        _show(charts.effect_curves_chart(expr_curves, "reference_expression", "Model baseline exp(β₀) (counts per cell at the mean library size)",
                                         y_col="power", ylabel="Power", unit="counts/cell", log_x=True, target_power=target_power,
                                         direction=direction, markers=False))
        st.caption("Power along the model's expression axis, exp(β₀). A gene's mean UMIs per cell is about 16 % higher in the median.")
    with ov3:
        edf = overview_vs_effect(pairs_args, EFFECT_CHOICES, engine)
        edf["n_powered"] = (edf["fraction_powered"] * edf["n_evaluable"]).round()
        _show(charts.effect_overview_chart(edf, ylabel=f"Pairs reaching ≥{target_power_percent}% power", direction=direction))
        st.caption("All cis pairs of the screen at each simulated effect size.")
    gene_table = significant_pairs_per_gene(all_pairs)
    if not gene_table.empty:
        st.markdown("**Candidate and powered pairs by gene (whole screen)**")
        st.dataframe(gene_table.rename(columns={
            "gene_symbol": "Gene", "gene": "Stable gene ID", "reference_expression": "Reference expression",
            "n_pairs": "Candidate pairs", "n_powered": "Pairs ≥ target power", "expected_significant": "Expected significant pairs"})
            .style.format({"Reference expression": "{:.3f}", "Expected significant pairs": "{:.2f}"}),
            width="stretch", hide_index=True, height=300)
        st.download_button("Download gene-level results, whole screen (CSV)", gene_table.to_csv(index=False).encode("utf-8"),
                           file_name="locus_power_whole_screen_by_gene.csv", mime="text/csv")

fig6_dir = Path(env("FIG6_ARTIFACTS", _APP_ROOT / "artifacts"))
if allgene.available(fig6_dir):
    with st.expander("Why some genes are hard to detect: power of every gene in simulated screens", expanded=False):
        ag = _load_allgene(str(fig6_dir), allgene.signature(fig6_dir))
        prov = ag["provenance"]
        points = allgene.design_points(ag["summary"])
        try:
            mean_umis = fig6.reference_screen(_load_fig6(str(fig6_dir), fig6.signature(fig6_dir))["provenance"],
                                              "gasperini_cis")["mean_umis_per_cell"]
        except (KeyError, FileNotFoundError):
            mean_umis = float(reference_depth)
        cells6, depth6 = st.selectbox(
            "Simulated design", points, index=points.index((500, 1.0)) if (500, 1.0) in points else 0, key="a1_allgene_point",
            format_func=lambda p: fig6.design_label(p[0], p[1] * mean_umis, "cells per guide"),
            help="Cells per guide and sequencing depth (UMIs per cell) of the simulated screens.")
        at = allgene.genes_at(ag["genes"], cells6, depth6)
        share = allgene.fraction_at_least(at, target_power)
        reps = int(at["replicates"].max())
        left6, right6 = st.columns(2, gap="large")
        with left6:
            st.markdown("**Power vs expression**")
            _show(charts.expression_theta_chart(at, allgene.power_by_expression(at), target_power=target_power,
                                                y_col="gene_power", ylabel=f"Power over {reps} simulated screens"))
        with right6:
            st.markdown(f"**{share:.1%} of genes reach {target_power_percent} % power**")
            _show(charts.cumulative_power_chart(allgene.cumulative_power(at), target_power=target_power, share_at_target=share))
        st.caption(
            f"All {len(at):,} genes of the Gasperini fit, each given a true 35 % decrease by one enhancer (2 guides) in "
            f"simulated screens with {prov.get('n_controls', 10000):,} control cells; power = share of {reps} screens in which "
            f"PerTurbo's p-value reached the real screen's significance cutoff (p ≤ {float(prov['p_cutoff']):.2g}, the "
            "cutoff at 10 % FDR among its candidate pairs). Left: power rises with expression; colour is "
            "the gene's dispersion θ, and noisier genes (low θ) are harder to detect at the same expression. Right: "
            "genes ranked from most to least detectable; the dashed line marks the share at the target power.")
elif fig6.available(fig6_dir):
    with st.expander("Why some genes are hard to detect: power vs gene expression in simulated screens", expanded=False):
        f6 = _load_fig6(str(fig6_dir), fig6.signature(fig6_dir))
        points = fig6.grid_points(f6["grid"], "gasperini_cis")
        default_point = points.index((500, 1.0)) if (500, 1.0) in points else 0
        try:
            mean_umis = fig6.reference_screen(f6["provenance"], "gasperini_cis")["mean_umis_per_cell"]
        except KeyError:
            mean_umis = float(reference_depth)
        cells6, depth6 = st.selectbox(
            "Simulated design", points, index=default_point, key="a1_fig6_point",
            format_func=lambda p: fig6.design_label(p[0], p[1] * mean_umis, "cells per guide"),
            help="The designs simulated for the enhancer screen (see Analysis 3). UMIs per cell is the sequencing depth.")
        at = fig6.pairs_at(f6["pairs"], "gasperini_cis", cells6, depth6)
        _show(charts.expression_theta_chart(at, fig6.power_by_expression(at), target_power=target_power))
        row6 = fig6.point_summary(f6["grid"], "gasperini_cis", cells6, depth6)
        st.caption(
            f"Each dot is one of {len(at):,} enhancer–gene pairs given a true 35 % decrease in simulated copies of the "
            f"Gasperini screen; its height is the share of {int(row6['replicates'])} simulated screens in which PerTurbo "
            "found it (10 % FDR). Power rises with the gene's expression (x axis). Colour is the gene's dispersion θ: "
            "at the same expression, noisier genes (low θ) are harder to detect. This is the screen-wide simulation of "
            "Analysis 3, shown here for context; the locus numbers above come from the calculator's "
            "power model.")

# ---- save this analysis (meeting 2 Dec, D14) ------------------------------------------------------------
report.settings(
    fitted_screen=dataset, baseline=Path(baseline_path).name, locus_type=locus_type, locus=str(element),
    window_kb=int(window_kb), genome_build=genome_build_used,
    design={"preset": design.preset, "cells_per_guide": int(cells_per_guide), "depth_multiplier": float(depth_multiplier),
            "umis_per_cell": float(expected_counts_per_cell)},
    effect={"percent": int(effect_percent), "direction": direction}, target_power=target_power,
    min_detection_fraction=min_detection_percent / 100.0, observed_results=observed_source or "none",
    observed_q_threshold=float(observed_threshold), power_model=SIMULATION_LABELS[family],
    power_definition=power_definition("gasperini"))
download_box(report, f"cis_power_{str(element).replace(':', '_')}_c{int(cells_per_guide)}")
