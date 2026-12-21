"""Audit fixes H3, H6, L3 and completion-plan outputs C6 (Analysis 1 locus) and C7 (Analysis 2 program)."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from test_perturbo_bundle import _write_bundle
from utils_analysis.analysis1 import (
    evaluate_cis_element, locus_download_table, locus_status_breakdown, summarize_cis_power,
)
from utils_analysis.analysis2 import evaluate_target_program, observed_recovery, summarize_target_program
from utils_analysis.observed import standardize_observed_results
from utils_analysis.perturbo_bundle import read_perturbo_bundle
from utils_analysis.reference_data import (
    GASPERINI_GENOME_BUILD, load_gene_reference, reference_depth_counts,
)

ROOT = Path(__file__).resolve().parents[1]


class FakeEngine:
    """power = 1 - exp(-n mu |lfc| / 20); NaN for mu > 100 (stands in for 'outside the simulated range')."""
    def power(self, baseline_mean, cells_per_arm, lfc, depth_multiplier=1.0, theta=None):
        mu, n, d, dep = np.broadcast_arrays(*(np.asarray(x, float) for x in (baseline_mean, cells_per_arm, lfc, depth_multiplier)))
        out = 1 - np.exp(-n * mu * dep * np.abs(d) / 20)
        return np.where(mu > 100, np.nan, out)


# ---- H3: reference expression is the population mean, the engine stays on exp(beta_0) --------
def test_expression_reference_sidecar_sets_reference_but_not_engine_axis(tmp_path):
    folder = _write_bundle(tmp_path / "fit", extra={})
    np.savez(folder / "control_fit.npz", beta_0=np.log([1.0, 2.0, 5.0]), theta=[2.0, 3.0, 4.0],
             size_factors=np.zeros(7), covariate_coef=np.ones((1, 3)))
    # covariates and no sidecar: the mean is unknown, so exp(beta_0) is used and labelled
    frame = load_gene_reference(folder)
    assert np.allclose(frame.reference_expression, [1, 2, 5]) and "exp(beta_0) only" in frame.expression_basis.iloc[0]
    (folder / "expression_reference.csv").write_text(
        "gene_id,population_mean_umis,exp_beta_0\nENSG1,1.2,1\nENSG2,2.4,2\nENSG3,6.0,5\n")
    frame = load_gene_reference(folder)
    assert np.allclose(frame.reference_expression, [1.2, 2.4, 6.0])
    assert np.allclose(frame.engine_expression, [1, 2, 5])
    assert reference_depth_counts(folder) == pytest.approx(9.6)
    (folder / "expression_reference.csv").write_text("gene_id,population_mean_umis\nENSG2,1\nENSG1,1\nENSG3,1\n")
    with pytest.raises(ValueError, match="order"):
        read_perturbo_bundle(folder)


def test_without_covariates_population_mean_is_exact_from_size_factors(tmp_path):
    folder = _write_bundle(tmp_path / "fit")
    np.savez(folder / "control_fit.npz", beta_0=np.log([1.0, 2.0, 5.0]), theta=[2.0, 3.0, 4.0],
             size_factors=np.log([0.5, 2.0]))
    bundle = read_perturbo_bundle(folder)
    assert np.allclose(bundle.population_mean_umis, np.array([1.0, 2.0, 5.0]) * 1.25)


@pytest.mark.parametrize("name,ratio", [("gasperini_atscale_rc13", 1.16), ("replogle_gwps_rc13", 1.11)])
def test_bundled_rc12_baselines_carry_population_means(name, ratio):
    frame = load_gene_reference(ROOT / "baselines" / name)
    observed = np.median(frame.reference_expression / frame.engine_expression)
    assert observed == pytest.approx(ratio, abs=0.01)
    assert read_perturbo_bundle(ROOT / "baselines" / name).perturbo_version == "2.0.0rc13"


# ---- H6: bundled baselines are rc12 fits; the cortado baselines are gone -----------------------
def test_shipped_baselines_are_rc12_bundles_only():
    assert not list((ROOT / "baselines").glob("*.npz"))
    assert {p.name for p in (ROOT / "baselines").iterdir() if p.is_dir()} >= {"gasperini_atscale_rc13", "replogle_gwps_rc13"}


# ---- C6: absent / filtered / not estimated / evaluated genes at a locus -------------------------
def _locus():
    return pd.DataFrame({
        "element": ["E"] * 5, "element_chr": ["chr1"] * 5, "gene_chr": ["chr1"] * 5,
        "gene": ["A", "B", "C", "D", "F"], "gene_symbol": ["GA", "GB", "GC", "GD", "GF"],
        "distance_bp": [10, 20, 30, 40, 50],
        "in_baseline": [True, True, True, True, False],
        "reference_expression": [10.0, 0.01, 1.0, 500.0, np.nan],
        "engine_expression": [10.0, 0.01, 1.0, 500.0, np.nan],
        "fraction_cells_detected": [0.9, 0.9, 0.01, 0.9, np.nan],
    })


def test_locus_statuses_and_denominator():
    result = evaluate_cis_element(_locus(), "E", 1000, 25, 100, 1.0, 0.8, min_detection_fraction=0.05, model=FakeEngine())
    assert result.set_index("gene").status.to_dict() == {
        "A": "powered", "B": "below_target", "C": "filtered_detection", "D": "outside_simulated_range", "F": "absent"}
    summary = summarize_cis_power(result, 0.8)
    assert (summary["n_nearby"], summary["n_absent"], summary["n_filtered"], summary["n_not_estimated"]) == (5, 1, 1, 1)
    assert summary["n_evaluable"] == 2 and summary["n_powered"] == 1 and summary["fraction_powered"] == 0.5
    breakdown = locus_status_breakdown(result, 0.8).set_index("status")
    assert breakdown.n_genes.sum() == 5 and breakdown.loc["absent", "genes"] == "GF"
    download = locus_download_table(result, {"genome_build": GASPERINI_GENOME_BUILD, "window_bp": 1000})
    assert (download.genome_build == "GRCh37").all() and download.status_label.notna().all()


def test_detection_filter_off_keeps_genes_without_detection_data():
    frame = _locus().assign(fraction_cells_detected=np.nan)
    result = evaluate_cis_element(frame, "E", 1000, 25, 100, 1.0, 0.8, model=FakeEngine())
    assert "filtered_detection" not in set(result.status)


def test_gasperini_reference_keeps_genes_missing_from_the_baseline():
    from utils_analysis.reference_data import build_gasperini_cis_reference
    reference = build_gasperini_cis_reference(
        ROOT / "artifacts" / "GSE120861_gene_gRNAgroup_pair_table.at_scale.txt.gz",
        ROOT / "baselines" / "gasperini_atscale_rc13", ROOT / "artifacts" / "gene_detection_summary.parquet")
    assert reference.in_baseline.any()
    assert reference.loc[~reference.in_baseline, "reference_expression"].isna().all()


# ---- C7: annotated / represented / eligible counts, separate metrics, observed layer -----------
def _matched():
    return pd.DataFrame({"gene_id": ["g1", "g2", "g3", "g4"], "gene_symbol": ["G1", "G2", "G3", "G4"],
                         "reference_expression": [5.0, 0.05, 0.5, 500.0]})


def test_program_counts_and_metrics_are_reported_separately():
    result = evaluate_target_program(_matched(), 50, 100, 1.0, 0.9, model=FakeEngine())  # g3 power 0.82
    assert result.set_index("gene_id").status.to_dict() == {"g1": "powered", "g3": "below_target", "g4": "outside_simulated_range"}
    summary = summarize_target_program(result, 0.9, n_requested=6, n_matched_before_filter=4, n_unmatched=2, n_ambiguous=0)
    assert (summary["n_annotated"], summary["n_represented"], summary["n_eligible"]) == (6, 4, 2)
    assert summary["n_not_estimated"] == 1 and summary["fraction_powered"] == 0.5
    power = result.power.dropna().to_numpy()
    assert summary["mean_power"] == pytest.approx(power.mean()) and summary["median_power"] == pytest.approx(np.median(power))


def test_observed_recovery_uses_rc12_columns_and_eligible_denominator():
    result = evaluate_target_program(_matched(), 50, 100, 1.0, 0.8, model=FakeEngine())
    observed = pd.DataFrame({"element": ["TF1", "TF1", "TF2"], "gene": ["g1", "G3", "g1"],
                             "crt_saddlepoint_q_value": [0.01, 0.5, 0.01], "posterior_mean": [np.nan] * 3})
    per_target, recovery = observed_recovery(result, observed, "TF1", 0.1)
    assert recovery["n_eligible"] == 2 and recovery["n_with_observed_result"] == 2 and recovery["n_called"] == 1
    assert recovery["q_source"] == "crt_saddlepoint_q_value"
    assert per_target.set_index("gene_id").observed_called.to_dict() == {"g1": True, "g3": False}


# ---- L3: rc12 and Cortado observed-result columns ---------------------------------------------
def test_observed_results_accept_rc12_and_cortado_columns():
    rc12 = pd.DataFrame({"element": ["E"], "gene": ["G"], "crt_q_value": [np.nan], "crt_saddlepoint_q_value": [0.02],
                         "posterior_mean": [np.nan], "laplace_mean": [np.nan]})
    out = standardize_observed_results(rc12)
    assert out.q_source.iloc[0] == "crt_saddlepoint_q_value" and np.isnan(out.effect_lfc.iloc[0])
    with pytest.raises(ValueError, match="crt-only"):
        standardize_observed_results(rc12, require_effect=True)
    research = pd.DataFrame({"target": ["E"], "gene": ["G"], "crt_parametric_q": [0.2], "laplace_mean": [-0.3]})
    out = standardize_observed_results(research, require_effect=True)
    assert out.element.iloc[0] == "E" and out.effect_lfc.iloc[0] == -0.3
    cortado = pd.DataFrame({"element": ["E", "F"], "gene": ["G", "G"], "empirical_fdr": [0.05, np.nan], "posterior_mean": [0.1, 0.2]})
    out = standardize_observed_results(cortado)
    assert len(out) == 1 and out.attrs["n_rows_without_q"] == 1
    with pytest.raises(ValueError, match="q-value column"):
        standardize_observed_results(pd.DataFrame({"element": ["E"], "gene": ["G"]}))


def test_observed_results_prefer_adjusted_q_over_perturbo_tail_probability():
    """Luca's review (16 Dec): PerTurbo's element helper writes an unadjusted two-sided tail probability as q_value;
    the importer must read the adjusted column (here q_global), not that one."""
    from scipy.stats import norm
    z = np.array([-2.0, 0.5, 1.2, -0.3])
    tail = 2 * norm.sf(np.abs(z))                                   # 0.0455, ...: PerTurbo's helper "q_value"
    mixed = pd.DataFrame({"element": ["E"] * 4, "gene": ["G1", "G2", "G3", "G4"], "loc": z * 0.1, "scale": [0.1] * 4,
                          "z_value": z, "q_value": tail, "q_global": [0.182, 0.6, 0.4, 0.8]})
    out = standardize_observed_results(mixed)
    assert out.q_source.iloc[0] == "q_global" and out.q_value.iloc[0] == pytest.approx(0.182)
    helper_only = mixed.drop(columns="q_global")
    with pytest.raises(ValueError, match="unadjusted posterior tail probability"):
        standardize_observed_results(helper_only)
    assert standardize_observed_results(mixed, q_column="q_global").q_source.iloc[0] == "q_global"
    with pytest.raises(ValueError, match="not in the observed results"):
        standardize_observed_results(mixed, q_column="q_cis")
    # the calculator's own exports: q_value is an adjusted CRT q-value and there is no z column
    own = pd.DataFrame({"element": ["E"], "gene": ["G"], "effect_lfc": [-0.3], "q_value": [0.04]})
    assert standardize_observed_results(own).q_source.iloc[0] == "q_value"


def test_analysis3_observed_helpers_read_rc12_output():
    from utils_analysis.analysis3 import observed_cis_effects_from_pair_table
    pair_table = pd.DataFrame({"gRNAgroup": ["E", "E"], "general_group": ["candidate", "candidate"], "ENSG.targetgene": ["G1", "G2"]})
    effects = pd.DataFrame({"element": ["E", "E"], "gene": ["G1", "G2"], "crt_saddlepoint_q_value": [0.01, 0.5],
                            "posterior_mean": [np.log(0.5), 0.0]})
    out = observed_cis_effects_from_pair_table(pair_table, effects, fdr_threshold=0.1)
    assert out.gene.tolist() == ["G1"] and out.observed_percent_change.iloc[0] == pytest.approx(-50.0)


# ---- pages render with the bundled rc12 baselines ----------------------------------------------
def test_analysis1_page_shows_locus_status_breakdown():
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file(str(ROOT / "pages" / "analysis1_cis_power.py"), default_timeout=300).run()
    assert not app.exception, app.exception
    labels = {m.label for m in app.metric}
    assert {"Annotated nearby", "Absent from fit", "Filtered", "Not estimated", "Evaluated"} <= labels
    next(r for r in app.sidebar.radio if r.label == "Start from").set_value("manual").run()   # the cells box is for designs set by hand
    cells = next(n for n in app.sidebar.number_input if n.label.startswith("Cells per"))
    assert (cells.min, cells.max) == (50, 2000)  # simulated range of the all-gene runs, no clipping


def test_analysis2_page_shows_annotated_represented_eligible():
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file(str(ROOT / "pages" / "analysis2_target_program.py"), default_timeout=300).run()
    assert not app.exception, app.exception
    labels = {m.label for m in app.metric}
    assert {"Annotated", "Represented", "Eligible", "Median per-target power", "Mean per-target power"} <= labels


# ---- L2: the expression filter acts on pairs, not on whole design points -----------------------
def test_design_power_from_pairs_reproduces_grids_and_filters_pairs():
    from utils_analysis.analysis3 import design_power_from_pairs, load_default_analysis3
    bundle = load_default_analysis3(ROOT / "artifacts")
    power, pairs = bundle["power"], bundle["pairs"]
    same = design_power_from_pairs(power, pairs, 0.0)
    assert np.array_equal(same["n_detected"].to_numpy(), power["n_detected"].to_numpy())
    assert np.array_equal(same["n_replicates"].to_numpy(), power["n_replicates"].to_numpy())
    assert np.allclose(same["empirical_power"], power["empirical_power"], equal_nan=True)
    strict = design_power_from_pairs(power, pairs, 1.0)
    assert len(strict) == len(power)
    assert (strict["n_replicates"] <= power["n_replicates"]).all() and (strict["n_replicates"] < power["n_replicates"]).any()
