"""Figure 6d/6e from the all-gene simulations: reader, cumulative curve, chart, and the Analysis 1 section."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from services import charts
from utils_analysis import allgene

ROOT = Path(__file__).resolve().parents[1]


def _artifacts(folder: Path, n_genes: int = 400) -> Path:
    rng = np.random.default_rng(0)
    rows = []
    for cells, depth in [(100, 1.0), (500, 1.0), (500, 2.0)]:
        expression = np.exp(rng.normal(-1, 2, n_genes))
        power = np.clip(expression / (expression + 2.0) * cells / 500, 0, 1)
        detections = np.round(power * 50).astype(int)
        rows.append(pd.DataFrame({"cells_level": cells, "depth": depth, "gene_id": [f"ENSG{i:05d}" for i in range(n_genes)],
                                  "gene_symbol": [f"G{i}" for i in range(n_genes)], "gene_power": detections / 50,
                                  "detections": detections, "replicates": 50, "population_mean_umis": expression,
                                  "baseline_log_mean": np.log(expression), "baseline_theta": rng.gamma(2, 2, n_genes)}))
    genes = pd.concat(rows, ignore_index=True)
    genes.to_parquet(folder / allgene.FILES["genes"], index=False)
    genes.groupby(["cells_level", "depth"], as_index=False).agg(mean_gene_power=("gene_power", "mean"), replicates=("replicates", "max")) \
        .to_csv(folder / allgene.FILES["summary"], index=False)
    (folder / allgene.FILES["provenance"]).write_text(json.dumps({"p_cutoff": 2.5e-5, "n_controls": 10000, "n_genes": n_genes}))
    return folder


def test_reader_and_cumulative_curve(tmp_path):
    data = allgene.load(_artifacts(tmp_path))
    assert allgene.available(tmp_path) and allgene.design_points(data["summary"])[0] == (100, 1.0)
    at = allgene.genes_at(data["genes"], 500, 1.0)
    curve = allgene.cumulative_power(at)
    assert len(curve) == len(at) and curve["gene_power"].is_monotonic_decreasing
    assert curve["fraction_of_genes"].iloc[-1] == pytest.approx(1.0)
    share = allgene.fraction_at_least(at, 0.8)
    # the curve crosses the target where the share of genes at >= 80 % power ends
    assert curve.loc[curve["gene_power"] >= 0.8, "fraction_of_genes"].max() == pytest.approx(share)
    binned = allgene.power_by_expression(at)
    assert binned["pair_power"].iloc[-1] > binned["pair_power"].iloc[0]
    with pytest.raises(ValueError):
        allgene.genes_at(data["genes"], 2000, 1.0)


def test_charts(tmp_path):
    at = allgene.genes_at(allgene.load(_artifacts(tmp_path, 3000))["genes"], 500, 1.0)
    fig = charts.expression_theta_chart(at, allgene.power_by_expression(at), target_power=0.8, y_col="gene_power",
                                        ylabel="Power over 50 simulated screens")
    assert fig.data[0].type == "scattergl"          # 3,000 points: WebGL
    cum = charts.cumulative_power_chart(allgene.cumulative_power(at), target_power=0.8, share_at_target=0.4)
    assert any("40.0% of genes" in a.text for a in cum.layout.annotations)


def test_analysis1_shows_6d_and_6e_when_the_all_gene_run_is_exported(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest
    for f in (ROOT / "artifacts").glob("fig6_rc12_*"):
        (tmp_path / f.name).symlink_to(f)
    _artifacts(tmp_path)
    monkeypatch.setenv("CORTADO_FIG6_ARTIFACTS", str(tmp_path))
    app = AppTest.from_file(str(ROOT / "pages" / "analysis1_cis_power.py"), default_timeout=300).run()
    assert not app.exception
    assert any(e.label.startswith("Why some genes are hard to detect: power of every gene") for e in app.expander)
    assert any("of genes reach 80 % power" in m.value for m in app.markdown)
    assert any("All 400 genes of the Gasperini fit" in c.value for c in app.caption)


def test_bundled_figure_6d_6e_run():
    """The bundled all-gene run (rc13 39462f9): every Gasperini gene, 50 copies, calibrated nulls."""
    folder = ROOT / "artifacts"
    if not allgene.available(folder):
        pytest.skip("all-gene artifacts not bundled")
    ag = allgene.load(folder)
    summary = ag["summary"]
    assert set(summary["replicates"]) == {50} and set(summary["n_genes"]) == {13135}
    assert summary["null_fpr_p05"].between(0.04, 0.06).all()
    assert (summary["null_rate_at_cutoff"] <= 1.2 * summary["p_cutoff"]).all()
    at = allgene.genes_at(ag["genes"], 500, 1.0)
    assert len(at) == 13135 and allgene.fraction_at_least(at, 0.8) == pytest.approx(0.5547, abs=5e-4)
    one_x = summary.loc[summary["depth"].eq(1.0)].sort_values("cells_level")["mean_gene_power"]
    assert one_x.is_monotonic_increasing
    assert "39462f9" in ag["provenance"]["perturbo"]


def test_analysis1_engine_is_trained_on_the_all_gene_runs_and_validated():
    """Analysis 1 power model: rc13 all-gene runs, held-out checks and the Figure 6d/6e run it never saw."""
    from utils_analysis.empirical_power import EmpiricalPowerModel
    from utils_analysis.engines import default_engine, engine_provenance
    prov = json.loads((ROOT / "artifacts" / "engine_rc12_gasperini_provenance.json").read_text())
    assert "39462f9" in prov["perturbo"] and prov["genes"] == 13135 and len(prov["runs"]) == 6
    for key in ("holdout", "holdout_depth", "holdout_effect"):
        assert prov[key]["n_outside_support"] == 0 and prov[key]["design_mean_abs_error"] < 0.025
    at500 = next(d for d in prov["figure_6de_check"]["designs"] if d["cells_per_guide"] == 500 and d["depth"] == 1.0)
    assert abs(at500["mean_power_model"] - at500["mean_power_simulated"]) < 0.02
    assert abs(at500["share_ge_80_model"] - at500["share_ge_80_simulated"]) < 0.04
    assert engine_provenance("gasperini")["training_table"] == "engine_rc12_gasperini_pairs.parquet"
    model = default_engine("gasperini")
    assert model.p_cutoff == pytest.approx(8.39e-4, rel=1e-3) and model.support["cells"] == (50, 2000)
    # every fitted gene has an estimate (the extreme genes are their own expression groups)
    genes = pd.read_parquet(ROOT / "artifacts" / "allgene_rc12_gene_power.parquet").drop_duplicates("gene_id")
    assert np.isfinite(model.power(np.exp(genes["baseline_log_mean"]), 200, np.log(0.75), 1.0)).all()
    # the signal-slope interpolation is exact at the simulated effects and monotone between them
    table = pd.read_parquet(ROOT / "artifacts" / "engine_rc12_gasperini_pairs.parquet")
    linear = EmpiricalPowerModel.from_pairs(table.drop(columns=["p_cutoff"]), "linear")
    mu = np.exp(np.linspace(-3, 1, 9))
    for lfc in (np.log(0.9), np.log(0.75), np.log(0.5)):
        assert np.allclose(model.power(mu, 200, lfc, 1.0), linear.power(mu, 200, lfc, 1.0), atol=1e-4)
    p = model.power(0.3, 200, -np.linspace(0.11, 0.69, 30), 1.0)
    assert np.all(np.diff(p) >= -1e-9)
