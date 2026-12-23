import numpy as np
import pandas as pd
import pytest

from utils_analysis.analysis1 import (
    evaluate_all_pairs, evaluate_cis_element, fraction_powered_vs_cells, fraction_powered_vs_depth,
    gene_power_curves, overview_vs_cells, overview_vs_effect, select_variant_nearby,
    significant_pairs_per_gene, summarize_cis_power,
)
from utils_analysis.power import percent_change_to_lfc


def test_increase_decrease_have_correct_signed_log_change():
    assert percent_change_to_lfc(25, "decrease") == pytest.approx(np.log(.75))
    assert percent_change_to_lfc(25, "increase") == pytest.approx(np.log(1.25))


def test_variant_uses_only_same_chromosome_and_unique_genes():
    reference = pd.DataFrame({"gene": ["A", "A", "B"], "gene_chr": ["chr1", "chr1", "chr2"],
                              "gene_position": [1050, 1050, 1050], "element": ["E1", "E2", "E3"]})
    found = select_variant_nearby(reference, "chr1", 1000, 100, reference_build="GRCh38", variant_build="GRCh38")
    assert found.gene.tolist() == ["A"]
    assert found.distance_bp.iloc[0] == 50


def test_variant_rejects_build_mismatch():
    with pytest.raises(ValueError, match="genome build"):
        select_variant_nearby(pd.DataFrame(), "chr1", 1000, 100, reference_build="GRCh38", variant_build="GRCh37")


class FakeEngine:
    """Closed-form stand-in: power = 1 - exp(-n * mu * depth * |lfc| / 20)."""
    def power(self, baseline_mean, cells_per_arm, lfc, depth_multiplier=1.0, theta=None):
        mu, n, d, dep = np.broadcast_arrays(*(np.asarray(x, float) for x in (baseline_mean, cells_per_arm, lfc, depth_multiplier)))
        return 1 - np.exp(-n * mu * dep * np.abs(d) / 20)


def _reference():
    return pd.DataFrame({"element": ["E", "E", "F"], "gene": ["A", "B", "A"], "gene_symbol": ["GA", "GB", "GA"],
        "gene_chr": ["chr1"] * 3, "element_chr": ["chr1"] * 3,
        "distance_bp": [50, 60, 70], "fraction_cells_detected": [1., 1., 1.],
        "reference_expression": [10., .01, 10.]})


def test_gene_curves_are_specific_to_selected_gene():
    cells, depth = gene_power_curves(_reference(), "E", "A", np.array([100, 200]),
                                    np.array([.5, 1.]), 25, "decrease", 200, 1., model=FakeEngine())
    assert len(cells) == len(depth) == 2
    assert cells.power.iloc[1] > cells.power.iloc[0]
    expected = 1 - np.exp(-100 * 10 * abs(np.log(.75)) / 20)
    assert cells.power.iloc[0] == pytest.approx(expected)


def test_evaluate_cis_element_uses_engine_and_drops_calibration_columns():
    out = evaluate_cis_element(_reference(), "E", 1000, 25, 100, 1., .8, model=FakeEngine())
    assert {"power", "powered"} <= set(out.columns)
    assert not {"analytical_power", "raw_analytical_power"} & set(out.columns)
    assert out.set_index("gene").powered.to_dict() == {"A": True, "B": False}
    summary = summarize_cis_power(out, .8)
    assert summary["n_powered"] == 1 and summary["n_evaluable"] == 2


def test_overview_and_gene_level_cover_all_elements():
    args = dict(reference=_reference(), window_bp=1000, effect_percent=25, cells_per_guide=100,
                depth_multiplier=1., target_power=.8)
    pairs = evaluate_all_pairs(**args, model=FakeEngine())
    assert len(pairs) == 3
    genes = significant_pairs_per_gene(pairs).set_index("gene")
    assert genes.loc["A", "n_pairs"] == 2 and genes.loc["A", "n_powered"] == 2
    assert genes.loc["B", "n_powered"] == 0
    cells = overview_vs_cells(args, [10, 1000], FakeEngine())
    assert cells.fraction_powered.iloc[1] >= cells.fraction_powered.iloc[0]
    eff = overview_vs_effect(args, [10, 50], FakeEngine())
    assert eff.mean_power.iloc[1] > eff.mean_power.iloc[0]


def test_fraction_powered_curves_accept_engine():
    curve = fraction_powered_vs_cells(_reference(), "E", 1000, 25, [1, 1000], 1., .8, model=FakeEngine())
    assert curve.n_powered.tolist() == [0, 1]
    depth = fraction_powered_vs_depth(_reference(), "E", 1000, 25, 100, [.5, 2.], .8, model=FakeEngine())
    assert len(depth) == 2


def test_default_engine_family_inference_and_env_override(tmp_path, monkeypatch):
    from utils_analysis import engines
    assert engines.normalize_family("replogle_baseline_params.npz") == "replogle"
    assert engines.normalize_family("cis") == "gasperini"
    assert engines.normalize_family("trans") == "replogle"
    assert engines.normalize_family("custom.npz", "replogle") == "replogle"
    assert engines.normalize_family("custom.npz") == "gasperini"
    with pytest.raises(ValueError):
        engines.default_engine("mystery")
    seen = {}
    monkeypatch.setattr(engines.EmpiricalPowerModel, "from_parquet",
                        classmethod(lambda cls, path, label="": seen.setdefault("p", (str(path), label)) or "m"))
    for name in ("g.parquet", "r.parquet"):
        (tmp_path / name).touch()                     # a user's own tables must exist: no silent fallback
    monkeypatch.setenv("PERTURBO_CALC_" + engines.ENV_GASPERINI, str(tmp_path / "g.parquet"))
    monkeypatch.setenv("PERTURBO_CALC_" + engines.ENV_REPLOGLE, str(tmp_path / "r.parquet"))
    engines.default_engine("cis")
    assert seen["p"][0] == str(tmp_path / "g.parquet")
    seen.clear()
    engines.default_engine("trans")
    assert seen["p"][0] == str(tmp_path / "r.parquet")


def test_default_engine_loads_bundled_artifacts():
    from utils_analysis.engines import default_engine
    # Gasperini: rc13 all-gene simulations; Replogle: rc12 GWPS regulon simulations
    for fam, cells in (("gasperini", (50, 2000)), ("replogle", (50, 800))):
        m = default_engine(fam)
        assert m.support["cells"] == cells
        assert 0 <= float(m.power(1.0, cells[0], np.log(.5), 1.0)) <= 1
    rep = default_engine("replogle")
    assert rep.support["depth"] == (0.5, 2.0)
    # monotone: more cells, deeper sequencing, larger effects and higher expression never lower power
    p = rep.power(np.array([0.5, 0.5, 0.5, 2.0]), np.array([100, 400, 400, 400]), np.log(0.65),
                  np.array([1.0, 1.0, 2.0, 2.0]))
    assert np.all(np.diff(p) >= -1e-9) and p[-1] > p[0]
