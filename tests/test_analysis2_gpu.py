import numpy as np
import pandas as pd
import pytest

from utils_analysis.analysis2 import (
    baseline_expression_overview, evaluate_target_program, fraction_powered_program_vs_cells,
    fraction_powered_program_vs_depth, summarize_power_by_expression_bins,
)


def test_baseline_expression_overview_counts_and_nonfinite_values():
    reference = pd.DataFrame({
        "gene_id": ["a", "b", "c", "d"],
        "reference_expression": [0, 1.5, 20.0, float("nan")],
    })
    overview = baseline_expression_overview(reference)
    assert overview["n_genes"] == 4
    assert overview["n_evaluable"] == 3
    assert overview["n_expressed"] == 2
    assert overview["median_expression"] == 1.5


class FakeEngine:
    def power(self, baseline_mean, cells_per_arm, lfc, depth_multiplier=1.0, theta=None):
        mu, n, d, dep = np.broadcast_arrays(*(np.asarray(x, float) for x in (baseline_mean, cells_per_arm, lfc, depth_multiplier)))
        return 1 - np.exp(-n * mu * dep * np.abs(d) / 20)


def _matched():
    return pd.DataFrame({
        "gene_id": ["g1", "g2", "g3"], "gene_symbol": ["G1", "G2", "G3"],
        "reference_expression": [5.0, 0.05, 0.5],
    })


def test_target_program_uses_engine_power():
    result = evaluate_target_program(_matched(), 50, 100, 1.0, 0.9, min_reference_expression=0.0, model=FakeEngine())
    expected = 1 - np.exp(-100 * np.array([5.0, 0.05, 0.5]) * abs(np.log(0.5)) / 20)
    assert result["power"].to_numpy() == pytest.approx(expected)
    assert "analytical_power" not in result.columns and "raw_analytical_power" not in result.columns
    assert result["powered"].tolist() == [True, False, False]


def test_min_expression_filter_default_is_point_one_and_is_applied():
    default = evaluate_target_program(_matched(), 50, 100, 1.0, 0.8, model=FakeEngine())
    assert default.gene_id.tolist() == ["g1", "g3"]
    strict = evaluate_target_program(_matched(), 50, 100, 1.0, 0.8, min_reference_expression=1.0, model=FakeEngine())
    assert strict.gene_id.tolist() == ["g1"]
    none = evaluate_target_program(_matched(), 50, 100, 1.0, 0.8, min_reference_expression=100, model=FakeEngine())
    assert none.empty and "power" in none.columns


def test_direction_and_program_curves():
    up = evaluate_target_program(_matched(), 50, 100, 1.0, 0.8, direction="increase", model=FakeEngine())
    assert (up.lfc > 0).all()
    cells = fraction_powered_program_vs_cells(_matched(), 50, [10, 1000], 1.0, 0.8, model=FakeEngine())
    assert cells.n_evaluable.tolist() == [2, 2] and cells.n_powered.iloc[1] == 2
    depth = fraction_powered_program_vs_depth(_matched(), 50, 100, [0.5, 2.0], 0.8, model=FakeEngine())
    assert depth.n_powered.iloc[1] >= depth.n_powered.iloc[0]
    bins = summarize_power_by_expression_bins(evaluate_target_program(
        _matched(), 50, 1000, 1.0, 0.8, min_reference_expression=0.0, model=FakeEngine()), 0.8)
    assert bins.n_targets.sum() == 3
