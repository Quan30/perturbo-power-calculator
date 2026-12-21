import pandas as pd
import numpy as np
from utils_analysis.analysis3 import available_pairs, pair_design_curves


def test_pair_picker_and_design_curves_keep_unfinished_simulations_blank():
    rows = []
    for pair, element, gene in [("a", "enhancer-A", "GENE1"), ("b", "enhancer-B", "GENE2")]:
        for cells, depth, reps, detected in [(100, 1.0, 30, 24), (200, 1.0, 0, 0), (100, 2.0, 30, 28)]:
            rows.append({"dataset": "Gasperini", "mode": "cis", "pair_id": pair,
                         "element": element, "gene": gene, "gene_symbol": gene,
                         "baseline_expression": 2., "effect_percent": 25.,
                         "cells_per_guide": cells, "depth_multiplier": depth,
                         "n_detected": detected, "n_replicates": reps,
                         "empirical_power": detected / reps if reps else float("nan")})
    frame = pd.DataFrame(rows)
    assert available_pairs(frame, "Gasperini", "cis")["pair_id"].tolist() == ["a", "b"]
    cells_curve, depth_curve = pair_design_curves(frame, "a", "Gasperini", "cis", 25., 1., 100)
    assert len(cells_curve) == 2 and len(depth_curve) == 2
    assert pd.isna(cells_curve.loc[cells_curve["cells_per_guide"] == 200, "empirical_power"].iloc[0])
    assert depth_curve.loc[depth_curve["depth_multiplier"] == 2., "empirical_power"].iloc[0] == 28 / 30


from pathlib import Path

import pytest

from utils_analysis.analysis3 import (
    available_dataset_modes,
    available_directions,
    default_cells_per_group,
    filter_pair_power,
    filter_pairs,
    load_default_analysis3,
    summarize_detection_by_expression_decile,
    summarize_power_by_expression_decile,
    validate_analysis3_artifact,
)

ARTIFACTS = Path(__file__).resolve().parents[1] / "artifacts"


def _rows(direction=None, power=0.5):
    rows = []
    for d in ([direction] if direction else [None]):
        row = {"dataset": "D", "mode": "m", "pair_id": "p", "element": "e", "gene": "g", "gene_symbol": "g",
               "baseline_expression": 1.0, "effect_percent": 25.0, "cells_per_guide": 100, "depth_multiplier": 1.0,
               "n_detected": 5, "n_replicates": 10, "empirical_power": power}
        if d:
            row["direction"] = d
        rows.append(row)
    return rows


def test_missing_direction_is_treated_as_decrease():
    frame = validate_analysis3_artifact(pd.DataFrame(_rows()))
    assert frame["direction"].tolist() == ["decrease"]
    assert available_directions(frame) == ["decrease"]


def test_direction_column_accepted_and_filters():
    frame = pd.DataFrame(_rows("decrease") + _rows("increase", power=0.5))
    out = validate_analysis3_artifact(frame)  # same pair id in both directions is not a duplicate
    kw = dict(dataset="D", mode="m", effect_percent=25.0, cells_per_guide=100, depth_multiplier=1.0)
    assert len(filter_pair_power(out, direction="increase", **kw)) == 1
    assert len(filter_pair_power(out, **kw)) == 2
    bad = frame.assign(direction="sideways")
    with pytest.raises(ValueError):
        validate_analysis3_artifact(bad)


def test_combined_default_artifacts_load_gasperini_first():
    bundle = load_default_analysis3(ARTIFACTS)
    power = bundle["power"]
    assert len(power) == 180 and set(power["direction"]) <= {"increase", "decrease"}
    datasets = [d for d, _ in available_dataset_modes(power)]
    assert datasets[0].startswith("Gasperini-like") and datasets[1].startswith("Replogle-like")
    assert len(bundle["pairs"]) == 3600 + 18000
    assert set(bundle["calibration"]["dataset"]) == set(datasets)
    rep = datasets[1]
    assert default_cells_per_group(power, rep) == 100
    assert default_cells_per_group(power.iloc[0:0], rep) == 100  # fallback
    kw = dict(dataset=rep, effect_percent=25.0, cells_per_guide=100, depth_multiplier=1.0)
    assert len(filter_pairs(bundle["pairs"], direction="decrease", **kw)) == 200
    assert len(filter_pairs(bundle["pairs"], direction="increase", **kw)) in (0, 200)


def test_qcut_decile_labels_are_one_to_n_and_keep_ties_together():
    frame = pd.DataFrame({"baseline_expression": [1.0] * 5 + [2.0] * 5 + list(range(3, 13)),
                          "empirical_power": [0.9] * 20})
    out = summarize_power_by_expression_decile(frame, 0.8, n_bins=10)
    assert out["expression_bin"].tolist() == [str(i) for i in range(1, len(out) + 1)]
    assert out["n_pairs"].sum() == 20
    for expression in (1.0, 2.0):  # tied values share exactly one bin
        assert ((out["expression_min"] <= expression) & (out["expression_max"] >= expression)).sum() == 1
    distinct = pd.DataFrame({"baseline_expression": np.arange(1.0, 21.0), "empirical_power": [0.9] * 20})
    assert summarize_power_by_expression_decile(distinct, 0.8, n_bins=10)["n_pairs"].tolist() == [2] * 10
    pairs = pd.DataFrame({"baseline_log_mean": np.log(np.arange(1, 21)), "detected": [False] * 10 + [True] * 10})
    det = summarize_detection_by_expression_decile(pairs, n_bins=10)
    assert det["expression_bin"].tolist() == [str(i) for i in range(1, 11)]
    assert det["detection_rate"].iloc[0] == 0 and det["detection_rate"].iloc[-1] == 1
