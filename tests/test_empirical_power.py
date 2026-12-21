import inspect
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from utils_analysis.empirical_power import EmpiricalPowerModel, empirical_power_table

ART = Path(__file__).resolve().parent.parent / "artifacts"


def _truth(log_cells, log_depth, alfc, lmu):
    z = -9 + 0.9 * log_cells + 0.8 * log_depth + 4.0 * alfc + 0.8 * lmu + 0.5 * alfc * log_cells
    return 1 / (1 + np.exp(-z))


def synth(direction="decrease", n=60000, seed=0):
    rng = np.random.default_rng(seed)
    cells = rng.choice([100, 200, 500, 1000, 2000], n).astype(float)
    depth = rng.choice([0.5, 1.0, 2.0], n)
    pct = rng.choice([10, 25, 50], n).astype(float)
    sign = -1 if direction == "decrease" else 1
    lfc = np.log1p(sign * pct / 100)
    lmu = rng.normal(-1.0, 1.0, n)
    p = _truth(np.log(cells), np.log(depth), np.abs(lfc), lmu)
    return pd.DataFrame(dict(design_point=[f"{direction}{int(a)}_{int(c)}" for a, c in zip(pct, cells)],
                             lfc=lfc, effect_percent=pct, direction=direction, cells_per_guide=cells,
                             depth_multiplier=depth, baseline_log_mean=lmu, tested=True,
                             detected=rng.random(n) < p))


@pytest.fixture(scope="module")
def model():
    return EmpiricalPowerModel.from_pairs(pd.concat([synth("decrease"), synth("increase", seed=1)]), "synthetic")


def test_recovers_known_logistic(model):
    rng = np.random.default_rng(5)
    cells = rng.choice([100, 500, 2000], 500).astype(float)
    depth = rng.choice([0.5, 1.0, 2.0], 500)
    lfc = np.log1p(-0.25 * np.ones(500))
    lmu = rng.normal(-1, 0.8, 500)
    pred = model.power(np.exp(lmu), cells, lfc, depth)
    true = _truth(np.log(cells), np.log(depth), np.abs(lfc), lmu)
    assert np.abs(pred - true).mean() < 0.02
    assert np.abs(pred - true).max() < 0.08


def test_monotone_in_cells_depth_lfc(model):
    mu = np.exp(-1.0)
    c = model.power(mu, np.array([100, 200, 500, 1000, 2000]), np.log(0.75), 1.0)
    d = model.power(mu, 500, np.log(0.75), np.array([0.5, 1.0, 2.0]))
    e = model.power(mu, 500, np.log1p(-np.array([0.1, 0.25, 0.5])), 1.0)
    for v in (c, d, e):
        assert np.all(np.diff(v) >= -1e-9) and np.all((v >= 0) & (v <= 1))


def test_broadcasting_and_signature(model):
    assert list(inspect.signature(model.power).parameters)[:4] == ["baseline_mean", "cells_per_arm", "lfc", "depth_multiplier"]
    assert "theta" in inspect.signature(model.power).parameters
    mu = np.array([0.1, 1.0])[:, None]
    n = np.array([200, 500, 1000])[None, :]
    got = model.power(mu, n, np.log(0.75), 1.0, theta=5.0)
    assert got.shape == (2, 3)
    assert model.power(0.5, 500, np.log(0.75)).shape == ()


def test_nan_outside_simulated_support_instead_of_clipping(model):
    """Audit H2: cells, depth and expression outside the simulated designs give no estimate."""
    (c_lo, c_hi), (d_lo, d_hi) = model.support["cells"], model.support["depth"]
    b_lo, b_hi = model.support["baseline_log_mean"]
    mu = np.exp((b_lo + b_hi) / 2)
    lfc = np.log(0.75)
    assert np.isfinite(model.power(mu, c_lo, lfc, d_lo)) and np.isfinite(model.power(mu, c_hi, lfc, d_hi))
    out = model.power([mu, mu, mu, mu, np.exp(b_lo - 1), np.exp(b_hi + 1)],
                      [c_lo / 2, c_hi * 2, 500, 500, 500, 500], lfc, [1.0, 1.0, d_lo / 2, d_hi * 2, 1.0, 1.0])
    assert np.isnan(out).all()
    status = model.support_status([mu, mu, mu, np.exp(b_lo - 1), np.exp(b_hi + 1), mu],
                                  [c_hi * 2, 500, 500, 500, 500, 500], lfc, [1.0, d_hi * 2, 1.0, 1.0, 1.0, 1.0])
    assert status.tolist() == ["cells_outside", "depth_outside", "ok", "expression_below", "expression_above", "ok"]


def test_nan_outside_effect_range(model):
    with pytest.warns(UserWarning):
        out = model.power(0.5, 500, np.array([np.log(0.95), np.log(0.75), np.log(2.0)]))
    assert np.isnan(out[0]) and np.isnan(out[2]) and np.isfinite(out[1])
    assert model.design_grid["effect_percent"].tolist() == [10.0, 25.0, 50.0]
    assert model.n_pairs == 120000


def test_table(model):
    t = empirical_power_table(model, [0.1, 1.0], [200, 500], np.log(0.75), [1.0])
    assert len(t) == 4 and t["power"].between(0, 1).all()


@pytest.mark.parametrize("name,max_tol,mean_tol", [("replogle", 0.03, 0.01), ("gasperini", 0.09, 0.03)])
def test_real_artifacts(name, max_tol, mean_tol):
    pairs = ART / f"analysis3_{name}_like_rc11_pairs.parquet"
    if not pairs.exists():
        pytest.skip("artifact missing")
    m = EmpiricalPowerModel.from_parquet(pairs, name)
    tab = m.check_against_design_points(pd.read_parquet(ART / f"analysis3_{name}_like_rc11.parquet"))
    assert len(tab) == 90 or len(tab) == 30 * 3
    assert tab.attrs["max_abs_error"] < max_tol
    assert tab.attrs["mean_abs_error"] < mean_tol


@pytest.mark.parametrize("name", ["replogle", "gasperini"])
@pytest.mark.parametrize("direction,sign", [("decrease", -1), ("increase", 1)])
def test_real_artifacts_monotone(name, direction, sign):
    pairs = ART / f"analysis3_{name}_like_rc11_pairs.parquet"
    if not pairs.exists():
        pytest.skip("artifact missing")
    m = EmpiricalPowerModel.from_parquet(pairs, name)
    lfc = np.log1p(sign * 0.25)
    lo, hi = m.support["baseline_log_mean"]
    mu = np.exp(np.linspace(lo, hi, 241))  # dense grid over the simulated expression range
    cells = m.design_grid["cells"]
    depth = m.design_grid["depth"]
    for c in (cells[0], cells[len(cells) // 2], cells[-1]):
        for d in (depth[0], depth[-1]):
            for eff in (10, 25, 50):
                v = m.power(mu, c, np.log1p(sign * eff / 100), d)
                assert np.all(np.diff(v) >= -1e-12), (name, direction, c, d, eff)
    grid_mu = np.exp(np.linspace(lo, hi, 25))[:, None]
    by_cells = m.power(grid_mu, np.geomspace(cells[0], cells[-1], 30)[None, :], lfc, 1.0)
    mid_cells = cells[len(cells) // 2]  # inside the simulated range of either grid
    by_depth = m.power(grid_mu, mid_cells, lfc, np.geomspace(depth[0], depth[-1], 30)[None, :])
    by_lfc = m.power(grid_mu, mid_cells, np.log1p(sign * np.linspace(0.1, 0.5, 30))[None, :], 1.0)
    for v in (by_cells, by_depth, by_lfc):
        assert np.all(np.diff(v, axis=1) >= -1e-12)
        assert np.all((v >= 0) & (v <= 1))


@pytest.mark.parametrize("name", ["replogle", "gasperini"])
@pytest.mark.parametrize("sign", [-1, 1])
def test_real_artifacts_smooth(name, sign):
    pairs = ART / f"analysis3_{name}_like_rc11_pairs.parquet"
    if not pairs.exists():
        pytest.skip("artifact missing")
    m = EmpiricalPowerModel.from_parquet(pairs, name)
    cells = m.design_grid["cells"]
    lfc = np.log1p(sign * 0.25)
    mu = np.exp(np.linspace(-3.0, 0.5, 4))
    # (a) strictly between corner values and linear in log cells
    for i in range(len(cells) - 1):
        c0, c1 = cells[i], cells[i + 1]
        w = np.linspace(0.1, 0.9, 9)
        cs = np.exp(np.log(c0) + w * (np.log(c1) - np.log(c0)))
        for m_ in mu:
            v0, v1 = m.power(m_, c0, lfc, 1.0), m.power(m_, c1, lfc, 1.0)
            v = m.power(m_, cs, lfc, 1.0)
            if v1 - v0 > 1e-9:
                assert np.all(v > v0) and np.all(v < v1)
            assert np.allclose(v, v0 + w * (v1 - v0), atol=1e-9)
    # (b) no staircase in expression
    lo, hi = m.support["baseline_log_mean"]
    grid = np.arange(lo, hi, 0.05)
    for c in (cells[0], cells[len(cells) // 2], cells[-1]):
        for eff in (10, 25, 50):
            v = m.power(np.exp(grid), c, np.log1p(sign * eff / 100), 1.0)
            assert np.abs(np.diff(v)).max() <= 0.06, (name, sign, c, eff)


def test_default_effect_depends_on_dataset_family():
    from utils_analysis.engines import EFFECT_CHOICES, default_effect_percent

    assert default_effect_percent("Gasperini-like (PerTurbo rc11, perturbo-simulated)") == 35   # 35 %, as in Figure 6
    assert default_effect_percent("Replogle-like (PerTurbo rc11, perturbo-simulated)") == 35
    assert default_effect_percent("gasperini") == 35 and default_effect_percent("replogle") == 35
    assert default_effect_percent("Custom") == 35  # unknown names fall back to Gasperini-like
    assert {default_effect_percent(f) for f in ("gasperini", "replogle")} <= set(EFFECT_CHOICES)
