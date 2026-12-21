"""Empirical CRT power model: a monotone gradient-boosted classifier of simulated detection outcomes.

The model is fitted to per-pair outcomes (detected = BH q < 0.10) from
perturbo-simulated, PerTurbo-CRT-tested design grids.  It is not a Wald formula. A training table
has either one row per simulated outcome (``detected``) or one row per pair and design with
``detections`` out of ``simulations`` (repeated simulated screens), fitted as weighted outcomes.

Between the simulated effect sizes, power is interpolated linearly by default. When the training table
has a fixed per-test cutoff (column ``p_cutoff``, as in the all-gene Analysis 1 simulations), it is
interpolated on the test's signal instead: z = s * |lfc| - z_alpha, with the slope s interpolated
between the neighbouring simulated effects. Power curves are S-shaped in the effect, so this follows
them where a straight line between two effects would not (held out: 2.7 vs 16.5 points).
"""
from __future__ import annotations

import warnings
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.ensemble import HistGradientBoostingClassifier

FEATURE_NAMES = ("log_cells", "log_depth", "abs_lfc", "log_mu")

SMOOTH_SIGMA, SMOOTH_POINTS, BLM_STEP = 0.3, 15, 0.02
_OFFSETS = SMOOTH_SIGMA * norm.ppf((np.arange(SMOOTH_POINTS) + 0.5) / SMOOTH_POINTS)

MAX_DEPTH, LEARNING_RATE, MAX_ITER, MIN_SAMPLES_LEAF, L2 = 4, 0.05, 400, 20, 1.0


def _features(log_cells, log_depth, abs_lfc, log_mu) -> np.ndarray:
    return np.column_stack([log_cells, log_depth, abs_lfc, log_mu])


def effect_percent_from_lfc(lfc):
    lfc = np.asarray(lfc, dtype=float)
    return np.where(lfc < 0, 100.0 * (1.0 - np.exp(lfc)), 100.0 * (np.exp(lfc) - 1.0))


class EmpiricalPowerModel:
    """Per-direction monotone (non-decreasing in every feature) boosted classifier of detection."""

    def __init__(self, dataset_label: str = ""):
        self.dataset_label = dataset_label
        self.pairs: pd.DataFrame | None = None
        self._fits: dict[str, tuple] = {}
        self.support: dict[str, tuple[float, float]] = {}
        self.design_grid: dict[str, np.ndarray] = {}
        self.n_pairs = 0
        self._lfc_levels: dict[str, np.ndarray] = {}
        self._tables: dict[str, np.ndarray] = {}
        self._blm_axis: np.ndarray | None = None
        self.p_cutoff: float | None = None

    # ---- construction -------------------------------------------------
    @classmethod
    def from_pairs(cls, frame: pd.DataFrame, dataset_label: str = "") -> "EmpiricalPowerModel":
        m = cls(dataset_label)
        d = frame.loc[frame["tested"].astype(bool)].copy()
        d = d[np.isfinite(d["baseline_log_mean"])]
        m.pairs = d.reset_index(drop=True)
        if "p_cutoff" in d.columns and d["p_cutoff"].nunique() == 1:
            m.p_cutoff = float(d["p_cutoff"].iloc[0])
        m.n_pairs = len(d)
        m.design_grid = {
            "cells": np.sort(d["cells_per_guide"].unique().astype(float)),
            "depth": np.sort(d["depth_multiplier"].unique().astype(float)),
            "effect_percent": np.sort(d["effect_percent"].unique().astype(float)),
        }
        m.support = {
            "cells": (m.design_grid["cells"][0], m.design_grid["cells"][-1]),
            "depth": (m.design_grid["depth"][0], m.design_grid["depth"][-1]),
            "effect_percent": (m.design_grid["effect_percent"][0], m.design_grid["effect_percent"][-1]),
            "baseline_log_mean": (float(d["baseline_log_mean"].min()), float(d["baseline_log_mean"].max())),
        }
        aggregated = {"detections", "simulations"} <= set(d.columns)
        for direction, g in d.groupby("direction"):
            X = _features(np.log(g["cells_per_guide"]), np.log(g["depth_multiplier"]),
                          g["lfc"].abs(), g["baseline_log_mean"])
            m._lfc_levels[direction] = np.unique(np.round(g["lfc"].abs().to_numpy(), 9))
            if aggregated:
                # One row per pair and design with k detections in n simulated screens: fit the Bernoulli
                # likelihood as two weighted rows (detected k times, missed n - k times).
                k = g["detections"].to_numpy(float)
                n = g["simulations"].to_numpy(float)
                X = np.vstack([X, X])
                y = np.concatenate([np.ones(len(k), int), np.zeros(len(k), int)])
                w = np.concatenate([k, n - k])
                keep = w > 0
                X, y, w = X[keep], y[keep], w[keep]
            else:
                y = g["detected"].astype(int).to_numpy()
                w = None
            if y.min() == y.max():
                m._fits[direction] = ("const", float(y[0]))
                continue
            clf = HistGradientBoostingClassifier(
                monotonic_cst=[1, 1, 1, 1], max_depth=MAX_DEPTH, learning_rate=LEARNING_RATE,
                max_iter=MAX_ITER, min_samples_leaf=MIN_SAMPLES_LEAF, l2_regularization=L2,
                early_stopping=False, random_state=0).fit(X, y, sample_weight=w)
            m._fits[direction] = ("hgb", clf)
        return m

    # ---- smoothed grid tables -----------------------------------------
    def _table(self, direction: str) -> np.ndarray:
        """Expression-smoothed tree output at every (cells, depth, |lfc|) grid corner, on a fine blm axis."""
        if direction in self._tables:
            return self._tables[direction]
        lo, hi = self.support["baseline_log_mean"]
        n_ax = max(int(np.ceil((hi - lo) / BLM_STEP)), 1) + 1
        axis = np.linspace(lo, hi, n_ax)
        self._blm_axis = axis if self._blm_axis is None else self._blm_axis
        cells, depth, lv = self.design_grid["cells"], self.design_grid["depth"], self._lfc_levels[direction]
        ci, di, ei, bi, oi = np.meshgrid(np.arange(len(cells)), np.arange(len(depth)), np.arange(len(lv)),
                                         np.arange(n_ax), np.arange(SMOOTH_POINTS), indexing="ij")
        blm = np.clip(axis[bi] + _OFFSETS[oi], lo, hi)
        X = _features(np.log(cells[ci]).ravel(), np.log(depth[di]).ravel(), lv[ei].ravel(), blm.ravel())
        p = self._fits[direction][1].predict_proba(X)[:, 1].reshape(ci.shape).mean(axis=-1)
        self._tables[direction] = p
        return p

    def _predict(self, direction, n, depth, alfc, blm):
        """Interpolation of the smoothed corner table (log cells, log depth, |lfc|, blm).

        Multilinear in every axis, except |lfc| when the model has a fixed per-test cutoff: then the
        signal slope s = (probit(power) + z_alpha) / |lfc| is interpolated between the two neighbouring
        simulated effects and power = Phi(s * |lfc| - z_alpha) (exact at the simulated effects).
        """
        lv = self._lfc_levels[direction]
        if self.p_cutoff is None or len(lv) == 1:
            return self._interpolate(direction, n, depth, alfc, blm)
        z_alpha = norm.isf(self.p_cutoff / 2)
        x = np.clip(alfc, lv[0], lv[-1])
        i0 = np.clip(np.searchsorted(lv, x, side="right") - 1, 0, len(lv) - 2)
        f = (x - lv[i0]) / (lv[i0 + 1] - lv[i0])
        slopes = []
        for i in (i0, i0 + 1):
            p = self._interpolate(direction, n, depth, lv[i], blm)
            slopes.append((norm.ppf(np.clip(p, 1e-6, 1 - 1e-6)) + z_alpha) / lv[i])
        return norm.cdf(((1 - f) * slopes[0] + f * slopes[1]) * x - z_alpha)

    def _interpolate(self, direction, n, depth, alfc, blm):
        """Multilinear interpolation of the smoothed corner table (log cells, log depth, |lfc|, blm)."""
        T = self._table(direction)
        lo, hi = self.support["baseline_log_mean"]
        axes = [(np.log(self.design_grid["cells"]), np.log(n)), (np.log(self.design_grid["depth"]), np.log(depth)),
                (self._lfc_levels[direction], alfc)]
        br = []
        for lev, x in axes:
            if len(lev) == 1:
                br.append((np.zeros(x.shape, int), np.zeros(x.shape, int), np.zeros(x.shape)))
                continue
            x = np.clip(x, lev[0], lev[-1])
            i0 = np.clip(np.searchsorted(lev, x, side="right") - 1, 0, len(lev) - 2)
            br.append((i0, i0 + 1, (x - lev[i0]) / (lev[i0 + 1] - lev[i0])))
        pos = (np.clip(blm, lo, hi) - lo) / BLM_STEP if hi > lo else np.zeros(blm.shape)
        last = T.shape[-1] - 1
        b0 = np.clip(np.floor(pos).astype(int), 0, max(last - 1, 0))
        b1 = np.minimum(b0 + 1, last)
        fb = np.clip(pos - b0, 0, 1) if last > 0 else np.zeros(blm.shape)
        # the axis is evenly spaced only up to the last cell; rescale the final interval
        if last > 0:
            ax = np.linspace(lo, hi, last + 1)
            fb = np.clip((np.clip(blm, lo, hi) - ax[b0]) / (ax[b1] - ax[b0]), 0, 1)
        out = np.zeros(blm.shape)
        for a in (0, 1):
            for b in (0, 1):
                for c in (0, 1):
                    w = (br[0][2] if a else 1 - br[0][2]) * (br[1][2] if b else 1 - br[1][2]) * (br[2][2] if c else 1 - br[2][2])
                    ia, ib, ic = br[0][a], br[1][b], br[2][c]
                    v = T[ia, ib, ic, b0] * (1 - fb) + T[ia, ib, ic, b1] * fb
                    out += w * v
        return out

    @classmethod
    def from_parquet(cls, path, dataset_label: str = "") -> "EmpiricalPowerModel":
        return _load_cached(str(Path(path).resolve()), Path(path).stat().st_mtime_ns, dataset_label)

    # ---- prediction ---------------------------------------------------
    SUPPORT_REASONS = {
        "ok": "inside the simulated designs",
        "invalid": "missing or non-positive input",
        "effect_outside": "effect size outside the simulated effects",
        "cells_outside": "cells outside the simulated range",
        "depth_outside": "depth outside the simulated range",
        "expression_below": "baseline expression below the simulated range",
        "expression_above": "baseline expression above the simulated range",
    }

    def support_status(self, baseline_mean, cells_per_arm, lfc, depth_multiplier=1.0) -> np.ndarray:
        """Why :meth:`power` does or does not return an estimate, per input (keys of SUPPORT_REASONS)."""
        mu, n, delta, depth = np.broadcast_arrays(
            np.asarray(baseline_mean, dtype=float), np.asarray(cells_per_arm, dtype=float),
            np.asarray(lfc, dtype=float), np.asarray(depth_multiplier, dtype=float))
        valid = (np.isfinite(mu) & (mu > 0) & np.isfinite(n) & (n > 0) & np.isfinite(depth)
                 & (depth > 0) & np.isfinite(delta) & (delta != 0))
        rel = 1e-6
        eff = effect_percent_from_lfc(np.where(valid, delta, 0.0))
        (e_lo, e_hi), (c_lo, c_hi), (d_lo, d_hi) = (self.support[k] for k in ("effect_percent", "cells", "depth"))
        b_lo, b_hi = self.support["baseline_log_mean"]
        with np.errstate(divide="ignore", invalid="ignore"):
            log_mu = np.log(np.where(valid, mu, 1.0))
        return np.select(
            [~valid,
             (eff < e_lo - 1e-9) | (eff > e_hi + 1e-9),
             (n < c_lo * (1 - rel)) | (n > c_hi * (1 + rel)),
             (depth < d_lo * (1 - rel)) | (depth > d_hi * (1 + rel)),
             log_mu < b_lo - 1e-9,
             log_mu > b_hi + 1e-9],
            ["invalid", "effect_outside", "cells_outside", "depth_outside", "expression_below", "expression_above"],
            "ok",
        )

    def power(self, baseline_mean, cells_per_arm, lfc, depth_multiplier=1.0, theta=None):
        """Predicted detection probability in [0, 1], broadcasting over the four inputs.

        ``baseline_mean`` is on the design grids' expression axis: ``exp(baseline_log_mean)``,
        which the grids take from the simulation bundle's ``beta_0``. ``theta`` is accepted and
        ignored. The engine never extrapolates (audit H2): any input outside the simulated
        designs - cells, depth, effect size or baseline expression - returns NaN;
        :meth:`support_status` says which. Effects outside the simulated range also warn.
        """
        mu, n, delta, depth = np.broadcast_arrays(
            np.asarray(baseline_mean, dtype=float), np.asarray(cells_per_arm, dtype=float),
            np.asarray(lfc, dtype=float), np.asarray(depth_multiplier, dtype=float))
        out = np.full(mu.shape, np.nan)
        status = self.support_status(mu, n, delta, depth)
        if np.any(status == "effect_outside"):
            lo, hi = self.support["effect_percent"]
            warnings.warn(f"Effect outside simulated range {lo:g}-{hi:g}%; returning NaN.", stacklevel=2)
        inside = status == "ok"
        # Inputs on a support edge may sit a rounding error outside it; snap them onto the grid.
        n_c = np.clip(n, *self.support["cells"])
        d_c = np.clip(depth, *self.support["depth"])
        lo_m, hi_m = self.support["baseline_log_mean"]
        with np.errstate(divide="ignore", invalid="ignore"):
            log_mu = np.clip(np.log(np.where(inside, mu, 1.0)), lo_m, hi_m)
        for direction, sign in (("decrease", -1), ("increase", 1)):
            sel = inside & (np.sign(delta) == sign)
            if not sel.any() or direction not in self._fits:
                continue
            fit = self._fits[direction]
            if fit[0] == "const":
                out[sel] = fit[1]
                continue
            out[sel] = self._predict(direction, n_c[sel], d_c[sel], np.abs(delta[sel]), log_mu[sel])
        return out

    # ---- goodness of fit ---------------------------------------------
    def check_against_design_points(self, aggregated: pd.DataFrame) -> pd.DataFrame:
        """Per design point x depth: mean predicted power over its pairs vs artifact empirical_power."""
        rows = []
        for (dp, depth), g in self.pairs.groupby(["design_point", "depth_multiplier"]):
            agg = aggregated[(aggregated["pair_id"] == dp) & np.isclose(aggregated["depth_multiplier"], depth)]
            if agg.empty:
                continue
            pred = self.power(np.exp(g["baseline_log_mean"]), g["cells_per_guide"], g["lfc"], g["depth_multiplier"])
            emp = float(agg["empirical_power"].iloc[0])
            rows.append({"design_point": dp, "depth_multiplier": depth, "direction": g["direction"].iloc[0],
                         "empirical_power": emp, "model_power": float(np.nanmean(pred)),
                         "abs_error": abs(float(np.nanmean(pred)) - emp)})
        out = pd.DataFrame(rows)
        out.attrs["max_abs_error"] = float(out["abs_error"].max())
        out.attrs["mean_abs_error"] = float(out["abs_error"].mean())
        return out


@lru_cache(maxsize=8)
def _load_cached(path: str, mtime_ns: int, dataset_label: str) -> EmpiricalPowerModel:
    return EmpiricalPowerModel.from_pairs(pd.read_parquet(path), dataset_label)


def empirical_power_table(model: EmpiricalPowerModel, baseline_means, cells, lfc, depths) -> pd.DataFrame:
    """Tidy table over the cartesian product of the four inputs."""
    grids = np.meshgrid(np.atleast_1d(baseline_means), np.atleast_1d(cells), np.atleast_1d(lfc),
                        np.atleast_1d(depths), indexing="ij")
    mu, n, d, dep = (g.ravel() for g in grids)
    return pd.DataFrame({"baseline_mean": mu, "cells_per_arm": n, "lfc": d, "depth_multiplier": dep,
                         "power": model.power(mu, n, d, dep)})


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent / "artifacts"
    for name in ("gasperini", "replogle"):
        model = EmpiricalPowerModel.from_parquet(root / f"analysis3_{name}_like_rc11_pairs.parquet", name)
        tab = model.check_against_design_points(pd.read_parquet(root / f"analysis3_{name}_like_rc11.parquet"))
        print(f"\n== {name}: n_pairs={model.n_pairs}  max={tab.attrs['max_abs_error']:.4f}  mean={tab.attrs['mean_abs_error']:.4f}")
        print(tab.round(3).to_string(index=False))
