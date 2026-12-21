"""Small helpers the grid drivers need, so they run without Logan's Figure 6 harness (completion plan S1).

The drivers (matched_grid.py, allgene_power.py) used five helpers of the cortado2 harness at a pinned
commit. These are independent implementations of the same behaviour; ``fixed_design_grid.load_harness``
returns this module when no harness folder is given (``--harness-dir builtin``). Earlier runs keep their
pinned harness copy (recorded in each run's design.json).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

# MuData keys of the simulated high-MOI screens (guide -> element map and element names)
GUIDE_BY_ELEMENT_KEY = "guide_intended_target_pairs"
ELEMENT_UNS_KEY = "intended_targets"
NTC_PREFIX = "random_"


def require_perturbo_bundle(bundle: Path) -> dict:
    """PerTurbo's fit metadata: metadata.json of an rc12 bundle folder, or uns['_perturbo'] of a fitted.h5mu."""
    bundle = Path(bundle)
    if bundle.is_file() and bundle.suffix == ".h5mu":
        import h5py
        from anndata.io import read_elem
        with h5py.File(bundle, "r") as handle:
            if "uns/_perturbo/metadata" not in handle:
                raise SystemExit(f"{bundle}: no uns['_perturbo'] - not a PerTurbo fitted.h5mu")
            meta = read_elem(handle["uns/_perturbo/metadata"])
        return json.loads(json.dumps(meta, default=lambda v: v.tolist() if hasattr(v, "tolist") else str(v)))
    meta_path = bundle / "metadata.json"
    if not meta_path.exists():
        raise SystemExit(f"{bundle}: no metadata.json - not a PerTurbo fit bundle")
    meta = json.loads(meta_path.read_text())
    if meta.get("producer") != "perturbo" and not meta.get("perturbo_version"):
        raise SystemExit(f"{bundle}: metadata.json was not written by PerTurbo")
    return meta


def fit_nb_moments(x: np.ndarray) -> tuple[float, float]:
    """Negative-binomial size and mean by moments (size = inf when not overdispersed)."""
    mu = float(np.mean(x))
    var = float(np.var(x, ddof=1)) if len(x) > 1 else mu
    if var <= mu + 1e-8:
        return math.inf, mu
    return mu * mu / (var - mu), mu


def sample_cells_per_guide(real_counts: np.ndarray, mu_target, n_guides: int, rng: np.random.Generator) -> np.ndarray:
    """Cells per guide with the real screen's NB dispersion and a new mean (scalar or per guide)."""
    size, _ = fit_nb_moments(np.asarray(real_counts, dtype=float))
    mu = np.broadcast_to(np.asarray(mu_target, dtype=np.float64), (n_guides,))
    if math.isinf(size):
        return rng.poisson(lam=mu).astype(np.int64)
    return rng.negative_binomial(size, size / (size + mu)).astype(np.int64)


def benjamini_hochberg(p_values: np.ndarray) -> np.ndarray:
    p = np.asarray(p_values, dtype=np.float64)
    order = np.argsort(p, kind="stable")
    ranked = p[order] * p.size / np.arange(1, p.size + 1)
    q = np.empty_like(p)
    q[order] = np.minimum.accumulate(ranked[::-1])[::-1].clip(max=1.0)
    return q


def _read_point_results(result_dir: Path) -> pd.DataFrame | None:
    """Element x gene CRT results of one simulated screen from the PerTurbo CLI (legacy output layout)."""
    path = Path(result_dir) / "element_effects.parquet"
    if not path.exists():
        return None
    frame = pd.read_parquet(path)
    rename = {"gene": "gene_id"}
    for column in frame.columns:
        if column.startswith("crt_") and column.endswith("_value"):
            rename[column] = column[: -len("_value")]
    frame = frame.rename(columns=rename)
    if "is_control_element" not in frame:
        frame["is_control_element"] = frame["element"].astype(str).str.startswith(NTC_PREFIX)
    return frame


def _p_column(frame: pd.DataFrame, preferred: str) -> str:
    for column in (preferred, "crt_saddlepoint_p", "crt_parametric_p", "crt_p", "p_value"):
        if column in frame.columns:
            return column
    raise KeyError(f"No CRT p-value column in {list(frame.columns)}")
