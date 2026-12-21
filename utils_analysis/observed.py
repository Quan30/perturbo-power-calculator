"""Observed screen results in PerTurbo rc12 or older Cortado columns, read into one convention (audit L3).

PerTurbo rc12 writes ``element_effects.parquet`` with ``element``, ``gene``, CRT q-values
(``crt_saddlepoint_q_value`` with the production ``--crt-saddlepoint-only`` test, otherwise
``crt_q_value``) and, when stage two ran, ``posterior_mean`` (a natural-log fold change; all
missing under ``--crt-only``). Logan's research tables use ``target`` and ``laplace_mean``;
Cortado-era tables use ``empirical_fdr``. PerTurbo >= rc13 fitted.h5mu effects tables carry
``q_cis`` (BH within the declared cis family; preferred when present) and ``q_global`` (screen-wide BH).
:func:`standardize_observed_results` returns ``element``, ``gene``, ``q_value``, ``q_source``, ``effect_lfc`` and
``effect_source``.

A bare ``q_value`` column is the last choice: PerTurbo's element and guide helpers (``perturbo.results``) write the
two-sided posterior tail probability 2(1 - Phi(|z|)) under that name, an unadjusted probability, next to ``z_value``,
``loc`` and ``scale`` (Luca's Figure 5 review, 16 Dec). Such a column is refused as a q-value; the calculator's own
tables, where ``q_value`` holds an adjusted CRT q-value and no z column, still read as before. ``q_column`` names the
column to use when a caller requires one adjustment family.

Observed calls come from the screen's own testing family (BH over every pair the run tested),
which is not the family the calculator's simulated power uses. The app shows them as a separate
layer and never treats one as a calibration of the other.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

ELEMENT_COLUMNS = ("element", "target", "perturbation")
GENE_COLUMNS = ("gene", "gene_id")
Q_COLUMNS = ("q_cis", "crt_saddlepoint_q_value", "crt_q_value", "crt_saddlepoint_q", "crt_parametric_q", "empirical_fdr", "q_global", "q_value")
EFFECT_COLUMNS = ("posterior_mean", "laplace_mean", "effect_lfc")


def _first(frame: pd.DataFrame, candidates: tuple[str, ...], *, need_finite: bool = False) -> str | None:
    for column in candidates:
        if column in frame.columns:
            if not need_finite or np.isfinite(pd.to_numeric(frame[column], errors="coerce")).any():
                return column
    return None


def is_unadjusted_tail_probability(frame: pd.DataFrame, column: str = "q_value") -> bool:
    """True when ``column`` is PerTurbo's two-sided posterior tail probability 2(1 - Phi(|z_value|)) (an unadjusted
    probability written as q_value by perturbo.results), not an adjusted q-value."""
    if column not in frame.columns or "z_value" not in frame.columns:
        return False
    from scipy.stats import norm
    z = pd.to_numeric(frame["z_value"], errors="coerce").to_numpy(float)
    q = pd.to_numeric(frame[column], errors="coerce").to_numpy(float)
    ok = np.isfinite(z) & np.isfinite(q)
    return bool(ok.any() and np.allclose(q[ok], 2 * norm.sf(np.abs(z[ok])), rtol=1e-6, atol=1e-9))


def standardize_observed_results(frame: pd.DataFrame, *, require_effect: bool = False,
                                 q_column: str | None = None) -> pd.DataFrame:
    """One row per (element, gene) with ``q_value`` in [0, 1]; rows without a q-value are dropped.

    ``q_column`` names the q-value column to use (else the first of Q_COLUMNS with values). Raises ValueError naming
    the accepted columns when a required one is missing, when identifiers are missing or duplicated, when a q-value
    lies outside [0, 1], or when the only q column is PerTurbo's unadjusted posterior tail probability.
    """
    element = _first(frame, ELEMENT_COLUMNS)
    gene = _first(frame, GENE_COLUMNS)
    if q_column is not None:
        if q_column not in frame.columns:
            raise ValueError(f"The q-value column {q_column!r} is not in the observed results")
    else:
        candidates = tuple(c for c in Q_COLUMNS if not (c == "q_value" and is_unadjusted_tail_probability(frame, c)))
        q_column = _first(frame, candidates, need_finite=True) or _first(frame, candidates)
        if q_column is None and is_unadjusted_tail_probability(frame):
            raise ValueError("The observed results' q_value is PerTurbo's unadjusted posterior tail probability "
                             "2(1 - Phi(|z|)), not an adjusted q-value: supply q_global, q_element or q_cis (BH-adjusted) "
                             "or a CRT q-value column.")
    if element is None or gene is None or q_column is None:
        raise ValueError(
            "Observed results need an element column (" + "/".join(ELEMENT_COLUMNS) + "), a gene column ("
            + "/".join(GENE_COLUMNS) + ") and a q-value column (" + ", ".join(Q_COLUMNS)
            + "; PerTurbo rc12 element_effects.parquet has crt_saddlepoint_q_value or crt_q_value)."
        )
    effect_column = _first(frame, EFFECT_COLUMNS, need_finite=True)
    if require_effect and effect_column is None:
        raise ValueError("Observed results need an effect column with values (" + ", ".join(EFFECT_COLUMNS)
                         + "); PerTurbo --crt-only runs have no effect estimates.")
    out = pd.DataFrame({
        "element": frame[element],
        "gene": frame[gene],
        "q_value": pd.to_numeric(frame[q_column], errors="coerce"),
        "effect_lfc": pd.to_numeric(frame[effect_column], errors="coerce") if effect_column else np.nan,
    })
    if out[["element", "gene"]].isna().any().any():
        raise ValueError("Observed pair identifiers must not be missing")
    for column in ("element", "gene"):
        out[column] = out[column].astype(str).str.strip()
        if out[column].eq("").any():
            raise ValueError("Observed pair identifiers must not be empty")
    out = out.loc[np.isfinite(out["q_value"])].copy()
    if not out["q_value"].between(0, 1).all():
        raise ValueError(f"Observed q-values ({q_column}) must be in [0, 1]")
    if out.duplicated(["element", "gene"]).any():
        raise ValueError("Observed results contain duplicate element/gene pairs")
    out["q_source"] = q_column
    out["effect_source"] = effect_column or ""
    out.attrs["n_rows_without_q"] = int(len(frame) - len(out))
    return out.reset_index(drop=True)
