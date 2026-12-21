from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd

from .engines import resolve_engine
from .power import percent_change_to_lfc

# Every candidate gene in a locus window gets one status (completion plan C6): absent from the
# fitted gene universe, filtered by the detection filter, outside the simulated expression range
# (no estimate), or evaluated (below or at/above the power target). Fractions powered use the
# evaluated genes as the denominator; the other groups are reported next to it.
STATUS_ORDER = ("absent", "filtered_detection", "outside_simulated_range", "below_target", "powered")
STATUS_LABELS = {
    "absent": "Absent: annotated nearby, not in the fitted baseline (not measured or not modelled)",
    "filtered_detection": "Filtered: below the detection filter",
    "outside_simulated_range": "Not estimated: expression outside the simulated range",
    "below_target": "Evaluated: below the power target",
    "powered": "Evaluated: reaches the power target",
}
EVALUATED = ("below_target", "powered")


def engine_expression(frame: pd.DataFrame) -> np.ndarray:
    """Expression on the power engine's axis: ``exp(beta_0)`` (see reference_data._expression_columns)."""
    column = "engine_expression" if "engine_expression" in frame.columns else "reference_expression"
    return pd.to_numeric(frame[column], errors="coerce").to_numpy(float)


def _in_baseline(frame: pd.DataFrame) -> np.ndarray:
    expression = pd.to_numeric(frame["reference_expression"], errors="coerce").to_numpy(float)
    present = np.isfinite(expression)
    if "in_baseline" in frame.columns:
        present &= frame["in_baseline"].eq(True).to_numpy()
    return present


def _passes_detection(frame: pd.DataFrame, min_detection_fraction: float) -> np.ndarray:
    if min_detection_fraction <= 0:
        return np.ones(len(frame), dtype=bool)
    detected = pd.to_numeric(frame["fraction_cells_detected"], errors="coerce").to_numpy(float)
    return np.isfinite(detected) & (detected >= float(min_detection_fraction))


def _evaluate_with_status(frame: pd.DataFrame, effect_percent: float, cells_per_guide: float,
                          depth_multiplier: float, target_power: float, min_detection_fraction: float,
                          direction: str, model) -> pd.DataFrame:
    out = frame.copy()
    lfc = percent_change_to_lfc(effect_percent, direction)
    present = _in_baseline(out)
    eligible = present & _passes_detection(out, min_detection_fraction)
    power = np.full(len(out), np.nan)
    if eligible.any():
        power[eligible] = np.asarray(model.power(
            engine_expression(out.loc[eligible]), float(cells_per_guide), lfc, float(depth_multiplier)), dtype=float)
    status = np.select(
        [~present, ~eligible, ~np.isfinite(power), power >= float(target_power)],
        ["absent", "filtered_detection", "outside_simulated_range", "powered"],
        "below_target",
    )
    out["effect_percent"] = float(effect_percent)
    out["lfc"] = lfc
    out["power"] = power
    out["status"] = status
    out["powered"] = status == "powered"
    return out


def select_variant_nearby(
    reference: pd.DataFrame, chromosome: str, position: int, window_bp: int,
    *, reference_build: str, variant_build: str,
) -> pd.DataFrame:
    """Use gene coordinates as candidate targets of a *hypothetical* variant effect."""
    if not reference_build or not variant_build or reference_build != variant_build:
        raise ValueError("Reference and variant genome build must be known and identical")
    if position < 1 or window_bp < 0:
        raise ValueError("Variant position must be positive and window non-negative")
    chromosome = "chr" + str(chromosome).removeprefix("chr")
    required = {"gene_chr", "gene_position", "gene"}
    if missing := required - set(reference.columns):
        raise ValueError("Reference lacks gene coordinates: " + ", ".join(sorted(missing)))
    genes = reference.drop_duplicates("gene").copy()
    genes["distance_bp"] = (pd.to_numeric(genes["gene_position"], errors="coerce") - position).abs()
    genes = genes.loc[(genes["gene_chr"].astype(str) == chromosome) & (genes["distance_bp"] <= window_bp)].copy()
    genes["element"] = f"{chromosome}:{position}"
    genes["element_chr"] = chromosome
    genes["element_position"] = position
    return genes.sort_values(["distance_bp", "gene"], kind="stable").reset_index(drop=True)


def gene_power_curves(
    reference: pd.DataFrame, element: str, gene_id: str, cells: np.ndarray,
    depths: np.ndarray, effect_percent: float, direction: str,
    fixed_cells: int, fixed_depth: float,
    model=None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Empirical power curves for one gene vs cells (at fixed depth) and vs depth (at fixed cells)."""
    model = resolve_engine(model, "gasperini")
    chosen = reference.loc[reference["element"].astype(str).eq(element) & reference["gene"].astype(str).eq(gene_id)]
    if len(chosen) != 1:
        raise ValueError("Select exactly one eligible gene for this locus")
    if not _in_baseline(chosen)[0]:
        raise ValueError("This gene is not in the fitted baseline; its power cannot be evaluated")
    delta = percent_change_to_lfc(effect_percent, direction)
    mu = float(engine_expression(chosen)[0])
    cells = np.asarray(cells, dtype=int)
    depths = np.asarray(depths, dtype=float)
    return (
        pd.DataFrame({"cells_per_guide": cells,
                      "power": model.power(mu, cells, delta, fixed_depth)}),
        pd.DataFrame({"depth_multiplier": depths,
                      "power": model.power(mu, fixed_cells, delta, depths)}),
    )


def cells_to_reach_target(
    result: pd.DataFrame, effect_percent: float, direction: str, depth_multiplier: float, target_power: float,
    model=None, n_grid: int = 80,
) -> pd.Series:
    """Fewest cells per guide (within the simulated range) at which each evaluated gene reaches the target power.

    NaN for genes that stay below the target across the simulated range ("above the tested range") and for genes
    without an estimate. Power is monotone in cells, so the first grid value at or above the target is the answer.
    """
    model = resolve_engine(model, "gasperini")
    out = pd.Series(np.nan, index=result.index, dtype=float)
    evaluated = result["status"].isin(["below_target", "powered"]) if "status" in result else result["power"].notna()
    if not evaluated.any():
        return out
    lo, hi = model.support["cells"]
    grid = np.unique(np.clip(np.round(np.geomspace(lo, hi, n_grid) / 5) * 5, lo, hi)).astype(int)
    mu = engine_expression(result.loc[evaluated])
    power = model.power(np.asarray(mu, float)[:, None], grid[None, :], percent_change_to_lfc(effect_percent, direction),
                        float(depth_multiplier))
    reach = np.nan_to_num(power, nan=0.0) >= float(target_power) - 1e-12
    out.loc[evaluated] = np.where(reach.any(axis=1), grid[reach.argmax(axis=1)], np.nan)
    return out


def _select_window(reference: pd.DataFrame, element: str | None, window_bp: float) -> pd.DataFrame:
    """Every annotated candidate gene of the element within the window, whatever its status."""
    required = {
        "element",
        "element_chr",
        "gene_chr",
        "distance_bp",
        "reference_expression",
        "fraction_cells_detected",
    }
    missing = sorted(required - set(reference.columns))
    if missing:
        raise ValueError(f"Reference table is missing required columns: {', '.join(missing)}")
    if window_bp < 0:
        raise ValueError("window_bp must be non-negative")
    out = reference.copy() if element is None else reference.loc[reference["element"].astype(str) == str(element)].copy()
    distance = pd.to_numeric(out["distance_bp"], errors="coerce")
    out = out.loc[
        (out["element_chr"].astype(str) == out["gene_chr"].astype(str))
        & distance.notna()
        & (distance <= float(window_bp))
    ].copy()
    return out.sort_values(["distance_bp", "gene"], kind="stable").reset_index(drop=True)


def _check_design(cells_per_guide, depth_multiplier, target_power, min_detection_fraction) -> None:
    if cells_per_guide <= 0:
        raise ValueError("cells_per_guide must be positive")
    if depth_multiplier <= 0:
        raise ValueError("depth_multiplier must be positive")
    if not 0 < target_power <= 1:
        raise ValueError("target_power must be in (0, 1]")
    if not 0 <= min_detection_fraction <= 1:
        raise ValueError("min_detection_fraction must be in [0, 1]")


def evaluate_cis_element(
    reference: pd.DataFrame,
    element: str,
    window_bp: float,
    effect_percent: float,
    cells_per_guide: int,
    depth_multiplier: float,
    target_power: float,
    min_detection_fraction: float = 0.0,
    direction: str = "decrease",
    model=None,
) -> pd.DataFrame:
    """Every annotated gene within the window of ``element``, with ``status`` and (if evaluated) ``power``."""
    model = resolve_engine(model, "gasperini")
    _check_design(cells_per_guide, depth_multiplier, target_power, min_detection_fraction)
    out = _select_window(reference, element, window_bp)
    if out.empty:
        for column, dtype in (("effect_percent", float), ("lfc", float), ("power", float), ("status", object), ("powered", bool)):
            out[column] = pd.Series(dtype=dtype)
        return out
    return _evaluate_with_status(out, effect_percent, cells_per_guide, depth_multiplier, target_power,
                                 min_detection_fraction, direction, model)


def _status_of(result: pd.DataFrame, target_power: float) -> np.ndarray:
    if "status" in result.columns:
        return result["status"].astype(str).to_numpy()
    power = pd.to_numeric(result["power"], errors="coerce").to_numpy(float)
    return np.where(~np.isfinite(power), "outside_simulated_range",
                    np.where(power >= float(target_power), "powered", "below_target"))


def summarize_cis_power(result: pd.DataFrame, target_power: float) -> dict[str, int | float]:
    """Counts per status and the fraction powered among evaluated genes (the denominator)."""
    if "power" not in result.columns:
        raise ValueError("Result table must contain power")
    status = _status_of(result, target_power)
    counts = {key: int(np.sum(status == key)) for key in STATUS_ORDER}
    n_evaluable = counts["below_target"] + counts["powered"]
    return {
        "n_nearby": int(len(result)),
        "n_absent": counts["absent"],
        "n_filtered": counts["filtered_detection"],
        "n_not_estimated": counts["outside_simulated_range"],
        "n_evaluable": n_evaluable,
        "n_powered": counts["powered"],
        "fraction_powered": (counts["powered"] / n_evaluable) if n_evaluable else np.nan,
    }


def locus_status_breakdown(result: pd.DataFrame, target_power: float) -> pd.DataFrame:
    """One row per status: count and genes (symbols), in a fixed order, for the A1 locus view."""
    status = _status_of(result, target_power)
    names = result["gene_symbol"] if "gene_symbol" in result.columns else result["gene"]
    symbols = names.astype(str).to_numpy()
    rows = []
    for key in STATUS_ORDER:
        mask = status == key
        listed = symbols[mask]
        rows.append({"status": key, "label": STATUS_LABELS[key], "n_genes": int(mask.sum()),
                     "genes": ", ".join(listed[:50]) + (" ..." if listed.size > 50 else "")})
    return pd.DataFrame(rows)


def locus_download_table(result: pd.DataFrame, settings: dict) -> pd.DataFrame:
    """The locus result with a readable status and every assumption the numbers depend on."""
    out = result.copy()
    if "status" in out.columns:
        out.insert(0, "status_label", out["status"].map(STATUS_LABELS))
    for key, value in settings.items():
        out[key] = value
    return out


def fraction_powered_vs_cells(
    reference: pd.DataFrame,
    element: str,
    window_bp: float,
    effect_percent: float,
    cells_values: Iterable[int],
    depth_multiplier: float,
    target_power: float,
    min_detection_fraction: float = 0.0,
    direction: str = "decrease",
    model=None,
) -> pd.DataFrame:
    model = resolve_engine(model, "gasperini")
    rows = []
    for cells in cells_values:
        result = evaluate_cis_element(
            reference, element, window_bp, effect_percent, int(cells), depth_multiplier,
            target_power, min_detection_fraction, direction, model,
        )
        rows.append({"cells_per_guide": int(cells), **summarize_cis_power(result, target_power)})
    return pd.DataFrame(rows)


def fraction_powered_vs_depth(
    reference: pd.DataFrame,
    element: str,
    window_bp: float,
    effect_percent: float,
    cells_per_guide: int,
    depth_values: Iterable[float],
    target_power: float,
    min_detection_fraction: float = 0.0,
    direction: str = "decrease",
    model=None,
) -> pd.DataFrame:
    model = resolve_engine(model, "gasperini")
    rows = []
    for depth in depth_values:
        result = evaluate_cis_element(
            reference, element, window_bp, effect_percent, cells_per_guide, float(depth),
            target_power, min_detection_fraction, direction, model,
        )
        rows.append({"depth_multiplier": float(depth), **summarize_cis_power(result, target_power)})
    return pd.DataFrame(rows)


# ---- dataset-wide overview and gene-level views -----------------------------
def evaluate_all_pairs(
    reference: pd.DataFrame,
    window_bp: float,
    effect_percent: float,
    cells_per_guide: int,
    depth_multiplier: float,
    target_power: float,
    min_detection_fraction: float = 0.0,
    direction: str = "decrease",
    model=None,
) -> pd.DataFrame:
    """Every cis element-gene pair within the window (all elements), with status and power."""
    model = resolve_engine(model, "gasperini")
    _check_design(cells_per_guide, depth_multiplier, target_power, min_detection_fraction)
    out = _select_window(reference, None, window_bp)
    if out.empty:
        out["power"] = pd.Series(dtype=float)
        out["status"] = pd.Series(dtype=object)
        out["powered"] = pd.Series(dtype=bool)
        return out
    return _evaluate_with_status(out, effect_percent, cells_per_guide, depth_multiplier, target_power,
                                 min_detection_fraction, direction, model)


def significant_pairs_per_gene(pairs: pd.DataFrame) -> pd.DataFrame:
    """Per gene: candidate cis pairs, pairs reaching the power target, and expected detections (sum of power).

    Only genes in the fitted baseline that pass the detection filter are listed.
    """
    columns = ["gene", "gene_symbol", "reference_expression", "n_pairs", "n_powered", "expected_significant"]
    if "status" in pairs.columns:
        pairs = pairs.loc[~pairs["status"].isin(["absent", "filtered_detection"])]
    if pairs.empty:
        return pd.DataFrame(columns=columns)
    work = pairs.assign(_p=pd.to_numeric(pairs["power"], errors="coerce").fillna(0.0))
    grouped = work.groupby(["gene", "gene_symbol"], sort=False).agg(
        reference_expression=("reference_expression", "first"),
        n_pairs=("element", "size"),
        n_powered=("powered", "sum"),
        expected_significant=("_p", "sum"),
    ).reset_index()
    grouped["n_powered"] = grouped["n_powered"].astype(int)
    return grouped.sort_values(["expected_significant", "gene"], ascending=[False, True], kind="stable").reset_index(drop=True)


def _overview_row(pairs: pd.DataFrame) -> dict:
    valid = pairs["power"].notna()
    return {"n_evaluable": int(valid.sum()),
            "fraction_powered": float(pairs.loc[valid, "powered"].mean()) if valid.any() else np.nan,
            "mean_power": float(pairs.loc[valid, "power"].mean()) if valid.any() else np.nan}


def overview_vs_cells(pairs_args: dict, cells_values: Iterable[int], model=None) -> pd.DataFrame:
    rows = []
    for c in cells_values:
        p = evaluate_all_pairs(**{**pairs_args, "cells_per_guide": int(c)}, model=model)
        rows.append({"cells_per_guide": int(c), **_overview_row(p)})
    return pd.DataFrame(rows)


def overview_vs_effect(pairs_args: dict, effects: Iterable[float], model=None) -> pd.DataFrame:
    rows = []
    for e in effects:
        p = evaluate_all_pairs(**{**pairs_args, "effect_percent": float(e)}, model=model)
        rows.append({"effect_percent": float(e), **_overview_row(p)})
    return pd.DataFrame(rows)


def power_vs_expression(expression_grid, effect_percent: float, cells_per_guide: int,
                        depth_multiplier: float, direction: str = "decrease", model=None) -> pd.DataFrame:
    """Power along the engine's expression axis (``exp(beta_0)``, see :func:`engine_expression`)."""
    model = resolve_engine(model, "gasperini")
    grid = np.asarray(expression_grid, dtype=float)
    return pd.DataFrame({
        "reference_expression": grid,
        "power": model.power(grid, float(cells_per_guide), percent_change_to_lfc(effect_percent, direction),
                             float(depth_multiplier)),
    })
