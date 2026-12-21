from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


REQUIRED_COLUMNS = {
    "dataset",
    "mode",
    "pair_id",
    "element",
    "gene",
    "gene_symbol",
    "baseline_expression",
    "effect_percent",
    "cells_per_guide",
    "depth_multiplier",
    "n_detected",
    "n_replicates",
    "empirical_power",
}


DEFAULT_DIRECTION = "decrease"
DIRECTIONS = ("decrease", "increase")
RC11_STEMS = ("analysis3_gasperini_like_rc11", "analysis3_replogle_like_rc11")


def dataset_sort_key(dataset: str) -> tuple[int, str]:
    """Gasperini-like first, Replogle-like second, anything else (e.g. older files) last."""
    low = str(dataset).lower()
    rank = 0 if low.startswith("gasperini-like") else 1 if low.startswith("replogle-like") else 2
    return rank, str(dataset)


def is_design_grid_mode(mode: str) -> bool:
    return str(mode).lower().startswith("design grid")


def load_analysis3_artifact(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Analysis 3 artifact not found: {path}")
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        frame = pd.read_parquet(path)
    elif suffix == ".csv":
        frame = pd.read_csv(path)
    elif suffix in {".tsv", ".txt"}:
        frame = pd.read_csv(path, sep="\t")
    else:
        raise ValueError(f"Unsupported Analysis 3 artifact format: {path.suffix}")
    return validate_analysis3_artifact(frame)


def validate_analysis3_artifact(frame: pd.DataFrame) -> pd.DataFrame:
    missing = sorted(REQUIRED_COLUMNS - set(frame.columns))
    if missing:
        raise ValueError(
            "Analysis 3 artifact is missing required columns: " + ", ".join(missing)
        )

    out = frame.copy()
    if "direction" not in out.columns:
        out["direction"] = DEFAULT_DIRECTION  # older artifacts only simulated decreases
    out["direction"] = out["direction"].fillna(DEFAULT_DIRECTION).astype(str).str.lower()
    if not out["direction"].isin(DIRECTIONS).all():
        raise ValueError("direction must be 'increase' or 'decrease'")
    numeric = [
        "baseline_expression",
        "effect_percent",
        "cells_per_guide",
        "depth_multiplier",
        "n_detected",
        "n_replicates",
        "empirical_power",
    ]
    for col in numeric:
        out[col] = pd.to_numeric(out[col], errors="coerce")

    non_power_numeric = [c for c in numeric if c != "empirical_power"]
    if out[non_power_numeric].isna().any().any():
        bad = [c for c in non_power_numeric if out[c].isna().any()]
        raise ValueError("Analysis 3 artifact contains non-numeric values in: " + ", ".join(bad))
    invalid_blank_power = out["empirical_power"].isna() & out["n_replicates"].ne(0)
    if invalid_blank_power.any():
        raise ValueError("empirical_power may be blank only when n_replicates is 0")
    if (out["baseline_expression"] < 0).any():
        raise ValueError("baseline_expression must be non-negative")
    if (out["effect_percent"] <= 0).any():
        raise ValueError("effect_percent must be positive")
    if (out["cells_per_guide"] <= 0).any():
        raise ValueError("cells_per_guide must be positive")
    if (out["depth_multiplier"] <= 0).any():
        raise ValueError("depth_multiplier must be positive")
    if (out["n_replicates"] < 0).any():
        raise ValueError("n_replicates must be non-negative")
    if ((out["n_detected"] < 0) | (out["n_detected"] > out["n_replicates"])).any():
        raise ValueError("n_detected must lie between 0 and n_replicates")
    finite_power = out["empirical_power"].notna()
    if ((out.loc[finite_power, "empirical_power"] < 0) | (out.loc[finite_power, "empirical_power"] > 1)).any():
        raise ValueError("empirical_power must lie in [0, 1]")

    observed = out["n_replicates"].gt(0)
    expected = out.loc[observed, "n_detected"] / out.loc[observed, "n_replicates"]
    if not np.allclose(
        out.loc[observed, "empirical_power"], expected, atol=1e-9, rtol=1e-9
    ):
        raise ValueError("empirical_power is inconsistent with n_detected / n_replicates")
    if (out.loc[~observed, "n_detected"] != 0).any():
        raise ValueError("n_detected must be 0 when n_replicates is 0")

    if "expected_replicates" in out.columns:
        out["expected_replicates"] = pd.to_numeric(out["expected_replicates"], errors="coerce")
        if out["expected_replicates"].isna().any() or (out["expected_replicates"] <= 0).any():
            raise ValueError("expected_replicates must be positive")
        if (out["n_replicates"] > out["expected_replicates"]).any():
            raise ValueError("n_replicates cannot exceed expected_replicates")

    duplicate_cols = [
        "dataset",
        "mode",
        "pair_id",
        "direction",
        "effect_percent",
        "cells_per_guide",
        "depth_multiplier",
    ]
    if out.duplicated(duplicate_cols).any():
        raise ValueError("Analysis 3 artifact contains duplicate pair/design rows")

    out["cells_per_guide"] = out["cells_per_guide"].astype(int)
    out["n_detected"] = out["n_detected"].astype(int)
    out["n_replicates"] = out["n_replicates"].astype(int)
    if "expected_replicates" in out.columns:
        out["expected_replicates"] = out["expected_replicates"].astype(int)
    return out.reset_index(drop=True)


def available_dataset_modes(frame: pd.DataFrame) -> list[tuple[str, str]]:
    validate_analysis3_artifact(frame)
    pairs = frame[["dataset", "mode"]].drop_duplicates()
    return sorted(
        ((str(r.dataset), str(r.mode)) for r in pairs.itertuples(index=False)),
        key=lambda dm: (dataset_sort_key(dm[0]), dm[1]),
    )


def available_directions(frame: pd.DataFrame, dataset: str | None = None) -> list[str]:
    work = validate_analysis3_artifact(frame)
    if dataset is not None:
        work = work.loc[work["dataset"].astype(str).eq(str(dataset))]
    found = set(work["direction"])
    return [d for d in DIRECTIONS if d in found]


def _match_direction(frame: pd.DataFrame, direction: str | None) -> pd.Series:
    if direction is None:
        return pd.Series(True, index=frame.index)
    return frame["direction"].astype(str).eq(str(direction))


def available_pairs(frame: pd.DataFrame, dataset: str, mode: str) -> pd.DataFrame:
    """One searchable choice per measured perturbation–gene pair."""
    work = validate_analysis3_artifact(frame)
    work = work.loc[work["dataset"].astype(str).eq(dataset) & work["mode"].astype(str).eq(mode)]
    return work[["pair_id", "element", "gene", "gene_symbol", "baseline_expression"]].drop_duplicates("pair_id").sort_values(["element", "gene_symbol", "pair_id"]).reset_index(drop=True)


def pair_design_curves(frame: pd.DataFrame, pair_id: str, dataset: str, mode: str,
                       effect_percent: float, depth_multiplier: float,
                       cells_per_guide: int, direction: str | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Power for one pair while varying cells or depth independently."""
    work = validate_analysis3_artifact(frame)
    work = work.loc[
        work["pair_id"].astype(str).eq(str(pair_id))
        & work["dataset"].astype(str).eq(dataset)
        & work["mode"].astype(str).eq(mode)
        & _match_float(work["effect_percent"], effect_percent)
        & _match_direction(work, direction)
    ]
    cells = work.loc[_match_float(work["depth_multiplier"], depth_multiplier)].sort_values("cells_per_guide")
    depths = work.loc[work["cells_per_guide"].eq(cells_per_guide)].sort_values("depth_multiplier")
    return cells.reset_index(drop=True), depths.reset_index(drop=True)


def _match_float(series: pd.Series, value: float) -> pd.Series:
    return np.isclose(pd.to_numeric(series, errors="coerce"), float(value), rtol=0, atol=1e-9)


def filter_pair_power(
    frame: pd.DataFrame,
    *,
    dataset: str,
    mode: str,
    effect_percent: float,
    cells_per_guide: int,
    depth_multiplier: float,
    min_expression: float = 0.0,
    direction: str | None = None,
) -> pd.DataFrame:
    if min_expression < 0:
        raise ValueError("min_expression must be non-negative")
    work = validate_analysis3_artifact(frame)
    mask = (
        work["dataset"].astype(str).eq(str(dataset))
        & work["mode"].astype(str).eq(str(mode))
        & _match_float(work["effect_percent"], effect_percent)
        & work["cells_per_guide"].eq(int(cells_per_guide))
        & _match_float(work["depth_multiplier"], depth_multiplier)
        & _match_direction(work, direction)
        & (work["baseline_expression"] >= float(min_expression))
    )
    return work.loc[mask].sort_values("pair_id", kind="stable").reset_index(drop=True)



def design_replicate_progress(current: pd.DataFrame) -> dict[str, int | bool]:
    if "n_replicates" not in current.columns:
        raise ValueError("current design table must contain n_replicates")
    reps = pd.to_numeric(current["n_replicates"], errors="coerce").dropna().astype(int)
    completed = int(reps.max()) if len(reps) else 0
    if "expected_replicates" in current.columns:
        expected_vals = pd.to_numeric(current["expected_replicates"], errors="coerce").dropna().astype(int)
        expected = int(expected_vals.max()) if len(expected_vals) else completed
    else:
        expected = completed
    return {
        "completed": completed,
        "expected": expected,
        "is_provisional": completed < expected,
    }

def current_design_summary(current: pd.DataFrame, target_power: float) -> dict[str, float | int]:
    if not 0 < target_power <= 1:
        raise ValueError("target_power must be in (0, 1]")
    if "empirical_power" not in current.columns:
        raise ValueError("current design table must contain empirical_power")
    power = pd.to_numeric(current["empirical_power"], errors="coerce")
    power = power[np.isfinite(power)]
    n_pairs = int(len(power))
    n_powered = int((power >= float(target_power)).sum())
    return {
        "n_pairs": n_pairs,
        "n_powered": n_powered,
        "fraction_powered": (n_powered / n_pairs) if n_pairs else np.nan,
        "median_empirical_power": float(power.median()) if n_pairs else np.nan,
        "mean_empirical_power": float(power.mean()) if n_pairs else np.nan,
    }


def _base_subset(
    frame: pd.DataFrame,
    *,
    dataset: str,
    mode: str,
    effect_percent: float,
    min_expression: float,
    direction: str | None = None,
) -> pd.DataFrame:
    work = validate_analysis3_artifact(frame)
    return work.loc[
        work["dataset"].astype(str).eq(str(dataset))
        & work["mode"].astype(str).eq(str(mode))
        & _match_float(work["effect_percent"], effect_percent)
        & _match_direction(work, direction)
        & (work["baseline_expression"] >= float(min_expression))
    ].copy()


def fraction_powered_vs_cells(
    frame: pd.DataFrame,
    *,
    dataset: str,
    mode: str,
    effect_percent: float,
    depth_multiplier: float,
    target_power: float,
    min_expression: float = 0.0,
    direction: str | None = None,
) -> pd.DataFrame:
    work = _base_subset(
        frame,
        dataset=dataset,
        mode=mode,
        effect_percent=effect_percent,
        min_expression=min_expression,
        direction=direction,
    )
    work = work.loc[_match_float(work["depth_multiplier"], depth_multiplier)]
    rows = []
    for cpg, group in work.groupby("cells_per_guide", sort=True):
        summary = current_design_summary(group, target_power)
        rows.append({"cells_per_guide": int(cpg), **summary})
    return pd.DataFrame(rows)


def fraction_powered_vs_depth(
    frame: pd.DataFrame,
    *,
    dataset: str,
    mode: str,
    effect_percent: float,
    cells_per_guide: int,
    target_power: float,
    min_expression: float = 0.0,
    direction: str | None = None,
) -> pd.DataFrame:
    work = _base_subset(
        frame,
        dataset=dataset,
        mode=mode,
        effect_percent=effect_percent,
        min_expression=min_expression,
        direction=direction,
    )
    work = work.loc[work["cells_per_guide"].eq(int(cells_per_guide))]
    rows = []
    for depth, group in work.groupby("depth_multiplier", sort=True):
        summary = current_design_summary(group, target_power)
        rows.append({"depth_multiplier": float(depth), **summary})
    return pd.DataFrame(rows)


def summarize_power_by_expression_decile(
    current: pd.DataFrame,
    target_power: float,
    *,
    n_bins: int = 10,
) -> pd.DataFrame:
    if n_bins < 1:
        raise ValueError("n_bins must be positive")
    required = {"baseline_expression", "empirical_power"}
    missing = sorted(required - set(current.columns))
    if missing:
        raise ValueError("current design table is missing: " + ", ".join(missing))

    work = current[["baseline_expression", "empirical_power"]].copy()
    work["baseline_expression"] = pd.to_numeric(work["baseline_expression"], errors="coerce")
    work["empirical_power"] = pd.to_numeric(work["empirical_power"], errors="coerce")
    work = work.loc[
        np.isfinite(work["baseline_expression"]) & np.isfinite(work["empirical_power"])
    ].sort_values("baseline_expression", kind="stable").reset_index(drop=True)

    cols = [
        "expression_bin",
        "expression_label",
        "n_pairs",
        "n_powered",
        "fraction_powered",
        "expression_min",
        "expression_max",
        "median_empirical_power",
        "mean_empirical_power",
    ]
    if work.empty:
        return pd.DataFrame(columns=cols)

    rows = []
    for label, interval, group in _expression_quantile_groups(work, "baseline_expression", n_bins):
        powered = group["empirical_power"] >= float(target_power)
        rows.append(
            {
                "expression_bin": label,
                "expression_label": interval,
                "n_pairs": int(len(group)),
                "n_powered": int(powered.sum()),
                "fraction_powered": float(powered.mean()),
                "expression_min": float(group["baseline_expression"].min()),
                "expression_max": float(group["baseline_expression"].max()),
                "median_empirical_power": float(group["empirical_power"].median()),
                "mean_empirical_power": float(group["empirical_power"].mean()),
            }
        )
    return pd.DataFrame(rows, columns=cols)


def observed_effects_for_pairs(
    pair_power: pd.DataFrame,
    effects: pd.DataFrame,
    *,
    dataset: str,
    mode: str,
    fdr_threshold: float = 0.1,
    decreases_only: bool = True,
) -> pd.DataFrame:
    """Return observed effects for the pair universe used by Analysis 3.

    ``effects`` may be PerTurbo rc12 output or an older Cortado table (audit L3; see
    :func:`utils_analysis.observed.standardize_observed_results`). The effect (``posterior_mean``
    or ``laplace_mean``, a natural-log fold change) is converted to signed percent expression
    change; only pairs at q <= ``fdr_threshold`` are kept.
    """
    from .observed import standardize_observed_results

    if not 0 < float(fdr_threshold) <= 1:
        raise ValueError("fdr_threshold must be in (0, 1]")

    pairs = validate_analysis3_artifact(pair_power)
    pairs = pairs.loc[
        pairs["dataset"].astype(str).eq(str(dataset))
        & pairs["mode"].astype(str).eq(str(mode)),
        ["element", "gene"],
    ].drop_duplicates()

    work = standardize_observed_results(effects, require_effect=True)
    work = work.loc[np.isfinite(work["effect_lfc"]) & (work["q_value"] <= float(fdr_threshold))]
    pairs = pairs.astype({"element": str, "gene": str})
    work = pairs.merge(work, on=["element", "gene"], how="inner")
    work["observed_percent_change"] = 100.0 * (np.exp(work["effect_lfc"]) - 1.0)
    if decreases_only:
        work = work.loc[work["observed_percent_change"] < 0]
    return work.sort_values(["element", "gene"], kind="stable").reset_index(drop=True)



def observed_cis_effects_from_pair_table(
    pair_table: pd.DataFrame,
    effects: pd.DataFrame,
    *,
    fdr_threshold: float = 0.1,
    decreases_only: bool = False,
) -> pd.DataFrame:
    """Return significant observed effects across the full Gasperini cis-candidate universe.

    The cis universe is defined by the Gasperini pair table after removing NTC rows.
    Only element-gene pairs present in the effect table can contribute an observed effect.
    ``effects`` may be PerTurbo rc12 output or an older Cortado table (audit L3).
    """
    from .observed import standardize_observed_results

    pair_required = {"gRNAgroup", "general_group", "ENSG.targetgene"}
    pair_missing = sorted(pair_required - set(pair_table.columns))
    if pair_missing:
        raise ValueError("Gasperini pair table is missing: " + ", ".join(pair_missing))

    if not 0 < float(fdr_threshold) <= 1:
        raise ValueError("fdr_threshold must be in (0, 1]")

    pairs = pair_table.loc[
        pair_table["general_group"].astype(str).ne("NTC"),
        ["gRNAgroup", "ENSG.targetgene"],
    ].rename(columns={"gRNAgroup": "element", "ENSG.targetgene": "gene"})
    pairs["element"] = pairs["element"].astype(str)
    pairs["gene"] = pairs["gene"].astype(str)
    pairs = pairs.drop_duplicates(["element", "gene"])

    work = standardize_observed_results(effects, require_effect=True)
    work = work.loc[np.isfinite(work["effect_lfc"]) & (work["q_value"] <= float(fdr_threshold))]

    out = pairs.merge(work, on=["element", "gene"], how="inner")
    out["observed_percent_change"] = 100.0 * (np.exp(out["effect_lfc"]) - 1.0)
    if decreases_only:
        out = out.loc[out["observed_percent_change"] < 0]
    return out.sort_values(["element", "gene"], kind="stable").reset_index(drop=True)

def expression_power_comparison(
    frame: pd.DataFrame,
    *,
    dataset: str,
    mode: str,
    depth_multiplier: float,
    target_power: float,
    min_expression: float = 0.0,
    n_bins: int = 10,
    direction: str | None = None,
) -> pd.DataFrame:
    """Summarize adequately-powered fraction by expression bin for every effect/cell design."""
    work = validate_analysis3_artifact(frame)
    work = work.loc[
        work["dataset"].astype(str).eq(str(dataset))
        & work["mode"].astype(str).eq(str(mode))
        & _match_float(work["depth_multiplier"], depth_multiplier)
        & _match_direction(work, direction)
        & (work["baseline_expression"] >= float(min_expression))
    ].copy()

    rows: list[pd.DataFrame] = []
    for (effect, cpg), group in work.groupby(
        ["effect_percent", "cells_per_guide"], sort=True
    ):
        summary = summarize_power_by_expression_decile(
            group, target_power=target_power, n_bins=n_bins
        )
        if summary.empty:
            continue
        summary.insert(0, "cells_per_guide", int(cpg))
        summary.insert(0, "effect_percent", float(effect))
        rows.append(summary)
    if not rows:
        return pd.DataFrame(
            columns=[
                "effect_percent",
                "cells_per_guide",
                "expression_bin",
                "n_pairs",
                "n_powered",
                "fraction_powered",
                "expression_min",
                "expression_max",
                "median_empirical_power",
                "mean_empirical_power",
            ]
        )
    return pd.concat(rows, ignore_index=True)


def split_expression_power_by_cells(comparison: pd.DataFrame) -> dict[int, pd.DataFrame]:
    """Split expression-power summaries into one sorted panel per cells/guide design."""
    if comparison.empty:
        return {}
    required = {"cells_per_guide", "effect_percent", "expression_bin", "mean_empirical_power"}
    missing = sorted(required - set(comparison.columns))
    if missing:
        raise ValueError("expression-power comparison is missing: " + ", ".join(missing))

    panels: dict[int, pd.DataFrame] = {}
    for cpg, group in comparison.groupby("cells_per_guide", sort=True):
        panel = group.copy()
        panel["expression_bin"] = pd.to_numeric(panel["expression_bin"], errors="coerce")
        panel = panel.loc[
            panel["expression_bin"].notna()
            & pd.to_numeric(panel["mean_empirical_power"], errors="coerce").notna()
        ].sort_values(["effect_percent", "expression_bin"], kind="stable")
        if not panel.empty:
            panels[int(cpg)] = panel.reset_index(drop=True)
    return panels


# ---------------------------------------------------------------------------
# PerTurbo rc11 design-grid artifacts (default for Analysis 3)
# ---------------------------------------------------------------------------

def default_artifact_paths(artifact_dir: str | Path) -> dict[str, Path]:
    """Paths of the bundled design-grid artifacts, keyed by file stem."""
    base = Path(artifact_dir)
    return {stem: base / f"{stem}.parquet" for stem in RC11_STEMS}


def load_default_analysis3(artifact_dir: str | Path) -> dict[str, pd.DataFrame]:
    """Load and concatenate the two rc11 design-grid artifacts with companions.

    Returns ``power`` (design-level rows, Gasperini-like first), ``pairs`` (per-pair
    results with a ``dataset`` column; empty if no companion exists) and
    ``calibration`` (null calibration with a ``dataset`` column).
    """
    base = Path(artifact_dir)
    power_parts, pair_parts, calib_parts = [], [], []
    for stem, path in default_artifact_paths(base).items():
        if not path.exists():
            continue
        power = load_analysis3_artifact(path)
        names = power["dataset"].astype(str).unique().tolist()
        label = names[0] if len(names) == 1 else stem
        power_parts.append(power)
        pairs_path = base / f"{stem}_pairs.parquet"
        if pairs_path.exists():
            pairs = pd.read_parquet(pairs_path)
            pairs.insert(0, "dataset", label)
            pair_parts.append(pairs)
        calib_path = base / f"{stem}_calibration.csv"
        if calib_path.exists():
            calib = pd.read_csv(calib_path)
            calib.insert(0, "dataset", label)
            calib_parts.append(calib)
    if not power_parts:
        raise FileNotFoundError(f"No Analysis 3 design-grid artifacts found in {base}")
    power = pd.concat(power_parts, ignore_index=True)
    power = power.assign(_k=power["dataset"].map(lambda d: dataset_sort_key(d)[0])).sort_values("_k", kind="stable").drop(columns="_k").reset_index(drop=True)
    return {
        "power": power,
        "pairs": pd.concat(pair_parts, ignore_index=True) if pair_parts else pd.DataFrame(),
        "calibration": pd.concat(calib_parts, ignore_index=True) if calib_parts else pd.DataFrame(),
    }


def design_power_from_pairs(power: pd.DataFrame, pairs: pd.DataFrame, min_expression: float) -> pd.DataFrame:
    """Design-point power recomputed from the pairs that pass the expression filter (audit L2).

    A design-grid row summarizes every pair of its design point, and its ``baseline_expression``
    is their median, so filtering rows on it drops whole design points. Here each design-grid row
    (``pair_id`` = design point) gets ``n_detected``, ``n_replicates`` (pairs) and
    ``empirical_power`` from its tested pairs with ``exp(baseline_log_mean) >= min_expression``;
    rows of other artifacts are returned unchanged. A design point with no remaining pair gets
    no power (NaN), not zero.
    """
    if pairs.empty or "design_point" not in pairs.columns:
        return power
    work = pairs.copy()
    if "tested" in work:
        work = work.loc[work["tested"].astype(bool)]
    work = work.loc[np.exp(pd.to_numeric(work["baseline_log_mean"], errors="coerce")) >= float(min_expression)]
    agg = work.groupby(["dataset", "design_point", "depth_multiplier"], as_index=False).agg(
        _n_detected=("detected", "sum"), _n=("detected", "size"),
        _median_expression=("baseline_log_mean", lambda v: float(np.exp(np.median(v)))))
    out = power.copy()
    grid_rows = out["dataset"].astype(str).isin(set(pairs["dataset"].astype(str))) & out["pair_id"].astype(str).isin(
        set(pairs["design_point"].astype(str)))
    keyed = out.loc[grid_rows, ["dataset", "pair_id", "depth_multiplier"]].reset_index()
    keyed["depth_multiplier"] = keyed["depth_multiplier"].astype(float)
    agg["depth_multiplier"] = agg["depth_multiplier"].astype(float)
    merged = keyed.merge(agg.rename(columns={"design_point": "pair_id"}), on=["dataset", "pair_id", "depth_multiplier"], how="left").set_index("index")
    n = merged["_n"].fillna(0).astype(int)
    out.loc[merged.index, "n_replicates"] = n
    out.loc[merged.index, "n_detected"] = merged["_n_detected"].fillna(0).astype(int)
    out.loc[merged.index, "empirical_power"] = np.where(n > 0, merged["_n_detected"].fillna(0) / n.where(n > 0, 1), np.nan)
    out.loc[merged.index, "baseline_expression"] = merged["_median_expression"].fillna(0.0)
    return out


def default_cells_per_group(frame: pd.DataFrame, dataset: str, fallback: int = 100) -> int:
    """Grid value nearest the screen's median cells per guide/target; ``fallback`` if underivable."""
    cells = pd.to_numeric(
        frame.loc[frame["dataset"].astype(str).eq(str(dataset)), "cells_per_guide"], errors="coerce"
    ).dropna()
    if cells.empty:
        return int(fallback)
    grid = np.sort(cells.unique())
    median = float(np.median(grid))
    return int(grid[np.argmin(np.abs(grid - median))])


def filter_pairs(
    pairs: pd.DataFrame,
    *,
    dataset: str,
    effect_percent: float,
    cells_per_guide: int,
    depth_multiplier: float,
    direction: str | None = None,
    min_expression: float = 0.0,
) -> pd.DataFrame:
    """Per-pair results (replicate axis = pairs within a design point) at one design."""
    if pairs.empty:
        return pairs
    work = pairs.copy()
    work["direction"] = work["direction"].fillna(DEFAULT_DIRECTION).astype(str).str.lower() if "direction" in work else DEFAULT_DIRECTION
    mask = (
        work["dataset"].astype(str).eq(str(dataset))
        & _match_float(work["effect_percent"], effect_percent)
        & _match_float(work["cells_per_guide"], cells_per_guide)
        & _match_float(work["depth_multiplier"], depth_multiplier)
        & _match_direction(work, direction)
        & (np.exp(pd.to_numeric(work["baseline_log_mean"], errors="coerce")) >= float(min_expression))
    )
    return work.loc[mask].reset_index(drop=True)


def summarize_detection_by_expression_decile(pairs: pd.DataFrame, *, n_bins: int = 10) -> pd.DataFrame:
    """Detection rate by baseline-expression quantile bin (labels 1..k) over per-pair rows."""
    cols = ["expression_bin", "expression_label", "n_pairs", "n_detected", "detection_rate", "expression_min", "expression_max"]
    if pairs.empty:
        return pd.DataFrame(columns=cols)
    work = pd.DataFrame({
        "expr": np.exp(pd.to_numeric(pairs["baseline_log_mean"], errors="coerce")),
        "detected": pairs["detected"].astype(bool),
    }).dropna(subset=["expr"])
    if work.empty:
        return pd.DataFrame(columns=cols)
    rows = []
    for label, interval, g in _expression_quantile_groups(work, "expr", n_bins):
        rows.append({
            "expression_bin": label,
            "expression_label": interval,
            "n_pairs": int(len(g)),
            "n_detected": int(g["detected"].sum()),
            "detection_rate": float(g["detected"].mean()),
            "expression_min": float(g["expr"].min()),
            "expression_max": float(g["expr"].max()),
        })
    return pd.DataFrame(rows, columns=cols)


def _expression_quantile_groups(work: pd.DataFrame, column: str, n_bins: int):
    """Yield ``(bin label "1".."k", interval label, rows)`` for expression quantile bins.

    Bins are ``pd.qcut`` intervals of the expression values with duplicate edges
    dropped, so tied expression values always share a bin (collaborator feedback,
    Oct 2026); with heavy ties there are fewer than ``n_bins`` bins and bin sizes
    differ. A constant column gives one bin.
    """
    values = work[column]
    if values.nunique() == 1:
        yield "1", str(values.iloc[0]), work
        return
    n_actual = min(int(n_bins), len(work))
    quantile = pd.qcut(values, q=n_actual, duplicates="drop")
    for i, (interval, group) in enumerate(work.groupby(quantile, observed=True, sort=True), start=1):
        yield str(i), str(interval), group
