"""Figure 6 results from the PerTurbo rc12 simulations (read-only tables in artifacts/).

Written by ``scripts/rc12/export_fig6_artifacts.py`` from the finished runs:

* matched Figure 6 grids (Logan's design, 25 Nov 2026): fixed lnFC ln(0.65) applied once, the same
  planted pairs at every grid point, 20 replicates per point; Gasperini cis (high MOI, BH over the
  candidate pairs tested) and Replogle K562 GWPS trans (low MOI, BH over the full screen);
* native regulon heatmaps: fixed lnFC -0.25 on every CollecTRI target, one ideal guide, 2,000
  controls, 50 replicates, BH q < 0.10 within each regulon (GWPS main, K562 essential comparison).

Pure pandas; no Streamlit.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

FILES = {
    "grid": "fig6_rc12_grid_summary.csv",
    "pairs": "fig6_rc12_pair_power.parquet",
    "regulon": "fig6_rc12_regulon_summary.csv",
    "regulon_pairs": "fig6_rc12_regulon_pairs.csv.gz",
    "provenance": "fig6_rc12_provenance.json",
}
# Observed regulon recovery: re-read from Logan's locked rc13 fits (scripts/rc13/export_regulon_observed.py; a
# screen without an rc13 fit yet keeps its rc12 rows, column ``fit``).
OPTIONAL_FILES = {"effect_anchors": "fig6_rc12_effect_anchors.csv", "effect_anchor_pairs": "fig6_rc12_effect_anchor_pairs.csv.gz",
                  "regulon_observed": "regulon_observed_rc13.csv", "regulon_observed_targets": "regulon_observed_targets_rc13.csv.gz",
                  "regulon_effects": "fig6_rc12_regulon_effects.csv"}
SCREENS = {"gasperini_cis": "Enhancer screen (Gasperini 2019, cis)",
           "gwps_trans": "Genome-wide knockdown screen (Replogle 2022 GWPS, trans)"}
SCREEN_STORIES = {
    "gasperini_cis": ("CRISPRi enhancer screen in K562 cells, many guides per cell (high MOI). Each true effect is an "
                      "enhancer lowering the expression of one nearby gene (a cis effect)."),
    "gwps_trans": ("Genome-wide CRISPRi knockdown screen in K562 cells, one perturbation per cell (low MOI). Each true "
                   "effect is a knocked-down gene lowering the expression of one of its downstream genes (a trans effect)."),
}
REGULON_SCREENS = {"gwps": "Genome-wide screen (Replogle GWPS)", "k562_essential": "Essential-gene screen (Replogle K562 essential)"}
REGULON_METRICS = {"mean_power": "Mean power of the targets", "median_power": "Median power of the targets",
                   "fraction_at_80pct": "Share of targets with ≥ 80 % power"}
TERTILES = ("low", "mid", "high")
REFERENCE_CELLS = 200


def available(artifact_dir: str | Path) -> bool:
    folder = Path(artifact_dir)
    return all((folder / name).is_file() for name in FILES.values())


def signature(artifact_dir: str | Path) -> tuple:
    folder = Path(artifact_dir)
    return tuple((name, (folder / name).stat().st_mtime_ns) for name in FILES.values() if (folder / name).is_file())


def load(artifact_dir: str | Path) -> dict:
    folder = Path(artifact_dir)
    missing = [name for name in FILES.values() if not (folder / name).is_file()]
    if missing:
        raise FileNotFoundError("Missing Figure 6 artifacts: " + ", ".join(missing))
    grid = pd.read_csv(folder / FILES["grid"])
    pairs = pd.read_parquet(folder / FILES["pairs"])
    regulon = pd.read_csv(folder / FILES["regulon"])
    regulon_pairs = pd.read_csv(folder / FILES["regulon_pairs"])
    provenance = json.loads((folder / FILES["provenance"]).read_text())
    for frame in (grid, pairs):
        frame["depth"] = frame["depth"].astype(float)
        frame["cells_level"] = frame["cells_level"].astype(int)
    # Optional: observed regulon recovery in the real screens (Figure 6i; scripts/rc12/export_regulon_observed.py)
    observed = folder / OPTIONAL_FILES["regulon_observed"]
    observed_targets = folder / OPTIONAL_FILES["regulon_observed_targets"]
    return {"grid": grid, "pairs": pairs, "regulon": regulon, "regulon_pairs": regulon_pairs, "provenance": provenance,
            "regulon_observed": pd.read_csv(observed) if observed.is_file() else pd.DataFrame(),
            "regulon_observed_targets": pd.read_csv(observed_targets) if observed_targets.is_file() else pd.DataFrame(),
            "regulon_effects": (pd.read_csv(folder / OPTIONAL_FILES["regulon_effects"])
                                if (folder / OPTIONAL_FILES["regulon_effects"]).is_file() else pd.DataFrame()),
            # direct simulations at other effect sizes (Figure 5d points; export_fig6_artifacts.py)
            "effect_anchors": (pd.read_csv(folder / OPTIONAL_FILES["effect_anchors"])
                               if (folder / OPTIONAL_FILES["effect_anchors"]).is_file() else pd.DataFrame()),
            # the same simulations per planted pair, so the points can follow the page's expression filter
            "effect_anchor_pairs": (pd.read_csv(folder / OPTIONAL_FILES["effect_anchor_pairs"])
                                    if (folder / OPTIONAL_FILES["effect_anchor_pairs"]).is_file() else pd.DataFrame())}


def observed_recovery(observed: pd.DataFrame, regulon: str) -> pd.DataFrame:
    """Real-screen recovery of one regulon: one row per screen, the construct with the most cells."""
    if observed.empty:
        return observed
    out = observed.loc[observed["regulon"].astype(str).eq(regulon)]
    return out.sort_values("cells", ascending=False).drop_duplicates("screen").reset_index(drop=True)


# ---- screen-wide grids (A3) -------------------------------------------------
def _screen(frame: pd.DataFrame, screen: str) -> pd.DataFrame:
    out = frame.loc[frame["screen"].astype(str).eq(screen)]
    if out.empty:
        raise ValueError(f"No Figure 6 grid rows for screen {screen!r}")
    return out


def cells_curve(grid: pd.DataFrame, screen: str, depth: float = 1.0) -> pd.DataFrame:
    """Recovery of planted pairs vs cells at one depth, with a 95 % Monte Carlo band."""
    out = _screen(grid, screen)
    out = out.loc[np.isclose(out["depth"], depth)].sort_values("cells_level").copy()
    half = 1.96 * out["planted_recovery_mc_se"]
    out["lo"] = (out["planted_recovery_mean"] - half).clip(0, 1)
    out["hi"] = (out["planted_recovery_mean"] + half).clip(0, 1)
    return out.reset_index(drop=True)


def depth_curve(grid: pd.DataFrame, screen: str, cells: int = REFERENCE_CELLS) -> pd.DataFrame:
    out = _screen(grid, screen)
    out = out.loc[out["cells_level"].eq(int(cells))].sort_values("depth").copy()
    half = 1.96 * out["planted_recovery_mc_se"]
    out["lo"] = (out["planted_recovery_mean"] - half).clip(0, 1)
    out["hi"] = (out["planted_recovery_mean"] + half).clip(0, 1)
    return out.reset_index(drop=True)


def tertile_curves(grid: pd.DataFrame, screen: str, depth: float = 1.0) -> dict[str, pd.DataFrame]:
    """Recovery by expression tertile of the planted genes (low/mid/high) vs cells."""
    base = cells_curve(grid, screen, depth)
    return {t: base[["cells_level", f"recovery_{t}_expression"]].rename(columns={f"recovery_{t}_expression": "recovery"})
            for t in TERTILES}


def quartile_curves(pairs: pd.DataFrame, screen: str, depth: float = 1.0, n: int = 4) -> tuple[dict[str, pd.DataFrame], list[float]]:
    """Recovery vs cells for the planted genes split into n expression groups Q1 (lowest) to Qn (Figure 6f; quintiles in Figure 5).

    Returns per-group frames (cells_level, recovery, n_pairs) and the group edges in mean UMIs per cell.
    """
    out = _screen(pairs, screen)
    out = out.loc[np.isclose(out["depth"], depth)].copy()
    per_pair = out.drop_duplicates(["element", "gene_id"])[["element", "gene_id", "population_mean_umis"]]
    codes, edges = pd.qcut(per_pair["population_mean_umis"], n, labels=[f"Q{i}" for i in range(1, n + 1)], retbins=True)
    out = out.merge(per_pair.assign(quartile=codes.astype(str))[["element", "gene_id", "quartile"]], on=["element", "gene_id"])
    curves = {q: g.groupby("cells_level", as_index=False).agg(recovery=("pair_power", "mean"), n_pairs=("pair_power", "size"))
              for q, g in out.groupby("quartile")}
    return curves, [float(e) for e in edges]


def fraction_powered(pairs: pd.DataFrame, screen: str, target_power: float, depth: float | None = 1.0,
                     cells: int | None = None) -> pd.DataFrame:
    """Share of planted pairs whose power over replicates reaches ``target_power``, per grid point."""
    out = _screen(pairs, screen)
    if depth is not None:
        out = out.loc[np.isclose(out["depth"], depth)]
    if cells is not None:
        out = out.loc[out["cells_level"].eq(int(cells))]
    grouped = out.groupby(["cells_level", "depth"], as_index=False).agg(
        n_pairs=("pair_power", "size"), n_powered=("pair_power", lambda p: int((p >= target_power - 1e-12).sum())),
        median_pair_power=("pair_power", "median"))
    grouped["fraction_powered"] = grouped["n_powered"] / grouped["n_pairs"]
    return grouped.sort_values(["depth", "cells_level"]).reset_index(drop=True)


def point_summary(grid: pd.DataFrame, screen: str, cells: int, depth: float) -> pd.Series:
    out = _screen(grid, screen)
    hit = out.loc[out["cells_level"].eq(int(cells)) & np.isclose(out["depth"], depth)]
    if hit.empty:
        raise ValueError(f"No grid point at {cells} cells and {depth}x depth for {screen}")
    return hit.iloc[0]


def grid_points(grid: pd.DataFrame, screen: str) -> list[tuple[int, float]]:
    out = _screen(grid, screen)
    return sorted(zip(out["cells_level"].astype(int), out["depth"].astype(float)), key=lambda p: (p[1] != 1.0, p[0], p[1]))


def pairs_at(pairs: pd.DataFrame, screen: str, cells: int, depth: float) -> pd.DataFrame:
    out = _screen(pairs, screen)
    return out.loc[out["cells_level"].eq(int(cells)) & np.isclose(out["depth"], depth)].reset_index(drop=True)


def reference_screen(provenance: dict, screen: str) -> dict:
    """The real screen a grid was simulated from: mean UMIs per cell (= 1x depth), cells, perturbation units."""
    ref = provenance.get("grids", {}).get(screen, {}).get("reference_screen")
    if not ref:
        raise KeyError(f"No reference-screen summary for {screen!r}; rerun scripts/rc12/export_fig6_artifacts.py")
    return ref


def umis_per_cell(provenance: dict, screen: str, depth: float) -> float:
    return float(depth) * float(reference_screen(provenance, screen)["mean_umis_per_cell"])


def design_label(cells: int, umis: float, unit: str) -> str:
    """'200 cells per guide · 18,200 UMIs per cell' (UMIs rounded to the nearest 100)."""
    return f"{int(cells):,} {unit} · {round(float(umis), -2):,.0f} UMIs per cell"


def tertile_bounds(pairs: pd.DataFrame, screen: str) -> tuple[float, float]:
    """Upper mean-UMI bounds of the low and mid expression tertiles of the planted genes."""
    out = _screen(pairs, screen).drop_duplicates(["element", "gene_id"])
    low = out.loc[out["expression_tertile"].eq("low"), "population_mean_umis"].max()
    mid = out.loc[out["expression_tertile"].eq("mid"), "population_mean_umis"].max()
    return float(low), float(mid)


def power_by_expression(pairs: pd.DataFrame, n_bins: int = 8) -> pd.DataFrame:
    """Binned mean power along log population-mean expression (the Fig. 6d line)."""
    if pairs.empty:
        return pd.DataFrame(columns=["population_mean_umis", "pair_power", "n_pairs"])
    x = np.log10(pairs["population_mean_umis"].clip(lower=1e-6))
    bins = pd.qcut(x, q=min(n_bins, x.nunique()), duplicates="drop")
    out = pairs.groupby(bins, observed=True).agg(
        population_mean_umis=("population_mean_umis", "median"), pair_power=("pair_power", "mean"),
        n_pairs=("pair_power", "size"))
    return out.reset_index(drop=True)


def expression_quantile_table(designs: dict[str, pd.DataFrame], n: int = 5) -> pd.DataFrame:
    """Average power per expression quantile of the true effects, one column per design (Figure 5c; app page 1).

    ``designs`` maps a design name to its true effects (``pairs_at``: element, gene_id, population_mean_umis, pair_power).
    The quantiles are equal-size groups of the first design's effects by the affected gene's mean UMIs per cell (Q1
    lowest); the same effects are compared across designs. Columns: group, umis_min, umis_max, n, and per design its
    mean power and the standard error of that mean over the group's effects (variation between effects)."""
    names = list(designs)
    base = designs[names[0]][["element", "gene_id", "population_mean_umis", "pair_power"]].rename(columns={"pair_power": names[0]})
    for name in names[1:]:
        base = base.merge(designs[name][["element", "gene_id", "pair_power"]].rename(columns={"pair_power": name}),
                          on=["element", "gene_id"])
    base["group"] = pd.qcut(base["population_mean_umis"].rank(method="first"), n, labels=[str(i) for i in range(1, n + 1)])
    agg = {"umis_min": ("population_mean_umis", "min"), "umis_max": ("population_mean_umis", "max"), "n": (names[0], "size")}
    for name in names:
        agg[name] = (name, "mean")
        agg[f"{name}_se"] = (name, lambda v: v.std(ddof=1) / np.sqrt(len(v)))
    return base.groupby("group", observed=True).agg(**agg).reset_index()


def effect_size_curve(designs: dict[str, tuple[pd.DataFrame, float, float]], engine, step: float = 2.0) -> pd.DataFrame:
    """Mean predicted power of the same true effects against the assumed effect (Figure 5d; app page 1).

    ``designs`` maps a name to (true effects with baseline_log_mean, cells, depth). ``engine`` is the calculator's cis
    power model (utils_analysis.engines.default_engine); it interpolates between the effect sizes it was simulated at and
    returns no estimate outside them, so the curve spans exactly its simulated range."""
    e_lo, e_hi = engine.support["effect_percent"]
    rows = []
    for name, (frame, cells, depth) in designs.items():
        mu = np.exp(frame["baseline_log_mean"].to_numpy(float))
        for eff in np.arange(e_lo, e_hi + 0.01, step):
            pw = engine.power(mu, cells, np.log(1 - eff / 100), depth)
            rows.append({"design": name, "cells": cells, "depth": depth, "effect_percent": float(eff),
                         "lfc": float(np.log(1 - eff / 100)), "mean_power": float(np.nanmean(pw)), "n_pairs": int(np.isfinite(pw).sum())})
    return pd.DataFrame(rows)


def effect_anchor_points(anchors: pd.DataFrame, screen: str, cells: int, depth: float,
                         anchor_pairs: pd.DataFrame | None = None, keep: pd.DataFrame | None = None) -> list[tuple[float, float]]:
    """(effect %, average power) of the direct simulations at one design (Figure 5d points); empty when not simulated.

    With ``keep`` (true effects with element and gene_id, e.g. those passing an expression filter), each point is the
    average power over those effects only, from ``anchor_pairs`` (per planted pair, export_fig6_artifacts.py), so the
    points average the same effects as the model curve. Without ``keep`` the points average every planted effect.
    Raises ValueError when ``keep`` is given but the per-pair table is missing (a filtered curve must not be drawn
    against unfiltered points)."""
    if anchors is None or anchors.empty:
        return []
    a = anchors.loc[anchors["screen"].eq(screen) & anchors["cells_level"].eq(int(cells)) & np.isclose(anchors["depth"], float(depth))]
    if keep is None:
        return [(float(e), float(v)) for e, v in zip(a["effect_percent"], a["planted_recovery_mean"])]
    if anchor_pairs is None or anchor_pairs.empty:
        raise ValueError("effect_anchor_points: filtering by true effect needs the per-pair table "
                         "fig6_rc12_effect_anchor_pairs.csv.gz (scripts/rc12/export_fig6_artifacts.py)")
    ap = anchor_pairs.loc[anchor_pairs["screen"].eq(screen) & anchor_pairs["cells_level"].eq(int(cells))
                          & np.isclose(anchor_pairs["depth"], float(depth))]
    keys = keep[["element", "gene_id"]].astype(str).drop_duplicates()
    ap = ap.astype({"element": str, "gene_id": str}).merge(keys, on=["element", "gene_id"])
    means = ap.groupby("effect_percent")["pair_power"].mean()
    return [(float(e), float(means[e])) for e in a["effect_percent"] if e in means.index]


def simulated_effect_sizes(engine) -> list[float]:
    """The decreases (%) the cis power model was simulated at (marked on the effect-size curve)."""
    return sorted(float(x) for x in engine.pairs.loc[engine.pairs["direction"].eq("decrease"), "effect_percent"].unique())


# ---- regulon heatmap (A2) ---------------------------------------------------
OVERVIEW_LFC = float(np.log(0.65))   # the regulon overview shows a 35 % decrease, as in Figure 6


def regulon_overview_rows(data: dict, screen: str) -> pd.DataFrame:
    """Regulon rows for the overview: the 35 % decrease run when it exists (effect-size runs), else lnFC -0.25.

    Adds ``effect_percent`` (35 or 22) so captions can say which effect is shown.
    """
    effects = data.get("regulon_effects", pd.DataFrame())
    if len(effects):
        rows = effects.loc[effects["screen"].astype(str).eq(screen) & np.isclose(effects["lfc"], OVERVIEW_LFC, atol=1e-3)
                           & np.isclose(effects["depth"], 1.0)]
        if len(rows):
            return rows.assign(effect_percent=35)
    return data["regulon"].assign(effect_percent=22)


def regulon_table(summary: pd.DataFrame, screen: str, metric: str = "median_power") -> pd.DataFrame:
    """Regulon x cells-per-guide table of ``metric`` with target counts, sorted by power at 200 cells."""
    if metric not in REGULON_METRICS:
        raise ValueError(f"Unknown metric {metric!r}")
    out = summary.loc[summary["screen"].astype(str).eq(screen)]
    if out.empty:
        raise ValueError(f"No regulon rows for screen {screen!r}")
    table = out.pivot(index="regulon", columns="cells_per_guide", values=metric)
    table.columns = [int(c) for c in table.columns]
    counts = out.groupby("regulon")["n_targets"].first()
    sort_col = REFERENCE_CELLS if REFERENCE_CELLS in table.columns else table.columns[len(table.columns) // 2]
    table = table.assign(_sort=table[sort_col]).sort_values(["_sort"], ascending=False, kind="stable").drop(columns="_sort")
    table.attrs["n_targets"] = counts.reindex(table.index).astype(int)
    return table


def regulon_targets(regulon_pairs: pd.DataFrame, screen: str, regulon: str) -> pd.DataFrame:
    """Per-target power for one regulon (rows = targets, columns = cells per guide)."""
    out = regulon_pairs.loc[regulon_pairs["screen"].astype(str).eq(screen) & regulon_pairs["regulon"].astype(str).eq(regulon)]
    if out.empty:
        return pd.DataFrame()
    table = out.pivot(index="target", columns="cells_per_guide", values="power")
    table.columns = [int(c) for c in table.columns]
    return table.sort_values(list(table.columns), ascending=False)


def regulon_comparison(summary: pd.DataFrame, metric: str = "median_power", main: str = "gwps",
                       other: str = "k562_essential") -> pd.DataFrame:
    """Per regulon and cells per guide: main minus comparison screen (regulons in both only)."""
    a = summary.loc[summary["screen"].eq(main), ["regulon", "cells_per_guide", metric]]
    b = summary.loc[summary["screen"].eq(other), ["regulon", "cells_per_guide", metric]]
    both = a.merge(b, on=["regulon", "cells_per_guide"], suffixes=("_main", "_other"))
    both["difference"] = both[f"{metric}_main"] - both[f"{metric}_other"]
    return both


def effect_label(lfc: float) -> str:
    """lnFC -0.25 -> 'lnFC -0.25 (22 % decrease)'."""
    pct = 100 * (np.exp(lfc) - 1)
    return f"lnFC {lfc:+.2f} ({abs(pct):.0f} % {'decrease' if pct < 0 else 'increase'})"


def effect_size_table(effects: pd.DataFrame, screen: str, regulon: str, metric: str = "median_power",
                      depth: float = 1.0, max_cells: int = 800) -> pd.DataFrame:
    """Figure 6h: true lnFC (rows, largest increase first) x cells per guide for one regulon."""
    if effects.empty:
        return pd.DataFrame()
    out = effects.loc[effects["screen"].astype(str).eq(screen) & effects["regulon"].astype(str).eq(regulon)
                      & np.isclose(effects["depth"], depth) & effects["cells_per_guide"].le(max_cells)]
    if out.empty:
        return pd.DataFrame()
    table = out.pivot(index="lfc", columns="cells_per_guide", values=metric).sort_index(ascending=False)
    table.columns = [int(c) for c in table.columns]
    table.index = [effect_label(v) for v in table.index]
    table.attrs["n_targets"] = int(out["n_targets"].iloc[0])
    return table


# ---- expression filter and per-pair views (A3, completion plan S3/S4) --------
def eligible_pairs(pairs: pd.DataFrame, screen: str, min_umis: float = 0.0) -> pd.DataFrame:
    """Planted pairs of one screen whose affected gene has at least ``min_umis`` mean UMIs per cell."""
    out = _screen(pairs, screen)
    return out.loc[out["population_mean_umis"] >= float(min_umis)].reset_index(drop=True)


def recovery_by_design(pairs: pd.DataFrame) -> pd.Series:
    """Mean per-pair power (= share of true effects found per screen) for every design, indexed by (cells, depth)."""
    return pairs.groupby(["cells_level", "depth"])["pair_power"].mean()


def powered_by_expression(pairs_at_design: pd.DataFrame, target_power: float, n_bins: int = 5) -> pd.DataFrame:
    """Share of true effects at or above the target power in expression bins (equal-count bins of the eligible pairs)."""
    frame = pairs_at_design.copy()
    if frame.empty:
        return pd.DataFrame(columns=["expression_bin", "median_umis", "fraction_powered", "n_pairs", "n_powered"])
    frame["bin"] = pd.qcut(frame["population_mean_umis"], q=min(n_bins, frame["population_mean_umis"].nunique()),
                           duplicates="drop")
    frame["powered"] = frame["pair_power"] >= target_power - 1e-12
    out = frame.groupby("bin", observed=True).agg(median_umis=("population_mean_umis", "median"),
                                                  fraction_powered=("powered", "mean"), n_pairs=("powered", "size"),
                                                  n_powered=("powered", "sum")).reset_index()
    out["expression_bin"] = [f"{iv.left:.2g}–{iv.right:.2g}" for iv in out["bin"]]
    return out.drop(columns="bin")


# ---- a user's own screen simulation (scripts/simulate_screen.py) ------------
USER_FILES = {"grid": "screen_grid_summary.csv", "pairs": "screen_pair_power.parquet", "provenance": "screen_provenance.json"}
USER_SCREEN = "user_screen"


def user_available(folder: str | Path) -> bool:
    return bool(str(folder).strip()) and all((Path(folder) / name).is_file() for name in USER_FILES.values())


def load_user(folder: str | Path) -> dict:
    """Tables written by scripts/simulate_screen.py, in the same layout as the built-in screen grids."""
    folder = Path(folder)
    missing = [name for name in USER_FILES.values() if not (folder / name).is_file()]
    if missing:
        raise FileNotFoundError("Not a simulate_screen.py output folder; missing " + ", ".join(missing))
    grid = pd.read_csv(folder / USER_FILES["grid"])
    pairs = pd.read_parquet(folder / USER_FILES["pairs"])
    for frame in (grid, pairs):
        frame["depth"] = frame["depth"].astype(float)
        frame["cells_level"] = frame["cells_level"].astype(int)
    return {"grid": grid, "pairs": pairs, "provenance": json.loads((folder / USER_FILES["provenance"]).read_text())}


def user_designs(provenance: dict) -> tuple[list[tuple[int, float]], str]:
    """The designs a user simulation contains and its kind: "full" (every cells x depth) or "sampled" (cells at 1x plus
    depths at one cell number; simulate_screen.py's default). Older outputs without ``grid_kind`` are classified from
    their designs."""
    spec = provenance["grids"][USER_SCREEN].get("spec") or {}
    designs = sorted({(int(g["cells"]), float(g["depth"])) for g in spec.get("grid", [])})
    kind = spec.get("grid_kind")
    if kind is None:
        cells, depths = {c for c, _ in designs}, {d for _, d in designs}
        kind = "full" if len(designs) == len(cells) * len(depths) else "sampled"
    return designs, kind
