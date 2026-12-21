#!/usr/bin/env python
"""200- vs 500-planted-pair Gasperini screen-design grids (Luca, 4 Dec 2026 call, item 2): what changes, and why.

Both grids use the same design seed, so the 200 planted pairs of the 200-pair grid are the first 200 of the 500-pair grid.
The total change in average power splits into
  * testing family: the same 200 pairs in the two runs (only the other planted pairs and the null background differ:
    planted share 1.1 % vs 2.9 % of the tested pairs, so BH calls are easier in the 500-pair run);
  * sampling: inside the 500-pair run, the 200 old pairs vs all 500 (same testing family; only which pairs were drawn).
Two kinds of uncertainty, reported apart (Luca's checklist, point 8):
  * bootstrap over pairs: 95 % intervals from 2,000 resamples of the pairs (which true effects were drawn);
  * Monte Carlo over repeated screens: the standard error of each run's average over its simulated screens
    (grid_summary.csv, planted_recovery_mc_se; for the whole run only, not for the 200-pair subset of the 500 run).
Expression quintiles are formed in each sample and also with the 200-pair grid's boundaries.

    compare_200_500.py --runs <perturbo_rc12_runs>/grids --out <figure5_draft>/comparison_200_500
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def load(run_dirs: list[Path]) -> tuple[pd.DataFrame, dict]:
    frames, designs = [], []
    for run in run_dirs:
        grid = pd.read_csv(run / "grid_summary.csv")[["object", "cells_level", "depth"]].rename(columns={"object": "object_name"})
        power = pd.read_parquet(run / "pair_power.parquet").drop(columns=["object"]).merge(grid, on="object_name")
        frames.append(power)
        designs.append(json.loads((run / "design.json").read_text()))
    d = designs[0]
    truth = pd.read_parquet(run_dirs[0] / "truth.parquet")
    pairs = pd.read_csv(run_dirs[0] / "pairs_to_test.csv") if (run_dirs[0] / "pairs_to_test.csv").exists() else truth
    counts = {"elements_simulated": int(d["spec"]["n_elements"]), "non_targeting_controls": int(d["spec"].get("n_ntc", 0)),
              "tested_pairs": int(d["n_pairs"]), "planted_pairs": int(d["n_planted"]),
              "null_pairs": int(d["n_pairs"]) - int(d["n_planted"]),
              "planted_share_percent": round(100 * int(d["n_planted"]) / int(d["n_pairs"]), 2),
              "distinct_genes_tested": int(pairs["gene_id" if "gene_id" in pairs else "gene"].nunique()),
              "distinct_planted_genes": int(truth.loc[truth["planted"], "gene_id"].nunique()),
              "elements_with_planted_pair": int(truth.loc[truth["planted"], "element"].nunique()),
              "replicates": int(d["spec"]["replicates"]), "lfc": float(d["spec"]["lfc"]), "design_seed": int(d["spec"]["design_seed"])}
    return pd.concat(frames, ignore_index=True), counts


def mc_se(run_dirs: list[Path]) -> dict:
    """(cells, depth) -> Monte Carlo standard error of the run's average power over its simulated screens."""
    out = {}
    for run in run_dirs:
        g = pd.read_csv(run / "grid_summary.csv")
        if "planted_recovery_mc_se" in g:
            out.update({(int(c), float(d)): float(v) for c, d, v in zip(g["cells_level"], g["depth"], g["planted_recovery_mc_se"])})
    return out


def boot_mean(values: np.ndarray, rng: np.random.Generator, n: int = 2000) -> tuple[float, float, float]:
    idx = rng.integers(0, len(values), (n, len(values)))
    means = values[idx].mean(axis=1)
    return float(values.mean()), float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261208)
    p200, c200 = load([args.runs / "gasperini_cis_grid", args.runs / "gasperini_cis_grid_depth"])
    p500, c500 = load([args.runs / "gasperini_cis_500"])
    mc200 = mc_se([args.runs / "gasperini_cis_grid", args.runs / "gasperini_cis_grid_depth"])
    mc500 = mc_se([args.runs / "gasperini_cis_500"])
    key = ["element", "gene_id"]
    old = set(map(tuple, p200[key].drop_duplicates().to_numpy()))
    new = set(map(tuple, p500[key].drop_duplicates().to_numpy()))
    nested = len(old & new)
    p500["in_200"] = [tuple(x) in old for x in p500[key].to_numpy()]
    designs = sorted(set(map(tuple, p200[["cells_level", "depth"]].drop_duplicates().to_numpy()))
                     & set(map(tuple, p500[["cells_level", "depth"]].drop_duplicates().to_numpy())))
    rows = []
    for cells, depth in designs:
        a = p200.loc[p200["cells_level"].eq(cells) & np.isclose(p200["depth"], depth)].set_index(key)["pair_power"]
        b = p500.loc[p500["cells_level"].eq(cells) & np.isclose(p500["depth"], depth)].set_index(key)
        same = b.loc[b["in_200"], "pair_power"].reindex(a.index)
        row = {"cells_level": int(cells), "depth": float(depth)}
        for name, v in (("run200_200pairs", a.to_numpy()), ("run500_same200", same.to_numpy()), ("run500_all500", b["pair_power"].to_numpy())):
            m, lo, hi = boot_mean(v, rng)
            row.update({name: m, f"{name}_lo": lo, f"{name}_hi": hi})
        diff = (same - a).to_numpy()                       # paired: the same pairs in the two testing families
        m, lo, hi = boot_mean(diff, rng)
        row.update({"run200_200pairs_mc_se": mc200.get((int(cells), float(depth)), np.nan),
                    "run500_all500_mc_se": mc500.get((int(cells), float(depth)), np.nan)})
        row.update({"family_effect": m, "family_effect_lo": lo, "family_effect_hi": hi,
                    "sampling_effect": row["run500_all500"] - row["run500_same200"], "total_change": row["run500_all500"] - row["run200_200pairs"]})
        rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(args.out / "average_power_by_design.csv", index=False)

    # expression quintiles at the original and recommended designs: each sample's own quintiles, and the 200-grid boundaries
    qrows = []
    for cells, depth, label in ((500, 1.0, "original"), (500, 2.0, "recommended")):
        a = p200.loc[p200["cells_level"].eq(cells) & np.isclose(p200["depth"], depth)]
        b = p500.loc[p500["cells_level"].eq(cells) & np.isclose(p500["depth"], depth)]
        edges = np.quantile(a["population_mean_umis"], np.linspace(0, 1, 6))
        edges[0], edges[-1] = -np.inf, np.inf
        for name, frame in (("200-pair grid", a), ("500-pair grid", b)):
            own = pd.qcut(frame["population_mean_umis"].rank(method="first"), 5, labels=[f"Q{i}" for i in range(1, 6)])
            fixed = pd.cut(frame["population_mean_umis"], edges, labels=[f"Q{i}" for i in range(1, 6)])
            for scheme, groups in (("own quintiles", own), ("200-grid boundaries", fixed)):
                for q, g in frame.groupby(groups, observed=True):
                    m, lo, hi = boot_mean(g["pair_power"].to_numpy(), rng)
                    qrows.append({"design": label, "grid": name, "grouping": scheme, "quintile": q, "n": len(g),
                                  "umis_min": g["population_mean_umis"].min(), "umis_max": g["population_mean_umis"].max(),
                                  "mean_power": m, "lo": lo, "hi": hi})
    quint = pd.DataFrame(qrows)
    quint.to_csv(args.out / "quintiles_original_recommended.csv", index=False)

    counts = {"200-pair grid": c200, "500-pair grid": c500, "planted pairs shared (nested)": nested}
    (args.out / "simulation_counts.json").write_text(json.dumps(counts, indent=1))
    key_rows = table.loc[table["cells_level"].isin([200, 500]) & table["depth"].isin([1.0, 2.0])]
    fmt = lambda r, n: f"{100 * r[n]:.1f}% ({100 * r[n + '_lo']:.1f}–{100 * r[n + '_hi']:.1f})"
    lines = ["# 200- vs 500-planted-pair Gasperini grids", "",
             "| | 200-pair grid | 500-pair grid |", "|---|---|---|"]
    for k in ("elements_simulated", "non_targeting_controls", "tested_pairs", "planted_pairs", "null_pairs", "planted_share_percent",
              "distinct_genes_tested", "distinct_planted_genes", "elements_with_planted_pair", "replicates", "lfc", "design_seed"):
        lines.append(f"| {k.replace('_', ' ')} | {c200[k]} | {c500[k]} |")
    lines += ["", f"Planted pairs shared: {nested} (the 200-pair grid's pairs are the first 200 of the 500).", "",
              "| design | 200-pair grid (200) | 500-pair grid, same 200 | 500-pair grid, all 500 | testing-family effect | sampling effect | total | Monte Carlo SE (200 / 500 run) |",
              "|---|---|---|---|---|---|---|---|"]
    for _, r in key_rows.iterrows():
        lines.append(f"| {int(r.cells_level)} cells/guide, {r.depth:g}× | {fmt(r, 'run200_200pairs')} | {fmt(r, 'run500_same200')} | "
                     f"{fmt(r, 'run500_all500')} | {100 * r.family_effect:+.1f} ({100 * r.family_effect_lo:+.1f} to "
                     f"{100 * r.family_effect_hi:+.1f}) | {100 * r.sampling_effect:+.1f} | {100 * r.total_change:+.1f} | "
                     f"{100 * r.run200_200pairs_mc_se:.2f} / {100 * r.run500_all500_mc_se:.2f} |")
    lines += ["", "Average power in % with its 95 % bootstrap interval over pairs (which true effects were drawn). Testing-family "
              "effect: the same 200 pairs, 500-pair run minus 200-pair run (paired). Sampling effect: all 500 minus the same 200, "
              "inside the 500-pair run. Monte Carlo SE: standard error of the run's average over its 20 simulated screens, in "
              "points (the simulation's own error for the planted effects; much smaller than the bootstrap over pairs).", ""]
    (args.out / "summary.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
