#!/usr/bin/env python
"""Validation report for the calculator's cis power model (Figure 5d curves, e–f; Luca's checklist, point 5).

The model (utils_analysis.empirical_power, trained on artifacts/engine_rc12_gasperini_pairs.parquet: every Gasperini gene,
one enhancer with 2 guides, 10,000 control cells, 50–2,000 cells per guide, 0.5–2x depth, 10/25/50 % decrease and increase,
10 simulated screens per design, PerTurbo 2.0.0rc13 39462f9) is checked in two ways, both broken down by expression level:

1. Hold-outs (as in scripts/rc12/build_engine_gasperini.py): refit without 200 cells per guide, without 1x depth, or without
   the 25 % effects, and predict what was left out.
2. Independent check: the 35 % decrease run on all 13,135 genes with 50 simulated screens per design
   (grids/gasperini_allgene_rc13), which the model never saw; per gene, then summarised by design and expression quintile.

It also records where the fixed p cutoff comes from (largest CRT p called at BH q < 0.1 among the real screen's cis pairs) and
what the same rule gives on the rc13 fit.

Expression quintiles are formed on the model's axis (exp(beta_0) of the Gasperini fit); each quintile's range is also given in
fitted baseline mean UMIs per cell (the figure's axis). Errors are in percentage points.

    cis_model_validation.py --grids <perturbo_rc12_runs>/grids --out <figure5_draft>/validation_cis_model
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from utils_analysis.empirical_power import EmpiricalPowerModel  # noqa: E402

ART = ROOT / "artifacts"
BASELINE = ROOT / "baselines" / "gasperini_atscale_rc13"
Q = 5
CHECK_RUN = "gasperini_allgene_rc13"


def quintile_of_group(groups: pd.Series, n_groups: int) -> pd.Series:
    """The pooled table's expression groups (quantiles of beta_0; -1 and n are the extreme genes) -> quintiles 1..5."""
    g = groups.clip(0, n_groups - 1)
    return (g * Q // n_groups + 1).astype(int)


def holdouts(table: pd.DataFrame) -> pd.DataFrame:
    n_groups = int(table["expression_group"].max())
    table = table.assign(quintile=quintile_of_group(table["expression_group"], n_groups))
    rows = []
    for label, mask in (("200 cells per guide", table["cells_per_guide"].eq(200)),
                        ("1x depth", np.isclose(table["depth_multiplier"], 1.0)),
                        ("25% effect (both directions)", np.isclose(table["effect_percent"], 25))):
        model = EmpiricalPowerModel.from_pairs(table.loc[~mask], f"holdout {label}")
        test = table.loc[mask].copy()
        test["pred"] = model.power(np.exp(test["baseline_log_mean"]), test["cells_per_guide"], test["lfc"], test["depth_multiplier"])
        test["obs"] = test["detections"] / test["simulations"]
        test = test.loc[np.isfinite(test["pred"])]
        for q, part in [("all", test)] + [(int(k), v) for k, v in test.groupby("quintile")]:
            w = part["simulations"].to_numpy(float)
            d = part.assign(wp=part["pred"] * w, wo=part["obs"] * w, w=w).groupby("design_point")[["wp", "wo", "w"]].sum()
            derr = (d["wp"] / d["w"] - d["wo"] / d["w"])
            rows.append({"held out": label, "expression quintile": q, "designs": len(d),
                         "design mean abs error (points)": 100 * float(derr.abs().mean()),
                         "design max abs error (points)": 100 * float(derr.abs().max()),
                         "design mean signed error, model - simulated (points)": 100 * float(derr.mean()),
                         "expression-group mean abs error (points)": 100 * float(np.average(np.abs(part["pred"] - part["obs"]), weights=w))})
    return pd.DataFrame(rows)


def allgene_check(grids: Path, model: EmpiricalPowerModel) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    run = grids / CHECK_RUN
    design = json.loads((run / "design.json").read_text())
    summary = pd.read_csv(run / "grid_summary.csv")
    genes = pd.read_parquet(run / "gene_power.parquet")
    points = summary[["object", "cells_level", "depth"]].rename(columns={"object": "object_name"})
    genes = genes.drop(columns=["object"], errors="ignore").merge(points, on="object_name", how="left", validate="many_to_one")
    genes = genes.loc[genes["depth"].le(2.0)].copy()
    genes["pred"] = model.power(np.exp(genes["baseline_log_mean"]), genes["cells_level"], float(design["lfc"]), genes["depth"])
    ref = pd.read_csv(BASELINE / "expression_reference.csv").set_index("gene_id")["population_mean_umis"]
    blm = genes.drop_duplicates("gene_id").set_index("gene_id")["baseline_log_mean"]
    quint = pd.Series(pd.qcut(blm.rank(method="first"), Q, labels=False) + 1, index=blm.index)
    genes["quintile"] = genes["gene_id"].map(quint)
    genes["mean_umis"] = genes["gene_id"].map(ref)
    ranges = genes.drop_duplicates("gene_id").groupby("quintile").agg(
        **{"exp(beta0) min": ("baseline_log_mean", lambda x: float(np.exp(x.min()))),
           "exp(beta0) max": ("baseline_log_mean", lambda x: float(np.exp(x.max()))),
           "fitted baseline mean UMIs per cell, median": ("mean_umis", "median"), "genes": ("gene_id", "nunique")}).reset_index()
    rows = []
    for (c, d, q), g in genes.groupby(["cells_level", "depth", "quintile"]):
        g = g.loc[np.isfinite(g["pred"])]
        if not len(g):
            continue
        rows.append({"cells per guide": int(c), "depth (x real screen)": float(d), "expression quintile": int(q), "genes": len(g),
                     "mean power, simulated (50 screens)": float(g["gene_power"].mean()), "mean power, model": float(g["pred"].mean()),
                     "mean signed error, model - simulated (points)": 100 * float((g["pred"] - g["gene_power"]).mean()),
                     "gene mean abs error (points)": 100 * float((g["pred"] - g["gene_power"]).abs().mean()),
                     "share >= 80%, simulated": float((g["gene_power"] >= 0.8).mean()),
                     "share >= 80%, model": float((g["pred"] >= 0.8).mean())})
    by = pd.DataFrame(rows)
    meta = {"run": str(run), "lfc": float(design["lfc"]), "replicates": sorted(summary["replicates"].unique().tolist()),
            "genes": int(genes["gene_id"].nunique()), "not_estimated": int((~np.isfinite(genes["pred"])).sum())}
    return by, ranges, meta


def cutoff_record() -> dict:
    out = {"rule": "largest CRT p-value called at BH q < 0.1 among the real Gasperini screen's cis pairs (frozen_cutoff, "
                   "scripts/rc12/grids/allgene_power.py)"}
    for name, file in (("rc12 fit (used by the simulations and the model)", "gasperini_rc12_observed_cis.parquet"),
                       ("rc13 fit (the locked manuscript fit)", "gasperini_rc13_observed_cis.parquet")):
        obs = pd.read_parquet(ART / file, columns=["p_value", "q_value"])
        called = obs.loc[obs["q_value"] < 0.1, "p_value"]
        out[name] = {"file": f"artifacts/{file}", "cis pairs": int(len(obs)), "called at q < 0.1": int(len(called)),
                     "cutoff p": float(called.max())}
    return out


def figure(hold: pd.DataFrame, by: pd.DataFrame, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 7, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.6), layout="constrained")
    h = hold.loc[hold["expression quintile"].ne("all")]
    labels = list(dict.fromkeys(h["held out"]))
    x = np.arange(1, Q + 1)
    for k, lab in enumerate(labels):
        part = h.loc[h["held out"].eq(lab)].sort_values("expression quintile")
        a.bar(x + (k - 1) * 0.26, part["design mean abs error (points)"], 0.26, label=lab)
    a.set_xticks(x, [f"Q{i}" for i in x])
    a.set_xlabel("Expression quintile (Q1 lowest)")
    a.set_ylabel("Mean abs error over designs (points)")
    a.set_title("a  Hold-outs: model refit without one level", loc="left", fontsize=7.5)
    a.legend(frameon=False, fontsize=6)
    one = by.loc[np.isclose(by["depth (x real screen)"], 1.0)]
    for c, part in one.groupby("cells per guide"):
        part = part.sort_values("expression quintile")
        line, = b.plot(part["expression quintile"], 100 * part["mean power, simulated (50 screens)"], marker="o", ms=3, lw=1,
                       label=f"{c} cells/guide")
        b.plot(part["expression quintile"], 100 * part["mean power, model"], ls="--", lw=1, color=line.get_color())
    b.set_xticks(x, [f"Q{i}" for i in x])
    b.set_xlabel("Expression quintile (Q1 lowest)")
    b.set_ylabel("Mean power (%)")
    b.set_title("b  35% decrease, all genes, 1x: simulated (solid) vs model (dashed)", loc="left", fontsize=7.5)
    b.legend(frameon=False, fontsize=5.5, ncol=2)
    for ext in ("pdf", "png"):
        fig.savefig(path.with_suffix(f".{ext}"), dpi=200)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--grids", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    table = pd.read_parquet(ART / "engine_rc12_gasperini_pairs.parquet")
    hold = holdouts(table)
    model = EmpiricalPowerModel.from_pairs(table, "gasperini rc13")
    by, ranges, meta = allgene_check(a.grids, model)
    cut = cutoff_record()
    hold.to_csv(a.out / "holdouts_by_expression.csv", index=False)
    by.to_csv(a.out / "allgene_35pct_by_design_and_expression.csv", index=False)
    ranges.to_csv(a.out / "expression_quintiles.csv", index=False)
    (a.out / "p_cutoff.json").write_text(json.dumps(cut, indent=1))
    figure(hold, by, a.out / "cis_model_validation")

    allrows = hold.loc[hold["expression quintile"].eq("all")]
    q_err = by.groupby("expression quintile")["gene mean abs error (points)"].agg(["mean", "max"])
    q_bias = by.groupby("expression quintile")["mean signed error, model - simulated (points)"].mean()
    c12, c13 = cut["rc12 fit (used by the simulations and the model)"], cut["rc13 fit (the locked manuscript fit)"]
    lines = ["# Cis power model: validation (Figure 5d curves, e–f)", "",
             "Model: utils_analysis.empirical_power, trained on every Gasperini gene (one enhancer, 2 guides, 10,000 controls, "
             "50–2,000 cells per guide, 0.5–2x depth, 10/25/50 % decrease and increase, 10 simulated screens per design; "
             "PerTurbo 2.0.0rc13 39462f9). Errors in percentage points; expression quintiles on the model's axis exp(beta0) "
             "(ranges in expression_quintiles.csv).", "",
             "## 1. Hold-outs (model refit without one level, then predicts it)", "",
             "| held out | designs | mean abs error over designs | largest | mean signed error (model − simulated) |", "|---|---|---|---|---|"]
    for r in allrows.itertuples(index=False):
        lines.append(f"| {r[0]} | {r[2]} | {r[3]:.1f} | {r[4]:.1f} | {r[5]:+.1f} |")
    lines += ["", "By expression quintile (mean abs error over designs, points):", "",
              "| held out | " + " | ".join(f"Q{i}" for i in range(1, Q + 1)) + " |", "|---" * (Q + 1) + "|"]
    for lab, part in hold.loc[hold["expression quintile"].ne("all")].groupby("held out", sort=False):
        vals = part.set_index("expression quintile")["design mean abs error (points)"]
        lines.append(f"| {lab} | " + " | ".join(f"{vals.get(i, np.nan):.1f}" for i in range(1, Q + 1)) + " |")
    lines += ["", f"## 2. Independent check: 35 % decrease, all {meta['genes']:,} genes, {meta['replicates'][0]} simulated screens per design",
              "", "Never seen by the model. Per gene, then by expression quintile over all designs (allgene_35pct_by_design_and_expression.csv):", "",
              "| expression quintile | gene mean abs error, average over designs | largest | mean signed error (model − simulated) |",
              "|---|---|---|---|"]
    for q in q_err.index:
        lines.append(f"| Q{q} | {q_err.loc[q, 'mean']:.1f} | {q_err.loc[q, 'max']:.1f} | {q_bias.loc[q]:+.1f} |")
    lines += ["", f"Gene-design pairs outside the model's support (no estimate): {meta['not_estimated']:,}.", "",
              "**What this shows.** Errors are largest for mid-expressed genes (Q2–Q4), where power rises steeply with cells and "
              "depth; in Q1 and Q5 power is near 0 or 100 % and errors are small. Within one quintile the error over designs is "
              "larger than for all genes together, because over- and underestimates in different quintiles partly cancel in a "
              "screen-wide average. The 200-cells hold-out is the hardest case: the model must bridge 100 to 500 cells.", "",
              "## 3. The fixed p cutoff", "",
              f"A gene counts as detected in a simulated screen when p ≤ {c12['cutoff p']:.3g}: the largest CRT p called at BH q < 0.1 "
              f"among the {c12['cis pairs']:,} cis pairs of our rc12 fit of the real Gasperini screen ({c12['called at q < 0.1']:,} called). "
              f"The same rule on the locked rc13 fit gives {c13['cutoff p']:.3g} ({c13['called at q < 0.1']:,} of {c13['cis pairs']:,} called). "
              "The cutoff is kept fixed as a reference, so every simulated design uses the same detection rule. It is the real screen's 10 % "
              "FDR cutoff, not a guarantee of 10 % FDR in a redesigned screen (a different design or number of tests changes the BH "
              "cutoff). Whether to keep it or recompute it with the final release is decided with the release (checklist points 1–2).",
              "", "Figure: cis_model_validation.pdf/png (a: hold-out error by expression quintile; b: simulated vs model at 1x depth).", ""]
    (a.out / "README.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
