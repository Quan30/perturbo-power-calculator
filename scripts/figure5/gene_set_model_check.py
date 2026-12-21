#!/usr/bin/env python
"""Check of the gene-set power model (Figure 5g-i) directly on Gasperini (Luca's item 3; checklist point 6).

The gene-set model behind Figure 5g-i was trained on rc12 simulations of the genome-wide Replogle screen (one ideal
guide changing a whole regulon; BH q < 0.1 within the regulon) and is applied to the Gasperini screen. This script
reads the direct simulations of Gasperini made by scripts/rc12/grids/matched_grid.py with the spec
gasperini_geneset_gata1_rc13.json: the 500-pair grid's screen plus one enhancer that lowers the 65 eligible GATA1
targets of Figure 5g by 20 %, at Figure 5g's original (664 cells/guide, 1x) and recommended (701, 2x) designs,
simulated and analysed with PerTurbo v2.0.0rc13. For each target it compares the simulated power with the model's
prediction (figure5_draft/source_data/g_gene_set_genes.csv), with two detection rules:

  set rule     BH q < 0.1 within the 65 targets in each screen (the model's own rule);
  family rule  BH q < 0.1 over every pair tested in the screen (the candidate cis pairs plus the 65; closer to how
               the real screen's calls are made).

Outputs (--out): per_gene.csv, summary.csv, by_expression.csv, README.md, gene_set_model_check.png/pdf.

    gene_set_model_check.py --run <grids/gasperini_geneset_gata1_rc13> \\
        --model-table <figure5_draft/source_data/g_gene_set_genes.csv> --out <figure5_draft/validation_gene_set_model>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

Q = 0.10
DESIGN_OF = {"c664_d1": "original", "c701_d2": "recommended"}


def bh(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, float)
    q = np.full(p.shape, np.nan)
    ok = np.isfinite(p)
    if ok.any():
        pv = p[ok]
        order = np.argsort(pv, kind="stable")
        ranked = pv[order] * pv.size / np.arange(1, pv.size + 1)
        qq = np.empty_like(pv)
        qq[order] = np.minimum.accumulate(ranked[::-1])[::-1].clip(max=1.0)
        q[ok] = qq
    return q


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--model-table", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    design = json.loads((a.run / "design.json").read_text())
    set_element = design["spec"]["gene_set"]["element"]
    names = {o["index"]: o["name"] for o in design["objects"]}

    rows, screens = [], []
    for f in sorted((a.run / "runs").glob("obj*/rep*/pairs.parquet")):
        pr = pd.read_parquet(f)
        s = pr.loc[pr["element"].eq(set_element)].copy()
        s["q_set"] = bh(s["p_value"].to_numpy(float))
        obj = names[int(pr["object"].iloc[0])]
        rep = int(pr["replicate"].iloc[0])
        summ = json.loads((f.parent / "summary.json").read_text())
        screens.append({"design": DESIGN_OF.get(obj, obj), "replicate": rep, "tested": int(s["p_value"].notna().sum()),
                        "calls_set_rule": int((s["q_set"] < Q).sum()), "calls_family_rule": int((s["q_family"] < Q).sum()),
                        "null_element_fpr_p05": summ.get("null_element_fpr_p05"), "n_cells": summ.get("n_cells"),
                        "cells_per_guide_mean": summ.get("cells_per_guide_mean")})
        rows.append(s.assign(design=DESIGN_OF.get(obj, obj), replicate=rep)[["design", "replicate", "gene_id", "p_value", "q_set", "q_family"]])
    if not rows:
        raise SystemExit(f"no collected screens in {a.run}/runs")
    sim = pd.concat(rows, ignore_index=True)
    sim["set_rule"], sim["family_rule"] = sim["q_set"] < Q, sim["q_family"] < Q
    per = sim.groupby(["design", "gene_id"], as_index=False).agg(screens=("replicate", "nunique"),
                                                                  sim_power_set_rule=("set_rule", "mean"),
                                                                  sim_power_family_rule=("family_rule", "mean"))
    model = pd.read_csv(a.model_table)
    model = model.loc[model["power"].notna(), ["design", "gene_id", "gene_symbol", "reference_expression", "power"]]
    per = per.merge(model.rename(columns={"power": "model_power"}), on=["design", "gene_id"], how="left")
    per["error_set_rule"] = per["model_power"] - per["sim_power_set_rule"]
    per["error_family_rule"] = per["model_power"] - per["sim_power_family_rule"]
    edges = per.drop_duplicates("gene_id")["reference_expression"].quantile(np.linspace(0, 1, 6)).to_numpy()
    per["expression_quintile"] = np.clip(np.searchsorted(edges, per["reference_expression"], side="right"), 1, 5)
    per.sort_values(["design", "reference_expression"]).to_csv(a.out / "per_gene.csv", index=False)

    sc = pd.DataFrame(screens)
    summ = []
    for d, g in per.groupby("design"):
        s = sc.loc[sc.design.eq(d)]
        summ.append({"design": d, "screens": int(s.shape[0]), "targets": int(g.shape[0]),
                     "cells_per_guide_mean": float(s["cells_per_guide_mean"].mean()), "cells_per_screen": float(s["n_cells"].mean()),
                     "model_mean_power": float(g["model_power"].mean()),
                     "sim_mean_power_set_rule": float(g["sim_power_set_rule"].mean()),
                     "sim_mean_power_family_rule": float(g["sim_power_family_rule"].mean()),
                     "model_expected_calls": float(g["model_power"].sum()),
                     "sim_calls_per_screen_set_rule": float(s["calls_set_rule"].mean()),
                     "sim_calls_per_screen_family_rule": float(s["calls_family_rule"].mean()),
                     "model_targets_ge_80": int((g["model_power"] >= 0.8).sum()),
                     "sim_targets_ge_80_set_rule": int((g["sim_power_set_rule"] >= 0.8).sum()),
                     "mean_abs_error_set_rule": float(g["error_set_rule"].abs().mean()),
                     "max_abs_error_set_rule": float(g["error_set_rule"].abs().max()),
                     "mean_signed_error_set_rule": float(g["error_set_rule"].mean()),
                     "mean_abs_error_family_rule": float(g["error_family_rule"].abs().mean()),
                     "null_element_fpr_p05": float(s["null_element_fpr_p05"].mean())})
    summ = pd.DataFrame(summ)
    summ.to_csv(a.out / "summary.csv", index=False)
    byq = per.groupby(["design", "expression_quintile"], as_index=False).agg(
        targets=("gene_id", "count"), umis_min=("reference_expression", "min"), umis_max=("reference_expression", "max"),
        model=("model_power", "mean"), sim_set_rule=("sim_power_set_rule", "mean"), sim_family_rule=("sim_power_family_rule", "mean"),
        mean_abs_error_set_rule=("error_set_rule", lambda x: x.abs().mean()))
    byq.to_csv(a.out / "by_expression.csv", index=False)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"original": "#9aa0a6", "recommended": "#0072B2"}
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 4.0), layout="constrained", sharey=True)
    for ax, (d, g) in zip(axes, per.groupby("design")):
        ax.plot([0, 1], [0, 1], color="#5f6368", lw=0.8, ls=(0, (3, 2)))
        ax.scatter(g["model_power"], g["sim_power_set_rule"], s=22, color=colors.get(d, "#333"), edgecolor="white", lw=0.6, zorder=3)
        r = summ.loc[summ.design.eq(d)].iloc[0]
        ax.set_title(f"{d}: {r.cells_per_guide_mean:.0f} cells/guide, {r.screens} screens\nmean power model {100*r.model_mean_power:.1f} %, "
                     f"simulated {100*r.sim_mean_power_set_rule:.1f} %", fontsize=9, loc="left")
        ax.set_xlabel("Predicted power per target (gene-set model)")
        ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.02, 1.02); ax.set_aspect("equal")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Simulated power per target (Gasperini, rc13)")
    fig.suptitle("65 GATA1 targets lowered by 20 %: gene-set model vs direct simulation of Gasperini", fontsize=10, x=0.01, ha="left")
    for ext in ("png", "pdf"):
        fig.savefig(a.out / f"gene_set_model_check.{ext}", dpi=200)

    lines = ["# Gene-set power model checked directly on Gasperini (PerTurbo v2.0.0rc13)", "",
             f"Run: `{a.run}`. Model predictions: `{a.model_table}`. Detection: BH q < {Q} within the 65 targets (set rule, the "
             "model's own) or over every pair tested in the screen (family rule).", "",
             "| design | screens | model mean power | simulated, set rule | simulated, family rule | expected calls, model | calls per screen, set rule | targets ≥ 80 %, model / simulated | mean abs error per target (points) | largest (points) |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in summ.itertuples(index=False):
        lines.append(f"| {r.design} | {r.screens} | {100*r.model_mean_power:.1f} % | {100*r.sim_mean_power_set_rule:.1f} % | "
                     f"{100*r.sim_mean_power_family_rule:.1f} % | {r.model_expected_calls:.1f} | {r.sim_calls_per_screen_set_rule:.1f} | "
                     f"{r.model_targets_ge_80} / {r.sim_targets_ge_80_set_rule} | {100*r.mean_abs_error_set_rule:.1f} | {100*r.max_abs_error_set_rule:.1f} |")
    lines += ["", "By expression quintile (mean power, set rule): `by_expression.csv`; per target: `per_gene.csv`.",
              f"Null elements (50 non-targeting, every gene): p < 0.05 in "
              + ", ".join(f"{100*v:.1f} %" for v in summ["null_element_fpr_p05"]) + " of tests."]
    (a.out / "README.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
