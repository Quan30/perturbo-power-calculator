#!/usr/bin/env python
"""Figure 5d: the direct simulations and the cis power model under the same detection rule (Luca's 16 Dec review, D).

Figure 5d's circles count a planted pair as found when BH q < 0.1 within the screen's 17,156 candidate tests; the cis
model's curves count a gene as detected when its p is at most the fixed cutoff taken from the real screen (largest CRT p
called at BH q < 0.1 among the real cis pairs; validation_cis_model/p_cutoff.json). This script re-reads the saved
simulated screens behind the circles (every replicate's p-values; no new simulation), calls them again under the model's
rule, and compares three numbers for the same 500 planted pairs, at the original (500 cells per guide, 1x) and the
recommended (500, 2x) design and 10/20/35/50 % decreases, overall and by expression quintile (panel c's quintiles):

    direct, BH q < 0.1        the circles of Figure 5d (checked against the shipped summaries)
    direct, p <= cutoff       the same simulated screens under the model's rule
    model                     the calculator's cis model (curves of Figure 5d) for each pair

The direct estimates come from PerTurbo 2.0.0rc12 simulations; the model was trained on rc13 simulations of every
Gasperini gene with one enhancer (artifacts/engine_rc12_gasperini_pairs.parquet), so "model - direct, same rule" still
contains model and version differences, while "direct BH - direct fixed p" is the detection-rule difference alone.

    cis_model_same_rule.py --grids <perturbo_rc12_runs>/grids --out <figure5_draft>/validation_cis_model_same_rule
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
from utils_analysis import fig6  # noqa: E402
from utils_analysis.engines import default_engine  # noqa: E402

ART = ROOT / "artifacts"
SCREEN = "gasperini_cis"
MAIN_RUN = "gasperini_cis_500"                       # the screen-design grid (35 %)
CELLS = 500
DEPTHS = (1.0, 2.0)
Q = 5
BH_Q = 0.1


def cutoff_p() -> float:
    """The model's fixed p cutoff (rc12 fit of the real screen, as the model's training rule; see cis_model_validation)."""
    obs = pd.read_parquet(ART / "gasperini_rc12_observed_cis.parquet", columns=["p_value", "q_value"])
    return float(obs.loc[obs["q_value"] < BH_Q, "p_value"].max())


def runs(grids: Path) -> list[tuple[Path, float]]:
    """(run folder, lnFC) of the 35 % grid and the effect-size runs of Figure 5d."""
    out = []
    for run in [grids / MAIN_RUN] + sorted(grids.glob(f"{MAIN_RUN}_eff*")):
        spec = json.loads((run / "design.json").read_text())
        out.append((run, float(spec.get("spec", spec)["lfc"])))
    return out


def per_pair(run: Path, depth: float, cut: float) -> pd.DataFrame:
    """Per planted pair: simulated screens, calls at BH q < 0.1 and at p <= cut, over every saved replicate."""
    tag = f"_c{CELLS}_d{depth:g}"
    objs = [d for d in (run / "runs").iterdir() if d.name.endswith(tag)]
    if len(objs) != 1:
        raise SystemExit(f"{run.name}: expected one design folder ending in {tag}, found {[d.name for d in objs]}")
    reps = sorted(objs[0].glob("rep*/pairs.parquet"))
    if not reps:
        raise SystemExit(f"{objs[0]}: no replicate pairs.parquet")
    parts = []
    for f in reps:
        p = pd.read_parquet(f, columns=["element", "gene_id", "planted", "p_value", "q_family"])
        p = p.loc[p["planted"]]
        parts.append(pd.DataFrame({"element": p["element"].astype(str), "gene_id": p["gene_id"].astype(str),
                                   "bh": (p["q_family"] < BH_Q).astype(int), "fixed": (p["p_value"] <= cut).astype(int)}))
    a = pd.concat(parts, ignore_index=True)
    g = a.groupby(["element", "gene_id"]).agg(screens=("bh", "size"), bh=("bh", "sum"), fixed=("fixed", "sum")).reset_index()
    g["direct_bh"] = g["bh"] / g["screens"]
    g["direct_fixed"] = g["fixed"] / g["screens"]
    return g.drop(columns=["bh", "fixed"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--grids", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    cut = cutoff_p()
    data = fig6.load(ART)
    engine = default_engine("gasperini")
    pairs = fig6.pairs_at(data["pairs"], SCREEN, CELLS, 1.0)[["element", "gene_id", "population_mean_umis", "baseline_log_mean"]]
    pairs = pairs.astype({"element": str, "gene_id": str})
    pairs["quintile"] = pd.qcut(pairs["population_mean_umis"].rank(method="first"), Q, labels=False) + 1   # as panel c
    anchors = data["effect_anchors"]

    rows = []
    for run, lfc in runs(a.grids):
        pct = round(100 * (1 - np.exp(lfc)), 1)
        for depth in DEPTHS:
            g = per_pair(run, depth, cut).merge(pairs, on=["element", "gene_id"], how="inner", validate="one_to_one")
            if len(g) != len(pairs):
                raise SystemExit(f"{run.name} {depth}x: {len(g)} planted pairs matched, expected {len(pairs)}")
            shipped = anchors.loc[anchors["screen"].eq(SCREEN) & np.isclose(anchors["effect_percent"], pct)
                                  & anchors["cells_level"].eq(CELLS) & np.isclose(anchors["depth"], depth), "planted_recovery_mean"]
            if len(shipped) != 1 or not np.isclose(g["direct_bh"].mean(), float(shipped.iloc[0]), atol=1e-9):
                raise SystemExit(f"{run.name} {depth}x: BH recovery {g['direct_bh'].mean():.4f} != shipped circle {shipped.tolist()}")
            g["model"] = engine.power(np.exp(g["baseline_log_mean"].to_numpy(float)), CELLS, lfc, depth)
            rows.append(g.assign(effect_percent=pct, lfc=lfc, depth=depth, run=run.name))
    per = pd.concat(rows, ignore_index=True)
    per.to_csv(a.out / "per_pair.csv.gz", index=False)

    def summarise(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
        est = df.loc[np.isfinite(df["model"])]
        s = df.groupby(keys).agg(pairs=("gene_id", "size"), screens=("screens", "min"),
                                 direct_bh=("direct_bh", "mean"), direct_fixed=("direct_fixed", "mean")).reset_index()
        m = est.groupby(keys).agg(pairs_with_model=("gene_id", "size"), model=("model", "mean"),
                                  direct_fixed_same_pairs=("direct_fixed", "mean")).reset_index()
        s = s.merge(m, on=keys, how="left")
        s["rule_gap, direct BH - direct fixed p (points)"] = 100 * (s["direct_bh"] - s["direct_fixed"])
        s["model - direct fixed p, same pairs (points)"] = 100 * (s["model"] - s["direct_fixed_same_pairs"])
        return s

    overall = summarise(per, ["effect_percent", "depth"])
    quint = summarise(per, ["effect_percent", "depth", "quintile"])
    ranges = pairs.groupby("quintile")["population_mean_umis"].agg(["min", "max", "median", "size"]).reset_index()
    overall.to_csv(a.out / "by_design.csv", index=False)
    quint.to_csv(a.out / "by_design_and_quintile.csv", index=False)
    ranges.to_csv(a.out / "quintile_ranges.csv", index=False)
    gap_col = "model - direct fixed p, same pairs (points)"
    worst = quint.loc[quint[gap_col].abs().idxmax()]
    worst_all = overall.loc[overall[gap_col].abs().idxmax()]
    figure(overall, quint, a.out / "same_rule")
    readme(a.out, cut, overall, quint, ranges, worst, worst_all, per)
    print(overall.to_string(index=False))
    print(f"largest gap (quintile): {worst.to_dict()}")


def figure(overall: pd.DataFrame, quint: pd.DataFrame, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 7, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.5), layout="constrained")
    styles = {"direct_bh": ("direct, BH q < 0.1 (Figure 5d circles)", "o", "-"),
              "direct_fixed": ("direct, p ≤ cutoff (model's rule)", "s", "-"),
              "model": ("model (Figure 5d curves)", "", "--")}
    for ax, depth in zip(axes[:2], DEPTHS):
        o = overall.loc[np.isclose(overall["depth"], depth)].sort_values("effect_percent")
        for col, (lab, mk, ls) in styles.items():
            ax.plot(o["effect_percent"], 100 * o[col], marker=mk or None, ms=3, ls=ls, lw=1, label=lab)
        ax.set_xlabel("Decrease (%)")
        ax.set_ylabel("Average power (%)")
        ax.set_ylim(0, 100)
        ax.set_title(f"{'a' if depth == 1 else 'b'}  {CELLS} cells/guide, {depth:g}x, all 500 pairs", loc="left", fontsize=7.5)
    axes[0].legend(frameon=False, fontsize=5.5, loc="lower right")
    c = axes[2]
    for (pct, depth), part in quint.groupby(["effect_percent", "depth"]):
        part = part.sort_values("quintile")
        c.plot(part["quintile"], part["model - direct fixed p, same pairs (points)"], marker="o", ms=2.5, lw=0.8,
               ls="-" if depth == 1 else "--", label=f"{pct:g}%, {depth:g}x")
    c.axhline(0, color="#9aa0a6", lw=0.5)
    c.set_xticks(range(1, Q + 1), [f"Q{i}" for i in range(1, Q + 1)])
    c.set_xlabel("Expression quintile (Q1 lowest)")
    c.set_ylabel("Model − direct, same rule (points)")
    c.set_title("c  Gap by expression", loc="left", fontsize=7.5)
    c.legend(frameon=False, fontsize=5, ncol=2)
    for ext in ("pdf", "png"):
        fig.savefig(path.with_suffix(f".{ext}"), dpi=200)
    plt.close(fig)


def readme(out: Path, cut: float, overall: pd.DataFrame, quint: pd.DataFrame, ranges: pd.DataFrame, worst, worst_all,
           per: pd.DataFrame) -> None:
    gap = "model - direct fixed p, same pairs (points)"
    rule = "rule_gap, direct BH - direct fixed p (points)"
    n_no = int((~np.isfinite(per["model"])).sum() / max(per.groupby(["effect_percent", "depth"]).ngroups, 1))
    L = ["# Figure 5d: direct simulations vs the cis model under the same detection rule", "",
         f"Same {CELLS} cells per guide designs (1x and 2x), same 500 planted pairs, same saved simulated screens "
         f"({int(overall['screens'].min())} per design). Direct = PerTurbo 2.0.0rc12 simulations; model = the calculator's cis "
         "model (trained on rc13 simulations). Powers in %, gaps in percentage points. Model rule: p ≤ "
         f"{cut:.3g} (largest CRT p called at BH q < 0.1 among the real screen's cis pairs, rc12 fit). "
         f"Pairs outside the model's expression range (no estimate): {n_no} of 500.", "",
         "## Overall", "",
         "| decrease | depth | direct, BH q < 0.1 (circles) | direct, p ≤ cutoff | model | rule gap (BH − fixed p) | model − direct, same rule |",
         "|---|---|---|---|---|---|---|"]
    for _, r in overall.sort_values(["depth", "effect_percent"]).iterrows():
        L.append(f"| {r['effect_percent']:g}% | {r['depth']:g}x | {100 * r['direct_bh']:.1f} | {100 * r['direct_fixed']:.1f} | "
                 f"{100 * r['model']:.1f} | {r[rule]:+.1f} | {r[gap]:+.1f} |")
    L += ["", "## By expression quintile: model − direct, same rule (points)", "",
          "| decrease | depth | " + " | ".join(f"Q{i}" for i in range(1, Q + 1)) + " |", "|---|---|" + "---|" * Q]
    for (depth, pct), part in quint.groupby(["depth", "effect_percent"]):
        v = part.set_index("quintile")[gap]
        L.append(f"| {pct:g}% | {depth:g}x | " + " | ".join(f"{v.get(i, np.nan):+.1f}" for i in range(1, Q + 1)) + " |")
    L += ["", "Rule gap by quintile (direct BH − direct fixed p, points):", "",
          "| decrease | depth | " + " | ".join(f"Q{i}" for i in range(1, Q + 1)) + " |", "|---|---|" + "---|" * Q]
    for (depth, pct), part in quint.groupby(["depth", "effect_percent"]):
        v = part.set_index("quintile")[rule]
        L.append(f"| {pct:g}% | {depth:g}x | " + " | ".join(f"{v.get(i, np.nan):+.1f}" for i in range(1, Q + 1)) + " |")
    L += ["", "Quintiles (panel c's, fitted baseline mean UMIs per cell): " + "; ".join(
              f"Q{int(r.quintile)} {r['min']:.2g}–{r['max']:.2g} (median {r['median']:.2g})" for _, r in ranges.iterrows()) + ".", "",
          f"**Largest discrepancy, model − direct under the same rule:** {worst[gap]:+.1f} points in Q{int(worst['quintile'])} at "
          f"{worst['effect_percent']:g}% and {worst['depth']:g}x (model {100 * worst['model']:.1f}% vs direct "
          f"{100 * worst['direct_fixed_same_pairs']:.1f}%); over all 500 pairs, {worst_all[gap]:+.1f} points at "
          f"{worst_all['effect_percent']:g}% and {worst_all['depth']:g}x.", "",
          "Files: by_design.csv, by_design_and_quintile.csv, per_pair.csv.gz (every pair, run and design), quintile_ranges.csv, "
          "same_rule.pdf/png. Made by scripts/figure5/cis_model_same_rule.py from the saved simulated screens (no new simulation)."]
    (out / "README.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
