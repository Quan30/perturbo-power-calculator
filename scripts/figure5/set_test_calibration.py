#!/usr/bin/env python
"""Calibration data for the gene-set test (Figure 5i; Luca's checklist point 6, for the discussion with Matthias).

The test (utils_analysis.gene_set_test): for one perturbation, a 2 x 2 table (set / background x called at q_global < 0.1 /
not), Pearson chi-square without continuity correction; "detected" when p < 0.05 and the set's call rate is higher. Here it
is applied to the real calls of the locked rc13 Replogle K562 essential fit (every perturbation x gene, 19.5 M tests), so
genes keep their real co-movement:

  A  97 non-targeting perturbations x CollecTRI regulons: false positives when nothing is perturbed but the set's genes
     move together (gene dependence).
  B  97 non-targeting perturbations x random gene sets matched to each regulon in size and expression: the same without
     co-regulation; A - B is the effect of genes responding together.
  C  targeting perturbations x the same random sets: false positives among real responses, with no set-specific signal.
  D  targeting perturbations x regulons of TFs that are not in the fit (not expressed enough in K562, like MYOD1): the
     realistic negative control at scale.

For each, the share of (perturbation, set) pairs called "detected", overall and by the expected number of set calls
(n x background rate: < 1, 1-5, >= 5; the chi-square approximation is weakest when it is small). Background = every other
tested gene of the perturbation not in the set's matched targets, as in the figure. Eligible set genes: matched in the fit
and >= 0.1 fitted baseline mean UMIs per cell; sets with >= 10 eligible genes.

    set_test_calibration.py --fit <replogle-k562-essential/fitted.h5mu> --out <figure5_draft>/validation_set_test
    set_test_calibration.py --fit <gasperini fitted.h5mu> --baseline baselines/gasperini_atscale_rc13 \
        --control-pattern NTC --label "Gasperini K562 enhancer screen" --out <figure5_draft>/validation_set_test_gasperini

Writes calibration_pairs.parquet (every tested pair), calibration_summary.csv, README.md and a figure.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy.stats import chi2, hypergeom

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from utils_analysis.analysis2 import match_target_genes  # noqa: E402
from utils_analysis.collectri import collectri_targets  # noqa: E402
from utils_analysis.gene_set_test import ALPHA, CALL_Q  # noqa: E402
from utils_analysis.reference_data import load_gene_reference  # noqa: E402

MIN_SET, FLOOR, N_RANDOM, SEED = 10, 0.1, 5, 20261210


def load_calls(fit: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """called[perturbation, gene] (q_global < CALL_Q), with element and gene names, from the fit's effects table."""
    with h5py.File(fit, "r") as f:
        e = f["uns/_perturbo/effects"]
        elements = e["element"]["categories"].asstr()[:]
        genes = e["gene"]["categories"].asstr()[:]
        called = np.zeros((len(elements), len(genes)), dtype=bool)
        tested = np.zeros((len(elements), len(genes)), dtype=bool)
        n, step = e["q_global"].shape[0], 4_000_000
        for s in range(0, n, step):
            ei, gi = e["element"]["codes"][s:s + step], e["gene"]["codes"][s:s + step]
            q = e["q_global"][s:s + step]
            tested[ei, gi] = True
            called[ei, gi] = q < CALL_Q
    if not tested.all():
        print(f"note: {int((~tested).sum()):,} perturbation x gene pairs not tested (counted as not called)")
    return called, elements, genes


def chi2_test(k, n, b, m) -> tuple[np.ndarray, np.ndarray]:
    """p-value of the 2 x 2 chi-square (no continuity correction) and 'detected' (p < ALPHA and set rate above background)."""
    k, n, b, m = (np.asarray(x, float) for x in (k, n, b, m))
    tot, called = n + m, k + b
    obs = np.stack([k, n - k, b, m - b], -1)
    exp = np.stack([n * called / tot, n * (tot - called) / tot, m * called / tot, m * (tot - called) / tot], -1)
    with np.errstate(divide="ignore", invalid="ignore"):
        stat = np.where(exp > 0, (obs - exp) ** 2 / exp, 0.0).sum(-1)
    p = chi2.sf(stat, 1)
    return p, (p < ALPHA) & (k / n > b / m)


def evaluate(called: np.ndarray, rows: np.ndarray, sets: pd.DataFrame, member: np.ndarray, exclude: np.ndarray) -> pd.DataFrame:
    """Every (perturbation in rows) x (set) pair: k of n set genes called, b of m background genes, p, detected."""
    C = called[rows].astype(np.float32)                 # float32 products are exact counts; tests run on float64
    k = (C @ member.T.astype(np.float32)).astype(np.float64)
    excl_called = (C @ exclude.T.astype(np.float32)).astype(np.float64)
    total = C.sum(1, keepdims=True, dtype=np.float64)
    n = member.sum(1)[None, :].repeat(len(rows), 0)
    m = (called.shape[1] - exclude.sum(1))[None, :].repeat(len(rows), 0)
    b = total - excl_called
    p, det = chi2_test(k, n, b, m)
    # Fisher's exact test, one-sided (set call rate higher than background): hypergeometric upper tail
    pf = hypergeom.sf(k - 1, n + m, k + b, n)
    out = pd.DataFrame({"perturbation": np.repeat(rows, len(sets)), "set": np.tile(sets["set"].to_numpy(), len(rows)),
                        "kind": np.tile(sets["kind"].to_numpy(), len(rows)), "n_set": n.ravel().astype(int), "set_called": k.ravel().astype(int),
                        "n_background": m.ravel().astype(int), "background_called": b.ravel().astype(int), "p_value": p.ravel(),
                        "detected": det.ravel(), "p_fisher": pf.ravel(), "detected_fisher": (pf.ravel() < ALPHA)})
    out["expected_set_calls"] = out["n_set"] * out["background_called"] / out["n_background"]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fit", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--baseline", type=Path, default=ROOT / "baselines" / "replogle_k562_essential_rc13",
                    help="bundled baseline of the same fit (gene symbols and fitted baseline expression)")
    ap.add_argument("--control-pattern", default="non-targeting", help="regex (case-insensitive) marking non-targeting perturbations")
    ap.add_argument("--label", default="Replogle K562 essential, rc13 fit")
    ap.add_argument("--focus", nargs="*", default=[], help="perturbations reported on their own (e.g. Figure 5i's guide groups)")
    a = ap.parse_args()
    BASELINE = a.baseline if a.baseline.is_absolute() else ROOT / a.baseline
    a.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    called, elements, genes = load_calls(a.fit)
    gidx = {g: i for i, g in enumerate(genes)}
    ref = load_gene_reference(str(BASELINE))
    expr = pd.to_numeric(ref.set_index("gene_id")["reference_expression"], errors="coerce").reindex(genes).to_numpy()
    eligible_gene = np.isfinite(expr) & (expr >= FLOOR)
    programs = pd.read_csv(ROOT / "data" / "collectri_programs.tsv", sep="\t")
    tf_col = next(c for c in programs.columns if c.lower() in ("source", "tf", "regulator"))
    fitted_symbols = set(ref["gene_symbol"].astype(str))

    sets, member, exclude = [], [], []
    for tf in sorted(programs[tf_col].astype(str).unique()):
        match = match_target_genes(collectri_targets(programs, tf), ref)
        ids = [g for g in match.matched["gene_id"].astype(str) if g in gidx]
        elig = [g for g in ids if eligible_gene[gidx[g]]]
        if len(elig) < MIN_SET:
            continue
        mem = np.zeros(len(genes), bool); mem[[gidx[g] for g in elig]] = True
        exc = np.zeros(len(genes), bool); exc[[gidx[g] for g in ids]] = True
        sets.append({"set": tf, "kind": "regulon", "tf_in_fit": tf in fitted_symbols}); member.append(mem); exclude.append(exc)
        # random sets matched in size and expression (one gene from the same expression decile per regulon gene)
        pool = np.flatnonzero(eligible_gene & ~exc)
        deciles = pd.qcut(np.log(expr[pool]), 10, labels=False)
        target_dec = pd.cut(np.log(expr[mem]), np.quantile(np.log(expr[pool]), np.linspace(0, 1, 11)), labels=False, include_lowest=True)
        for r in range(N_RANDOM):
            pick = [rng.choice(pool[deciles == (d if np.isfinite(d) else 0)]) for d in np.nan_to_num(target_dec, nan=0).astype(int)]
            rm = np.zeros(len(genes), bool); rm[np.unique(pick)] = True
            sets.append({"set": f"{tf} random {r + 1}", "kind": "random", "tf_in_fit": True}); member.append(rm); exclude.append(rm)
    sets = pd.DataFrame(sets)
    member, exclude = np.array(member), np.array(exclude)

    nt = np.array([re.search(a.control_pattern, e, flags=re.I) is not None for e in elements])
    reg, rnd = sets["kind"].eq("regulon").to_numpy(), sets["kind"].eq("random").to_numpy()
    neg = reg & ~sets["tf_in_fit"].to_numpy()
    parts = {
        "A non-targeting x regulons": evaluate(called, np.flatnonzero(nt), sets.loc[reg], member[reg], exclude[reg]),
        "B non-targeting x random sets": evaluate(called, np.flatnonzero(nt), sets.loc[rnd], member[rnd], exclude[rnd]),
        "C targeting x random sets": evaluate(called, np.flatnonzero(~nt), sets.loc[rnd], member[rnd], exclude[rnd]),
        "D targeting x regulons of TFs not in the fit": evaluate(called, np.flatnonzero(~nt), sets.loc[neg], member[neg], exclude[neg]),
    }
    rows, allp = [], []
    for name, df in parts.items():
        df["test"] = name
        allp.append(df)
        bins = pd.cut(df["expected_set_calls"], [-np.inf, 1, 5, np.inf], labels=["< 1", "1-5", ">= 5"], right=False)
        for label, g in [("all", df)] + [(str(b), g) for b, g in df.groupby(bins, observed=True)]:
            for rule, col in (("chi-square (as Figure 5i)", "detected"), ("Fisher exact, one-sided", "detected_fisher")):
                fp = g[col].mean()
                rows.append({"test": name, "rule": rule, "expected set calls": label, "pairs": len(g), "sets": g["set"].nunique(),
                             "perturbations": g["perturbation"].nunique(), "detected (share)": float(fp),
                             "95% CI low": float(max(0, fp - 1.96 * np.sqrt(fp * (1 - fp) / max(len(g), 1)))),
                             "95% CI high": float(min(1, fp + 1.96 * np.sqrt(fp * (1 - fp) / max(len(g), 1))))})
    summary = pd.DataFrame(rows)
    summary.to_csv(a.out / "calibration_summary.csv", index=False)
    pd.concat([d.assign(perturbation=elements[d["perturbation"]]) for d in allp]).to_parquet(a.out / "calibration_pairs.parquet", index=False)

    calls = called.sum(1)
    meta = {"calls per perturbation, non-targeting (median, max)": [float(np.median(calls[nt])), int(calls[nt].max())],
            "calls per perturbation, targeting (median, 90th percentile)": [float(np.median(calls[~nt])), float(np.quantile(calls[~nt], 0.9))]}
    meta = {**meta, "label": a.label, "baseline": str(BASELINE), "control_pattern": a.control_pattern, "fit": str(a.fit), "perturbations": len(elements), "non_targeting": int(nt.sum()), "genes": len(genes),
            "eligible_genes": int(eligible_gene.sum()), "regulons": int(reg.sum()), "random_sets": int(rnd.sum()),
            "negative_regulons (TF not in fit)": int(neg.sum()), "call_rule": f"q_global < {CALL_Q}", "alpha": ALPHA, "seed": SEED}
    (a.out / "calibration_meta.json").write_text(json.dumps(meta, indent=1))
    fmt = lambda r: f"{100 * r['detected (share)']:.1f}% ({100 * r['95% CI low']:.1f}–{100 * r['95% CI high']:.1f})"
    lines = [f"# Gene-set test calibration on real calls ({a.label})", "",
             f"Test as in Figure 5i (2 x 2 chi-square, p < {ALPHA} and a higher set call rate; calls at q_global < {CALL_Q}). "
             f"{meta['perturbations']:,} perturbations ({meta['non_targeting']} non-targeting) x {meta['genes']:,} genes; "
             f"{meta['regulons']} CollecTRI regulons with >= {MIN_SET} eligible targets, {N_RANDOM} random sets per regulon "
             f"(same size and expression), {meta['negative_regulons (TF not in fit)']} regulons of TFs not in the fit.", "",
             "Share of (perturbation, set) pairs called 'detected' when nothing set-specific changes. A well-calibrated test gives "
             "about 2.5 % here (p < 0.05, counting only a higher set rate).", "",
             f"Calls per perturbation (q_global < {CALL_Q}): non-targeting median {meta['calls per perturbation, non-targeting (median, max)'][0]:g} "
             f"(max {meta['calls per perturbation, non-targeting (median, max)'][1]}); targeting median "
             f"{meta['calls per perturbation, targeting (median, 90th percentile)'][0]:g} (90th percentile "
             f"{meta['calls per perturbation, targeting (median, 90th percentile)'][1]:g}).", "",
             "| test | rule | pairs | all | expected set calls < 1 | 1–5 | ≥ 5 |", "|---|---|---|---|---|---|---|"]
    for name in parts:
        for rule in ("chi-square (as Figure 5i)", "Fisher exact, one-sided"):
            s = summary.loc[summary["test"].eq(name) & summary["rule"].eq(rule)].set_index("expected set calls")
            cell = lambda k: fmt(s.loc[k]) + f" [{int(s.loc[k, 'pairs']):,}]" if k in s.index else "–"
            lines.append(f"| {name} | {rule} | {int(s.loc['all', 'pairs']):,} | {cell('all')} | {cell('< 1')} | {cell('1-5')} | {cell('>= 5')} |")
    pairs = pd.concat(allp).assign(perturbation=lambda x: elements[x["perturbation"]])
    if a.focus:
        f = pairs.loc[pairs["perturbation"].isin(a.focus) & pairs["test"].str[0].isin(["C", "D"])]
        tab = f.groupby(["perturbation", "test"]).agg(sets=("set", "size"), chi2=("detected", "mean"), fisher=("detected_fisher", "mean"),
                                                      expected=("expected_set_calls", "median")).reset_index()
        tab.to_csv(a.out / "calibration_focus.csv", index=False)
        lines += ["", "**Focus perturbations** (share of unrelated sets called 'detected' on these guide groups):", "",
                  "| perturbation | sets | median expected set calls | chi-square | Fisher |", "|---|---|---|---|---|"]
        for r in tab.itertuples(index=False):
            lines.append(f"| {r.perturbation}: {r.test[2:]} | {r.sets} | {r.expected:.1f} | {100 * r.chi2:.1f}% | {100 * r.fisher:.1f}% |")
    lines += ["", "In brackets: number of (perturbation, set) pairs. 95 % intervals are binomial and treat pairs as independent "
              "(they are not: the same sets and perturbations recur), so they are too narrow.", ""]
    (a.out / "README.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
