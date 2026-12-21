#!/usr/bin/env python
"""Calibration of a matched-set version of the gene-set test, on real calls (follow-up to set_test_calibration.py).

The chi-square (and Fisher) set test of Figure 5i treats genes as independent; on real calls it detects unrelated sets far
too often when genes respond together (set_test_calibration.py). The matched-set rule judges a set against comparable sets
on the same perturbation instead of against a formula:

  statistic  -log10 one-sided Fisher p of the set vs the background (every other tested gene not in the set's matched
             targets), at q_global < 0.1;
  reference  100 random gene sets matched to the set in size and expression, and every other CollecTRI regulon
             (>= 10 eligible targets);
  p_matched  (1 + number of reference sets with a statistic >= the set's) / (1 + number of reference sets);
  detected   p_matched < 0.05 and the set's call rate above the background's.

Checks (perturbations with at least one call; the others cannot detect anything):
  C'  random sets (the first matched set of each regulon, held out from its reference) -> should be <= ~5 %;
  D'  regulons of TFs not in the fit (not expressed enough in K562, like MYOD1) -> should come down to ~5 %;
  E   regulons of TFs in the fit -> how often real regulons are still detected (the test keeps power);
  focus perturbations (e.g. the GATA1-enhancer guide groups): the named set's rank and matched p.

    set_test_matched_calibration.py --fit <fitted.h5mu> --baseline <bundle> --control-pattern <regex> --label <text> \\
        --focus chrX.952_top_two chrX.952_second_two --focus-set GATA1 --out <dir>
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
from set_test_calibration import FLOOR, MIN_SET, load_calls  # noqa: E402
from utils_analysis.analysis2 import match_target_genes  # noqa: E402
from utils_analysis.collectri import collectri_targets  # noqa: E402
from utils_analysis.gene_set_test import ALPHA, fisher_stat  # noqa: E402
from utils_analysis.reference_data import load_gene_reference  # noqa: E402

N_MATCHED, SEED, CHUNK = 100, 20261210, 2000


def build_sets(genes, ref, programs, rng):
    gidx = {g: i for i, g in enumerate(genes)}
    expr = pd.to_numeric(ref.set_index("gene_id")["reference_expression"], errors="coerce").reindex(genes).to_numpy()
    eligible = np.isfinite(expr) & (expr >= FLOOR)
    fitted = set(ref["gene_symbol"].astype(str))
    tf_col = next(c for c in programs.columns if c.lower() in ("source", "tf", "regulator"))
    regs, members, excludes, randoms = [], [], [], []
    for tf in sorted(programs[tf_col].astype(str).unique()):
        ids = [g for g in match_target_genes(collectri_targets(programs, tf), ref).matched["gene_id"].astype(str) if g in gidx]
        elig = [gidx[g] for g in ids if eligible[gidx[g]]]
        if len(elig) < MIN_SET:
            continue
        exc = np.array(sorted({gidx[g] for g in ids}))
        pool = np.flatnonzero(eligible & ~np.isin(np.arange(len(genes)), exc))
        edges = np.quantile(np.log(expr[pool]), np.linspace(0, 1, 11))
        pool_dec = np.clip(np.searchsorted(edges, np.log(expr[pool]), side="right") - 1, 0, 9)
        set_dec = np.clip(np.searchsorted(edges, np.log(expr[elig]), side="right") - 1, 0, 9)
        by_dec = {d: pool[pool_dec == d] for d in range(10)}
        rs = []
        for _ in range(N_MATCHED):
            pick = set()
            for d in set_dec:
                cand = by_dec[d]
                g = int(rng.choice(cand))
                while g in pick and len(pick) < len(pool):
                    g = int(rng.choice(cand))
                pick.add(g)
            rs.append(np.array(sorted(pick)))
        regs.append({"set": tf, "tf_in_fit": tf in fitted, "n": len(elig)})
        members.append(np.array(sorted(elig)))
        excludes.append(exc)
        randoms.append(rs)
    return pd.DataFrame(regs), members, excludes, randoms


def stats_for(C: np.ndarray, total: np.ndarray, G: int, member_lists, exclude_lists) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """-log10 Fisher p (one-sided), call rate in the set and in the background, for perturbation rows x sets (chunked)."""
    P = C.shape[0]
    out_s, out_rs, out_rb = (np.zeros((P, len(member_lists)), np.float32) for _ in range(3))
    for s0 in range(0, len(member_lists), CHUNK):
        print(f"  sets {s0:,}-{min(s0 + CHUNK, len(member_lists)):,} of {len(member_lists):,}", flush=True)
        mem, exc = member_lists[s0:s0 + CHUNK], exclude_lists[s0:s0 + CHUNK]
        M = np.zeros((G, len(mem)), np.float32)
        X = np.zeros((G, len(mem)), np.float32)
        for j, (mi, ei) in enumerate(zip(mem, exc)):
            M[mi, j] = 1
            X[ei, j] = 1
        k = C @ M
        excl_called = C @ X
        n = M.sum(0)[None, :]
        m = G - X.sum(0)[None, :]
        b = total[:, None] - excl_called
        out_s[:, s0:s0 + len(mem)] = fisher_stat(k, n, b, m).astype(np.float32)   # fast exact (gene_set_test)
        out_rs[:, s0:s0 + len(mem)] = k / n
        out_rb[:, s0:s0 + len(mem)] = b / m
    return out_s, out_rs, out_rb


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fit", type=Path, required=True)
    ap.add_argument("--baseline", type=Path, required=True)
    ap.add_argument("--control-pattern", default="non-targeting")
    ap.add_argument("--label", default="")
    ap.add_argument("--focus", nargs="*", default=[])
    ap.add_argument("--focus-set", default="GATA1")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    base = a.baseline if a.baseline.is_absolute() else ROOT / a.baseline
    rng = np.random.default_rng(SEED)
    called, elements, genes = load_calls(a.fit)
    ref = load_gene_reference(str(base))
    programs = pd.read_csv(ROOT / "data" / "collectri_programs.tsv", sep="\t")
    regs, members, excludes, randoms = build_sets(genes, ref, programs, rng)
    R, G = len(regs), len(genes)
    nt = np.array([re.search(a.control_pattern, e, flags=re.I) is not None for e in elements])
    rows = np.flatnonzero(~nt & (called.sum(1) > 0))                 # targeting perturbations with at least one call
    C = called[rows].astype(np.float32)
    total = C.sum(1)
    print(f"{R} regulons x {N_MATCHED} matched sets; {len(rows):,} targeting perturbations with calls", flush=True)
    s_reg, rs_reg, rb_reg = stats_for(C, total, G, members, excludes)
    flat = [x for rs in randoms for x in rs]
    s_rnd, rs_rnd, rb_rnd = stats_for(C, total, G, flat, flat)
    s_rnd = s_rnd.reshape(len(rows), R, N_MATCHED)
    up_rnd = (rs_rnd > rb_rnd).reshape(len(rows), R, N_MATCHED)

    def matched_p(stat: np.ndarray, ref: np.ndarray) -> np.ndarray:
        return (1 + (ref >= stat[:, None]).sum(1)) / (1 + ref.shape[1])

    out = []
    for r in range(R):
        others = np.delete(s_reg, r, axis=1)
        # the regulon itself vs its 100 matched sets and every other regulon
        p_reg = matched_p(s_reg[:, r], np.concatenate([s_rnd[:, r, :], others], axis=1))
        det_reg = (p_reg < ALPHA) & (rs_reg[:, r] > rb_reg[:, r])
        kind = "D' regulon of a TF not in the fit" if not regs.loc[r, "tf_in_fit"] else "E regulon of a TF in the fit"
        exp_calls = regs.loc[r, "n"] * rb_reg[:, r]
        out.append(pd.DataFrame({"perturbation": elements[rows], "set": regs.loc[r, "set"], "test": kind, "p_matched": p_reg,
                                 "fisher_mlog10p": s_reg[:, r], "detected_matched": det_reg,
                                 "detected_fisher": (10 ** -s_reg[:, r] < ALPHA), "expected_set_calls": exp_calls}))
        # held-out random set (the first matched set) vs the other 99 and every regulon
        p_r = matched_p(s_rnd[:, r, 0], np.concatenate([s_rnd[:, r, 1:], s_reg], axis=1))
        out.append(pd.DataFrame({"perturbation": elements[rows], "set": f"{regs.loc[r, 'set']} random 1", "test": "C' random set",
                                 "p_matched": p_r, "fisher_mlog10p": s_rnd[:, r, 0],
                                 "detected_matched": (p_r < ALPHA) & up_rnd[:, r, 0],
                                 "detected_fisher": (10 ** -s_rnd[:, r, 0] < ALPHA), "expected_set_calls": exp_calls}))
    res = pd.concat(out, ignore_index=True)
    res.to_parquet(a.out / "matched_pairs.parquet", index=False)

    summ = []
    bins = pd.cut(res["expected_set_calls"], [-np.inf, 1, 5, np.inf], labels=["< 1", "1-5", ">= 5"], right=False)
    for (test, lab), g in [((t, "all"), g) for t, g in res.groupby("test")] + [((t, str(b)), g) for (t, b), g in res.groupby(["test", bins], observed=True)]:
        summ.append({"test": test, "expected set calls": lab, "pairs": len(g), "matched-set rule": float(g["detected_matched"].mean()),
                     "Fisher exact": float(g["detected_fisher"].mean())})
    summ = pd.DataFrame(summ)
    summ.to_csv(a.out / "matched_summary.csv", index=False)

    lines = [f"# Matched-set gene-set test: calibration on real calls ({a.label})", "",
             f"Rule: a set is detected on a perturbation when its one-sided Fisher statistic ranks in the top {100 * ALPHA:g} % of "
             f"{N_MATCHED} random sets matched in size and expression plus every other CollecTRI regulon ({R} regulons with >= {MIN_SET} "
             f"eligible targets), and its call rate is above the background's. Calls at q_global < 0.1. {len(rows):,} targeting "
             "perturbations with at least one call.", "",
             "Share of (perturbation, set) pairs called detected. C' and D' should be close to 5 % (C' a little lower, since its "
             "reference includes the regulons); E shows how often real regulons are still detected.", "",
             "| test | pairs | matched-set rule: all | < 1 expected call | 1–5 | ≥ 5 | Fisher exact: all | ≥ 5 |", "|---|---|---|---|---|---|---|---|"]
    for test in sorted(res["test"].unique()):
        s = summ.loc[summ["test"].eq(test)].set_index("expected set calls")
        f = lambda k, c: f"{100 * s.loc[k, c]:.1f}%" if k in s.index else "–"
        lines.append(f"| {test} | {int(s.loc['all', 'pairs']):,} | {f('all', 'matched-set rule')} | {f('< 1', 'matched-set rule')} | "
                     f"{f('1-5', 'matched-set rule')} | {f('>= 5', 'matched-set rule')} | {f('all', 'Fisher exact')} | {f('>= 5', 'Fisher exact')} |")
    if a.focus:
        lines += ["", f"**Focus perturbations** ({', '.join(a.focus)}):", "",
                  "| perturbation | set | matched p | Fisher −log10 p | detected (matched rule) |", "|---|---|---|---|---|"]
        for pert in a.focus:
            f = res.loc[res["perturbation"].eq(pert)]
            if f.empty:
                continue
            fs = f.loc[f["set"].eq(a.focus_set)]
            for r in fs.itertuples(index=False):
                lines.append(f"| {pert} | {r.set} | {r.p_matched:.4f} | {r.fisher_mlog10p:.1f} | {r.detected_matched} |")
            for test in ("C' random set", "D' regulon of a TF not in the fit"):
                ft = f.loc[f["test"].eq(test)]
                lines.append(f"| {pert} | all {test}s ({len(ft)}) | – | – | {100 * ft['detected_matched'].mean():.1f}% detected "
                             f"(Fisher alone {100 * ft['detected_fisher'].mean():.1f}%) |")
    lines += ["", "Pairs are not independent (sets and perturbations recur); read shares as calibration estimates, not exact rates.", ""]
    (a.out / "README.md").write_text("\n".join(lines))
    (a.out / "matched_meta.json").write_text(json.dumps({"fit": str(a.fit), "baseline": str(base), "regulons": R, "matched_sets": N_MATCHED,
                                                        "perturbations_with_calls": int(len(rows)), "seed": SEED}, indent=1))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
