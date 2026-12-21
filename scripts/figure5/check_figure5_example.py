#!/usr/bin/env python
"""Check that the vignettes run with --config figure5 give the same tables as Figure 5's source data (Luca's checklist,
point 7: equality of the underlying tables, not visual similarity).

    check_figure5_example.py --vignettes <dir with a1/ a2/ a3/> --figure <figure5 out dir>/source_data

Rows are matched on their keys; every shared numeric column must agree to 1e-9 (relative) and every shared text column
exactly; both tables must have the same rows. A pair also fails when a table is empty, when a listed column is missing
from either table, or when no result column is left to compare (keys alone prove nothing; Luca's 16 Dec review).
Exit code 1 if any table fails. Writes nothing. Run it on freshly written tables (run_figure5.sh refuses a used folder).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# (vignette table, figure table, key columns, columns to compare; None = every shared column)
PAIRS = [
    ("a3/design_costs.csv", "b_design_grid.csv", ["cells_level", "depth"],
     ["umis_per_cell", "planted_recovery_mean", "cost", "n_cells", "kits", "flow_cells"]),
    ("a3/pair_power_both_designs.csv", "b_c_d_planted_effects.csv", ["design", "element", "gene_id"], None),
    ("a3/expression_groups_both_designs.csv", "c_expression_quintiles.csv", ["group"], None),
    ("a3/power_vs_effect_size.csv", "d_power_vs_effect_size.csv", ["design", "effect_percent"], None),
    ("a1/locus_both_designs.csv", "e_f_locus_genes_with_observed.csv", ["gene"], None),
    ("a2/targets_both_designs.csv", "g_gene_set_genes.csv", ["design", "gene_id"], None),
    ("a2/observed_calls.csv", "h_observed_guide_groups.csv", ["element"], None),
    ("a2/set_test_simple.csv", "i_gene_set_power_simple.csv", ["design", "share_responding"], None),
    ("a2/set_test_power.csv", "i_gene_set_test_power.csv", ["set", "design", "guide_group", "responding", "lfc"], None),
    ("a2/set_test_real_screen.csv", "i_gene_set_test_real_screen.csv", ["guide_group", "set"], None),
    ("a2/set_test_reference_sets.csv", "i_gene_set_test_reference_sets.csv", None, None),
]


def compare(v: pd.DataFrame, f: pd.DataFrame, keys: list[str], cols: list[str] | None) -> tuple[bool, str]:
    if v.empty or f.empty:
        return False, f"empty table: {len(v)} rows in the vignette, {len(f)} in the figure"
    if cols is not None:
        absent = [c for c in cols if c not in v.columns or c not in f.columns]
        if absent:
            return False, f"listed columns missing: {absent}"
    if keys is None:                                   # no keys: compare row by row in order
        if v.shape != f.shape or list(v.columns) != list(f.columns):
            return False, f"shape or columns differ: {v.shape} vs {f.shape}"
        v, f = v.reset_index().rename(columns={"index": "_row"}), f.reset_index().rename(columns={"index": "_row"})
        keys = ["_row"]
    missing = [k for k in keys if k not in v or k not in f]
    if missing:
        return False, f"key columns missing: {missing}"
    for frame in (v, f):
        for k in keys:
            frame[k] = frame[k].astype(str) if frame[k].dtype == object else frame[k]
    if v.duplicated(keys).any() or f.duplicated(keys).any():
        return False, "duplicate keys"
    m = v.merge(f, on=keys, how="outer", suffixes=("_v", "_f"), indicator=True)
    only = m["_merge"].value_counts()
    if only.get("left_only", 0) or only.get("right_only", 0):
        return False, f"rows only in vignette {only.get('left_only', 0)}, only in figure {only.get('right_only', 0)}"
    shared = [c for c in (cols or v.columns) if c in v.columns and c in f.columns and c not in keys]
    if not shared:
        return False, f"{len(m)} rows but no result column to compare (only keys {keys})"
    worst, bad = 0.0, []
    for c in shared:
        a, b = m[f"{c}_v"], m[f"{c}_f"]
        if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b):
            a, b = a.to_numpy(float), b.to_numpy(float)
            if not np.allclose(a, b, rtol=1e-9, atol=1e-12, equal_nan=True):
                bad.append(c)
            both = ~(np.isnan(a) | np.isnan(b))
            if both.any():
                worst = max(worst, float(np.max(np.abs(a[both] - b[both]))))
        elif not (a.fillna("<NA>").astype(str) == b.fillna("<NA>").astype(str)).all():
            bad.append(c)
    msg = f"{len(m)} rows, {len(shared)} columns, max |diff| {worst:.2g}"
    return (not bad), (msg if not bad else f"{msg}; differ: {bad}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--vignettes", type=Path, required=True)
    parser.add_argument("--figure", type=Path, required=True, help="the figure's source_data folder")
    args = parser.parse_args()
    ok_all = True
    for vt, ft, keys, cols in PAIRS:
        vp, fp = args.vignettes / vt, args.figure / ft
        if not vp.is_file() or not fp.is_file():
            ok, msg = False, f"missing {'vignette' if not vp.is_file() else 'figure'} table"
        else:
            ok, msg = compare(pd.read_csv(vp), pd.read_csv(fp), keys, cols)
        ok_all &= ok
        print(f"{'OK  ' if ok else 'FAIL'} {vt:42s} = {ft:38s} {msg}")
    print("All tables equal." if ok_all else "Some tables differ.")
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
