#!/usr/bin/env python
"""Observed regulon recovery (Figure 6i) re-read from Logan's locked rc13 fits of the Replogle screens.

Keeps the design of the rc12 export (scripts/rc12/export_regulon_observed.py): the same regulons, TF
constructs, eligible targets (>= 0.1 control counts per cell, TF excluded) and cells per construct (cells
carrying the construct in the real data, independent of the fit). Only the calls change: a target is called
when the rc13 fit's screen-wide q-value (``q_global``, BH over every tested pair) is below 0.1. Only the rows
of the TF constructs are read from the effects table. Each fit's SHA-256 is checked against LOCK.json.

    export_regulon_observed.py --fit k562_essential=<fitted.h5mu> [--fit gwps=<fitted.h5mu>] \
        --lock LOCK.json --artifacts <repo>/artifacts

Screens without an rc13 fit keep their rc12 rows (marked in the ``fit`` column).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

LOCK_SCREEN = {"k562_essential": "replogle-k562-essential", "gwps": "replogle-k562-gwps"}
Q = 0.1


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def construct_calls(path: Path, elements: list[str], repo: Path) -> pd.DataFrame:
    """element, target (symbol), q for every effect row of ``elements``."""
    sys.path.insert(0, str(repo))
    from utils_analysis.perturbo_fitted import SYMBOL_COLUMNS, _read_var
    with h5py.File(path, "r") as f:
        mod = next(iter(f["mod"]))
        var = _read_var(f["mod"][mod]["var"])
        symbol_col = next(c for c in SYMBOL_COLUMNS if c in var.columns)
        id_to_symbol = dict(zip(var.index.astype(str), var[symbol_col].astype(str)))
        if "gene_id" in var.columns:
            id_to_symbol.update(zip(var["gene_id"].astype(str), var[symbol_col].astype(str)))
        table = f["uns/_perturbo/effects"]
        element_cats = np.asarray(table["element"]["categories"][:]).astype(str)
        gene_cats = np.asarray(table["gene"]["categories"][:]).astype(str)
        wanted = np.flatnonzero(np.isin(element_cats, elements))
        rows = np.flatnonzero(np.isin(np.asarray(table["element"]["codes"][:]), wanted))
        frame = pd.DataFrame({"element": element_cats[np.asarray(table["element"]["codes"][rows])],
                              "gene": gene_cats[np.asarray(table["gene"]["codes"][rows])],
                              "q_value": np.asarray(table["q_global"][rows])})
    frame["target"] = frame["gene"].map(id_to_symbol).fillna(frame["gene"])
    return frame


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fit", action="append", required=True, help="screen=path, screen in k562_essential, gwps")
    parser.add_argument("--lock", type=Path, required=True)
    parser.add_argument("--artifacts", type=Path, required=True)
    args = parser.parse_args()
    repo = args.artifacts.resolve().parent
    lock = {f["screen"]: f for f in json.loads(args.lock.read_text())["fits"]}
    old = pd.read_csv(args.artifacts / "regulon_observed_rc12.csv")
    old_targets = pd.read_csv(args.artifacts / "regulon_observed_targets_rc12.csv.gz")
    old["fit"], old_targets["fit"] = "rc12", "rc12"
    summaries, targets, provenance = [], [], {}
    fits = dict(item.split("=", 1) for item in args.fit)
    for screen in old["screen"].unique():
        rows, eligible = old.loc[old["screen"].eq(screen)].copy(), old_targets.loc[old_targets["screen"].eq(screen)].copy()
        if screen not in fits:
            summaries.append(rows); targets.append(eligible)
            print(f"{screen}: no rc13 fit given, rc12 rows kept")
            continue
        path = Path(fits[screen])
        digest = sha256(path)
        expected = lock[LOCK_SCREEN[screen]]["sha256"]
        if digest != expected:
            raise SystemExit(f"{path}: SHA-256 {digest} differs from LOCK.json {expected}")
        calls = construct_calls(path, sorted(rows["element"].unique()), repo)
        q = calls.drop_duplicates(["element", "target"]).set_index(["element", "target"])["q_value"]
        eligible["q_value"] = [q.get((e, t), np.nan) for e, t in zip(eligible["element"], eligible["target"])]
        eligible["called"] = eligible["q_value"].lt(Q)
        eligible["fit"] = "rc13"
        counts = eligible.groupby(["regulon", "element"]).agg(n_tested=("q_value", lambda s: int(s.notna().sum())),
                                                               n_called=("called", "sum")).reset_index()
        rows = rows.drop(columns=["n_tested", "n_called"]).merge(counts, on=["regulon", "element"], how="left")
        rows["fit"] = "rc13"
        summaries.append(rows); targets.append(eligible)
        provenance[screen] = {"fit": path.name, "sha256": digest, "lock_screen": LOCK_SCREEN[screen],
                              "constructs": int(rows["element"].nunique()), "called": int(rows["n_called"].sum())}
        gata1 = rows.loc[rows["regulon"].eq("GATA1")]
        print(f"{screen}: rc13 calls for {len(rows)} constructs; GATA1 {gata1[['cells', 'n_eligible', 'n_tested', 'n_called']].to_dict('records')}")
    pd.concat(summaries).to_csv(args.artifacts / "regulon_observed_rc13.csv", index=False)
    pd.concat(targets).to_csv(args.artifacts / "regulon_observed_targets_rc13.csv.gz", index=False)
    (args.artifacts / "regulon_observed_rc13.json").write_text(json.dumps({
        "decision": f"q_global < {Q} (BH over every tested pair of the screen) for the TF's construct",
        "eligible": "as rc12: simulated eligible targets (>= 0.1 control counts per cell, TF excluded)",
        "cells": "cells carrying the construct in the real data", "perturbo": "PerTurbo 2.0.0rc13 build 39462f9",
        "fits": provenance}, indent=1))


if __name__ == "__main__":
    main()
