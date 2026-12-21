#!/usr/bin/env python
"""Observed Gasperini cis results from Logan's locked rc13 fit, for the Analysis 1 locus view.

Reads the canonical PerTurbo 2.0.0rc13 (build 39462f9) fit of the at-scale Gasperini screen
(``fitted.h5mu``) and keeps the declared cis family: the rows with a ``q_cis`` (84,725 pairs, as in
the manuscript's Figure 3 run). Only those rows are read from the 86.7 million-row effects table.
Effect = ``posterior_mean`` (natural-log fold change); significance = ``q_cis`` (BH over the declared
cis pairs); the screen-wide ``q_global`` is kept for reference. The file's SHA-256 is checked against
Logan's LOCK.json when given.

    export_observed_cis.py --fit fitted.h5mu --lock LOCK.json --out artifacts
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

EFFECTS = "uns/_perturbo/effects"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def categorical(group: h5py.Group, rows: np.ndarray) -> np.ndarray:
    categories = np.asarray(group["categories"][:]).astype(str)
    return categories[np.asarray(group["codes"][rows])]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fit", type=Path, required=True)
    parser.add_argument("--lock", type=Path, default=None, help="Logan's LOCK.json: check the file's SHA-256 against it")
    parser.add_argument("--screen", default="gasperini-k562")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=0.1)
    args = parser.parse_args()

    digest = sha256(args.fit)
    lock = None
    if args.lock:
        meta = json.loads(args.lock.read_text())
        lock = next(f for f in meta["fits"] if f["screen"] == args.screen)
        if lock["sha256"] != digest:
            raise SystemExit(f"{args.fit} SHA-256 {digest} differs from LOCK.json {lock['sha256']}")
        lock = {"date": meta["date"], "version": meta["version"], "commit": meta["commit"], "screen": args.screen, "sha256": digest}

    with h5py.File(args.fit, "r") as f:
        table = f[EFFECTS]
        q_cis = np.asarray(table["q_cis"][:])
        rows = np.flatnonzero(np.isfinite(q_cis))
        out = pd.DataFrame({
            "element": categorical(table["element"], rows), "gene": categorical(table["gene"], rows),
            "effect_lfc": np.asarray(table["posterior_mean"][rows]), "effect_se": np.asarray(table["posterior_scale"][rows]),
            "p_value": np.asarray(table["p_value"][rows]), "q_value": q_cis[rows],
            "q_screen_wide": np.asarray(table["q_global"][rows])})
        version = json.loads(f["uns/_perturbo/metadata"].attrs.get("json", "{}")) if "json" in f["uns/_perturbo/metadata"].attrs else {}

    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "gasperini_rc13_observed_cis.parquet"
    out.to_parquet(path, index=False)
    provenance = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "fit": args.fit.name, "fit_sha256": digest,
        "lock": lock, "perturbo": "PerTurbo 2.0.0rc13 build 39462f9 (Logan's locked manuscript fit)",
        "pairs": int(len(out)), "elements": int(out["element"].nunique()), "genes": int(out["gene"].nunique()),
        f"significant_q_lt_{args.threshold:g}": int((out["q_value"] < args.threshold).sum()),
        "effect": "posterior_mean (natural-log fold change)",
        "q_value": "q_cis from the fit (BH over the declared cis pairs)", "q_screen_wide": "q_global from the fit",
        **({"fit_metadata": version} if version else {})}
    (args.out / "gasperini_rc13_observed_cis.json").write_text(json.dumps(provenance, indent=1))
    print(json.dumps({k: v for k, v in provenance.items() if k != "fit_metadata"}, indent=1))


if __name__ == "__main__":
    main()
