#!/usr/bin/env python
"""Real cell coverage of every Gasperini enhancer, from Logan's locked rc13 fit (for the locus map, Figure 6g).

For each targeted element: its guides, the cells carrying each guide (mean over the element's guides) and the
unique cells carrying any of its guides (guide overlap counted once). Read from the fit's guide assay
(cells x guides) and the guide -> element map (``varm['guide_intended_target_pairs']``).

    export_element_coverage.py --fit fitted.h5mu --lock LOCK.json --out artifacts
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
import scipy.sparse as sp


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def read_sparse(group: h5py.Group) -> sp.spmatrix:
    shape = tuple(int(v) for v in group.attrs["shape"])
    kind = group.attrs["encoding-type"]
    data, indices, indptr = (np.asarray(group[k][:]) for k in ("data", "indices", "indptr"))
    return (sp.csr_matrix if kind == "csr_matrix" else sp.csc_matrix)((data, indices, indptr), shape=shape)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fit", type=Path, required=True)
    parser.add_argument("--lock", type=Path, default=None)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    digest = sha256(args.fit)
    if args.lock:
        expected = next(f for f in json.loads(args.lock.read_text())["fits"] if f["screen"] == "gasperini-k562")["sha256"]
        if digest != expected:
            raise SystemExit(f"SHA-256 {digest} differs from LOCK.json {expected}")
    with h5py.File(args.fit, "r") as f:
        guide = f["mod/guide"]
        assigned = read_sparse(guide["X"]).tocsr()
        assigned.data = (assigned.data > 0).astype(np.int32)
        assigned.eliminate_zeros()
        pairs = guide["varm/guide_intended_target_pairs"]
        membership = read_sparse(pairs) if isinstance(pairs, h5py.Group) else sp.csr_matrix(np.asarray(pairs[:]))
        names = np.asarray(guide["uns/intended_targets"][:]).astype(str)
    membership = (membership > 0).astype(np.int32).tocsc()           # guides x elements
    cells_per_guide = np.asarray(assigned.sum(axis=0)).ravel()
    per_cell = (assigned @ membership).tocsc()                        # cells x elements: number of the element's guides
    unique_cells = np.diff(per_cell.indptr)                           # nonzero rows per element column
    n_guides = np.asarray(membership.sum(axis=0)).ravel()
    guide_cells = (membership.T @ sp.diags(cells_per_guide)).tocsr()  # elements x guides, cells per guide
    mean_cells = np.asarray(guide_cells.sum(axis=1)).ravel() / np.maximum(n_guides, 1)
    out = pd.DataFrame({"element": names, "n_guides": n_guides.astype(int), "cells_per_guide_mean": mean_cells.round(1),
                        "cells_any_guide": unique_cells.astype(int)})
    args.out.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out / "gasperini_element_coverage.csv", index=False)
    (args.out / "gasperini_element_coverage.json").write_text(json.dumps({
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "fit": args.fit.name, "fit_sha256": digest,
        "cells": int(assigned.shape[0]), "guides": int(assigned.shape[1]), "elements": int(len(out)),
        "definition": "cells_any_guide = unique cells carrying at least one of the element's guides; "
                      "cells_per_guide_mean = mean over the element's guides of the cells carrying that guide"}, indent=1))
    print(out.loc[out["element"].str.startswith("chr1.11573")].to_string(index=False))
    print(out[["n_guides", "cells_per_guide_mean", "cells_any_guide"]].describe().round(1).to_string())


if __name__ == "__main__":
    main()
