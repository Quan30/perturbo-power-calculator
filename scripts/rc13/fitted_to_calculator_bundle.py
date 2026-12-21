#!/usr/bin/env python
"""Turn a locked PerTurbo fitted.h5mu into the calculator's compact baseline folder (the bundled baselines).

    fitted_to_calculator_bundle.py <fitted.h5mu> <out folder> --lock <LOCK.json> --screen <screen id>

The folder holds what the app reads and nothing else (no counts, no effects table):
  metadata.json          PerTurbo's fit metadata (light_model_params layout the bundle reader checks)
  control_fit.npz        beta_0, theta, covariate_coef, size_factors of the baseline cells
  expression_reference.* per-gene mean UMIs per cell over the baseline cells (same formula as the reader)
  gene_symbols.csv       gene_id, gene_symbol from the screen's RNA gene table
  provenance.json        PerTurbo version and commit, source file and SHA-256, fit lock record
The numbers are read with utils_analysis.perturbo_fitted.read_fitted, so the folder and the fitted file
give the same baseline (checked at the end).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from utils_analysis.perturbo_fitted import UNS_KEY, _plain, read_fitted  # noqa: E402


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(16 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("fitted", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--lock", type=Path, required=True, help="LOCK.json of the canonical fits")
    parser.add_argument("--screen", required=True, help="screen id in LOCK.json, e.g. replogle-k562-essential")
    args = parser.parse_args()
    import h5py
    from anndata.io import read_elem

    lock = json.loads(args.lock.read_text())
    record = next(f for f in lock["fits"] if f["screen"] == args.screen)
    digest = sha256(args.fitted)
    if digest != record["sha256"]:
        raise SystemExit(f"{args.fitted.name}: SHA-256 {digest} differs from LOCK.json {record['sha256']}")

    baseline = read_fitted(args.fitted)
    with h5py.File(args.fitted, "r") as handle:
        pt = handle[f"uns/{UNS_KEY}"]
        meta = _plain(read_elem(pt["metadata"]))
        control = read_elem(pt["control_fit"])
    args.out.mkdir(parents=True, exist_ok=False)
    meta = dict(meta, producer="perturbo", bundle_format="light_model_params", bundle_version=2,
                gene_names=[str(g) for g in baseline.gene_ids])
    (args.out / "metadata.json").write_text(json.dumps(meta, indent=1, default=str))
    keep = {k: np.asarray(control[k]) for k in ("beta_0", "theta", "covariate_coef", "size_factors") if k in control}
    np.savez_compressed(args.out / "control_fit.npz", **keep)
    pd.DataFrame({"gene_id": baseline.gene_ids, "population_mean_umis": baseline.population_mean_umis}).to_csv(
        args.out / "expression_reference.csv", index=False)
    (args.out / "expression_reference.json").write_text(json.dumps(
        {"quantity": "population_mean_umis = mean over the baseline cells of exp(beta_0 + size factor + covariates @ covariate_coef)",
         "computed_by": "utils_analysis.perturbo_fitted.read_fitted", "perturbo_version": baseline.perturbo_version,
         "baseline_cells": baseline.n_fit_cells}, indent=1))
    pd.DataFrame({"gene_id": baseline.gene_ids, "gene_symbol": baseline.gene_symbols}).to_csv(args.out / "gene_symbols.csv", index=False)
    (args.out / "provenance.json").write_text(json.dumps({
        "perturbo_version": lock["version"], "perturbo_commit": lock["commit"], "screen": args.screen,
        "source": {"file": f"{lock['root']}/{record['path']}", "sha256": digest, "bytes": args.fitted.stat().st_size},
        "lock": {k: lock[k] for k in ("status", "purpose", "date", "version", "commit", "guide_effect_strategy")} | {"fit": record},
        "converted_by": "scripts/rc13/fitted_to_calculator_bundle.py",
        "converted_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}, indent=1))

    from utils_analysis.perturbo_bundle import read_perturbo_bundle
    check = read_perturbo_bundle(args.out)
    assert list(check.gene_ids) == list(baseline.gene_ids)
    np.testing.assert_array_equal(check.beta_0, baseline.beta_0)
    np.testing.assert_array_equal(check.theta, baseline.theta)
    np.testing.assert_allclose(check.population_mean_umis, baseline.population_mean_umis, rtol=1e-12)
    assert check.perturbo_version == lock["version"]
    size = sum(p.stat().st_size for p in args.out.iterdir())
    print(f"{args.screen}: {check.n_genes:,} genes, {check.n_fit_cells:,} baseline cells, PerTurbo {check.perturbo_version} "
          f"({lock['commit'][:7]}); {args.out} {size / 1e6:.1f} MB; identical to the fitted file")


if __name__ == "__main__":
    main()
