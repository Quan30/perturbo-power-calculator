#!/usr/bin/env python
"""Calculator baseline folder from Logan's compact rc13 baseline export (calculator_inputs_39462f9/baselines).

    compact_to_calculator_bundle.py --npz <screen>.npz --json <screen>.json --template <rc12 bundle folder> \
        --lock <LOCK.json> --screen <screen id> --out <new folder>

For screens whose full fitted.h5mu is not available yet. The compact export has the fitted arrays
(beta_0, theta, covariate_coef, baseline size factors, gene ids) and the covariate transform, but not
the per-cell covariates, so the folder takes the setup and source path from the rc12 bundle of the
same screen (``--template``), after checking that both fits use the same genes and the same baseline
cells (identical size factors). Mean UMIs per cell are then computed by
``scripts/rc12/write_expression_reference.py`` from the source cells, as for every bundled baseline.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("npz", "json", "template", "lock", "out"):
        p.add_argument(f"--{name}", type=Path, required=True)
    p.add_argument("--screen", required=True)
    a = p.parse_args()
    lock = json.loads(a.lock.read_text())
    record = next(f for f in lock["fits"] if f["screen"] == a.screen)
    info = json.loads(a.json.read_text())
    if info["sha256_source"] != record["sha256"] or info["commit"] != lock["commit"]:
        raise SystemExit("compact export does not belong to the locked fit")
    template = json.loads((a.template / "metadata.json").read_text())
    with np.load(a.npz, allow_pickle=False) as z:
        arrays = {k: np.asarray(z[k]) for k in z.files}
    with np.load(a.template / "control_fit.npz", allow_pickle=False) as z:
        template_sf = np.asarray(z["size_factors"])
    gene_ids = arrays["gene_ids"].astype(str) if "gene_ids" in arrays else arrays["gene_names"].astype(str)
    if list(gene_ids) != [str(g) for g in template["gene_names"]]:
        raise SystemExit("gene axis differs from the template bundle")
    if arrays["size_factors"].shape != template_sf.shape or not np.array_equal(arrays["size_factors"], template_sf):
        raise SystemExit("baseline cells differ from the template bundle (size factors not identical)")

    a.out.mkdir(parents=True, exist_ok=False)
    meta = dict(template, producer="perturbo", bundle_format="light_model_params", bundle_version=2,
                perturbo_version=lock["version"], size_factor_mode=info["size_factor_mode"],
                library_size_center_log_mean=info["library_size_center_log_mean"],
                covariate_transform_state=info["covariate_transform_state"],
                n_baseline_cells=info["n_baseline_cells"], baseline_cell_mapping=info["baseline_cell_mapping"])
    (a.out / "metadata.json").write_text(json.dumps(meta, indent=1, default=str))
    np.savez_compressed(a.out / "control_fit.npz", **{k: arrays[k] for k in ("beta_0", "theta", "covariate_coef", "size_factors")})
    symbols = a.template / "gene_symbols.csv"
    if symbols.is_file():
        (a.out / "gene_symbols.csv").write_text(symbols.read_text())
    (a.out / "provenance.json").write_text(json.dumps({
        "perturbo_version": lock["version"], "perturbo_commit": lock["commit"], "screen": a.screen,
        "source": {"file": f"{lock['root']}/{record['path']}", "sha256": record["sha256"], "bytes": record["bytes"]},
        "compact_export": {"file": a.npz.name, "sha256": hashlib.sha256(a.npz.read_bytes()).hexdigest()},
        "lock": {k: lock[k] for k in ("status", "purpose", "date", "version", "commit", "guide_effect_strategy")} | {"fit": record},
        "setup_from": f"{a.template.name} (same genes and baseline cells; checked)",
        "converted_by": "scripts/rc13/compact_to_calculator_bundle.py",
        "converted_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}, indent=1))
    print(f"{a.screen}: {len(gene_ids):,} genes, {arrays['size_factors'].shape[0]:,} baseline cells -> {a.out}")


if __name__ == "__main__":
    main()
