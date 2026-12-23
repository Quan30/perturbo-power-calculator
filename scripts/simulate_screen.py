#!/usr/bin/env python
"""Screen-wide power for YOUR OWN screen: simulate it from its PerTurbo fit, locally, and load the result in Analysis 3.

Input is the fitted.h5mu PerTurbo (>= 2.0.0rc13) writes for every run. The command simulates repeated
copies of your screen at the designs you choose (cells per guide x sequencing depth), with true
effects planted on candidate pairs you supply, analyses each copy with the PerTurbo CLI exactly like a
real screen, and summarises how often the true effects are found. Same design as the calculator's
built-in Gasperini simulations (matched design: the same planted pairs at every design).

    python scripts/simulate_screen.py --fitted run/fitted.h5mu --pairs candidate_pairs.csv --out my_power \\
        --cells 50 100 200 500 --depths 0.5 1 2 --replicates 10 --n-elements 300 --n-planted 60 --device gpu

``--pairs``: CSV with columns element, gene (gene = the fit's gene IDs): the candidate cis pairs of your
enhancers. One true effect (``--effect-percent`` decrease) is planted per planted element; all other
candidate pairs stay null, and BH runs over all of them, as in your real analysis.

Supported: high-MOI (cis) screens, from a fitted.h5mu with PerTurbo's native export (>= 2.0.0rc13). Low-MOI
(trans) screens are refused with a message: the built-in genome-wide grid was made with research scripts
(scripts/rc12/grids/), not a tested user workflow.

Designs: by default a sampled grid, each --cells at 1x depth plus each --depths at the middle cell number;
--full-grid simulates every cells x depth combination (len(cells) x len(depths) designs). The best design for a
budget in the app is searched among the simulated designs only.

Output: <out>/run/ (the simulations; run/runtime.json records the code that ran) and <out>/calculator/
(screen_grid_summary.csv, screen_pair_power.parquet, screen_provenance.json).

Versions: before simulating, the command identifies the input fit (its PerTurbo version and file checksum), the
simulator (the perturbo package of this Python, with its Git commit), the CLI given by --perturbo (the package behind
it) and the calculator commit, and stops if the fit, simulator and CLI are different PerTurbo releases or commits.
--allow-version-mismatch '<reason>' runs anyway and records the reason. Each analysis log must name the identified CLI. In the app: Analysis 3 -> Simulation results ->
"Your own screen", and give <out>/calculator. Heavy runs: use a GPU (--device gpu); the CPU works
for small screens.
"""
from __future__ import annotations

import argparse
import json
import math
import shlex
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
GRIDS = REPO / "scripts" / "rc12" / "grids"
SCREEN = "user_screen"


def run(cmd: list[str], log: Path | None = None) -> None:
    if log is None:
        subprocess.run(cmd, check=True)
        return
    with log.open("w") as handle:
        result = subprocess.run(cmd, stdout=handle, stderr=subprocess.STDOUT)
    if result.returncode:
        raise SystemExit(f"command failed ({result.returncode}): {' '.join(map(shlex.quote, cmd))}\n"
                         + "\n".join(log.read_text().splitlines()[-20:]))


def cli_flags(meta: dict) -> list[str]:
    """PerTurbo CLI flags that analyse a simulated copy like the original fit (high MOI, all-cells CRT)."""
    setup = meta.get("setup") or {}
    state = meta.get("covariate_transform_state") or {}
    flags = ["--modality-key", setup.get("rna_modality", "gene"), "--perturbation-modality-key", setup.get("perturbation_modality", "guide"),
             "--perturbation-element-varm-key", "guide_intended_target_pairs", "--perturbation-element-names-uns-key", "intended_targets",
             "--library-size-key", setup.get("library_size_key") or "total_umis", "--size-factor-mode", "observed"]
    continuous = list(state.get("continuous_covariates") or [])
    if continuous:
        flags += ["--continuous-covariates", *continuous]
    if state.get("batch_covariate"):
        flags += ["--batch-covariate", state["batch_covariate"]]
    return flags + ["--crt", "--crt-only", "--crt-pool", "all-cells", "--crt-mechanism", "propensity",
                    "--crt-tail-families", "saddlepoint", "--crt-saddlepoint-only", "--crt-allow-unconverged-baseline",
                    "--no-save-model-params", "--output-format", "legacy"]


def check_supported(meta: dict) -> None:
    """Refuse fits this command cannot simulate, with the reason and what to do instead."""
    mode = meta.get("input_mode")
    if mode != "high_moi":
        raise SystemExit(f"This command simulates high-MOI (cis) screens; this fit is '{mode or 'unknown'}' (uns['_perturbo'] "
                         "metadata input_mode). Low-MOI (trans) screens are not supported as a user workflow yet: the "
                         "calculator's genome-wide grid was made with research scripts (scripts/rc12/grids/matched_grid.py, "
                         "run_grid.sbatch). Analyses 1-2 still run on this fit in the app.")


def design_list(cells: list[int], depths: list[float], full: bool) -> list[dict]:
    """The simulated designs: every cells x depth (full) or each cells at 1x plus each depth at the middle cells (sampled)."""
    cells = sorted(set(int(c) for c in cells))
    depths = sorted(set(float(d) for d in depths) | {1.0})
    if full:
        return [{"cells": c, "depth": d} for d in depths for c in cells]
    mid = cells[len(cells) // 2]
    return [{"cells": c, "depth": 1.0} for c in cells] + [{"cells": mid, "depth": d} for d in depths if d != 1.0]


def reference_screen(fitted: Path, meta: dict) -> dict:
    """Mean UMIs per cell (= 1x depth), cells, guides and guides per cell of the user's real screen."""
    import h5py
    from anndata.io import read_elem
    setup = meta.get("setup") or {}
    rna, guide, lib = setup.get("rna_modality", "gene"), setup.get("perturbation_modality", "guide"), setup.get("library_size_key") or "total_umis"
    with h5py.File(fitted, "r") as handle:
        umis = np.asarray(read_elem(handle[f"mod/{rna}/obs/{lib}"]), dtype=float)
        g = handle[f"mod/{guide}/var"]
        n_guides = len(read_elem(g[g.attrs["_index"]]))
        crt = read_elem(handle["uns/_perturbo/crt_metadata"]) if "uns/_perturbo/crt_metadata" in handle else {}
    measured = (crt or {}).get("measured", {}) if isinstance(crt, dict) else {}
    return {"source": fitted.name, "mean_umis_per_cell": float(umis.mean()), "median_umis_per_cell": float(np.median(umis)),
            "n_cells": int(len(umis)), "n_units": int(n_guides), "unit_name": "guides",
            "units_per_cell_mean": float(np.asarray(measured.get("mean_guides_per_cell", 1.0)))}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--fitted", type=Path, required=True)
    p.add_argument("--pairs", type=Path, required=True, help="CSV with element, gene: candidate cis pairs of your enhancers")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cells", type=int, nargs="+", default=[50, 100, 200, 500])
    p.add_argument("--depths", type=float, nargs="+", default=[0.5, 1.0, 2.0],
                   help="depths (x the real screen); sampled at the middle cells level unless --full-grid")
    p.add_argument("--full-grid", action="store_true", help="simulate every cells x depth combination")
    p.add_argument("--replicates", type=int, default=10)
    p.add_argument("--n-elements", type=int, default=300)
    p.add_argument("--n-planted", type=int, default=60)
    p.add_argument("--effect-percent", type=float, default=35.0, help="true decrease planted on each planted pair")
    p.add_argument("--guides-per-element", type=int, default=2)
    p.add_argument("--moi", type=float, default=None, help="guides per cell (default: the real screen's)")
    p.add_argument("--seed", type=int, default=20261130)
    p.add_argument("--device", choices=("cpu", "gpu"), default="gpu")
    p.add_argument("--perturbo", default="perturbo", help="the PerTurbo CLI to call")
    p.add_argument("--label", default="Your screen (cis)")
    p.add_argument("--allow-version-mismatch", default=None, metavar="REASON",
                   help="run even if the fit, simulator and CLI are different PerTurbo versions; the reason is recorded")
    a = p.parse_args()

    sys.path.insert(0, str(GRIDS))
    sys.path.insert(0, str(REPO))
    import fixed_design_grid as fdg  # noqa: E402
    meta = fdg.load_harness("builtin")[0].require_perturbo_bundle(a.fitted)
    check_supported(meta)
    from utils_analysis import runtime_identity as rid
    from utils_analysis.perturbo_fitted import read_fitted
    fit = read_fitted(a.fitted)
    runtime = {"fit": {"file": str(a.fitted.resolve()), "version": fit.perturbo_version,
                       "commit": meta.get("perturbo_commit"), "sha256": rid.file_sha256(a.fitted)},
               "simulator": rid.python_package(sys.executable), "cli": rid.cli_identity(a.perturbo),
               "calculator": rid.calculator_identity(REPO),
               "scripts": {name: rid.file_sha256(GRIDS / name) for name in ("matched_grid.py", "fixed_design_grid.py")}}
    try:
        runtime["check"] = rid.check_versions(runtime["fit"], runtime["simulator"], runtime["cli"], a.allow_version_mismatch)
    except rid.VersionMismatch as err:
        raise SystemExit(str(err))
    print("[versions] " + rid.describe(runtime["fit"], runtime["simulator"], runtime["cli"])
          + (f"; allowed: {a.allow_version_mismatch}" if runtime["check"]["allowed_because"] else ""), flush=True)
    for note in runtime["check"]["unverified"]:
        print(f"[versions] UNVERIFIED: {note}; the run goes ahead and runtime.json records it", flush=True)
    ref = reference_screen(a.fitted, meta)
    moi = a.moi or max(ref["units_per_cell_mean"], 1.0)
    pairs = pd.read_csv(a.pairs).rename(columns={"gene": "ENSG.targetgene", "element": "gRNAgroup"})
    if not {"gRNAgroup", "ENSG.targetgene"} <= set(pairs.columns):
        raise SystemExit("--pairs needs columns element, gene")
    run_dir, calc_dir = a.out / "run", a.out / "calculator"
    run_dir.mkdir(parents=True, exist_ok=True)
    calc_dir.mkdir(parents=True, exist_ok=True)
    table = run_dir / "pair_table.tsv"
    pairs.assign(general_group="user")[["gRNAgroup", "general_group", "ENSG.targetgene"]].to_csv(table, sep="\t", index=False)
    grid = design_list(a.cells, a.depths, a.full_grid)
    print(f"[designs] {len(grid)} {'(every cells x depth)' if a.full_grid else '(sampled: cells at 1x, depths at the middle cells)'}: "
          + ", ".join(f"{g['cells']}x{g['depth']:g}" for g in grid), flush=True)
    spec = {"_comment": "simulate_screen.py: matched design on the user's fitted screen", "screen": SCREEN, "mode": "high_moi",
            "bundle": str(a.fitted.resolve()), "source": str(a.fitted.resolve()), "pair_table": str(table),
            "design_seed": a.seed, "replicates": a.replicates, "lfc": math.log(1 - a.effect_percent / 100),
            "n_elements": a.n_elements, "n_planted": a.n_planted, "n_ntc": 20, "guides_per_element": a.guides_per_element,
            "moi": moi, "grid": grid, "grid_kind": "full" if a.full_grid else "sampled", "cli_flags": cli_flags(meta)}
    (run_dir / "spec.json").write_text(json.dumps(spec, indent=1))
    (run_dir / "runtime.json").write_text(json.dumps(runtime, indent=1))
    driver = [sys.executable, str(GRIDS / "matched_grid.py")]
    t0 = time.time()
    run([*driver, "design", "--spec", str(run_dir / "spec.json"), "--harness-dir", "builtin", "--out-dir", str(run_dir)],
        run_dir / "design.log")
    tasks = pd.read_csv(run_dir / "tasks.tsv", sep="\t")
    print(f"{len(tasks)} simulated screens ({len(grid)} designs x {a.replicates}); PerTurbo on {a.device}", flush=True)
    for i, row in tasks.iterrows():
        k, r = int(row["object"]), int(row["replicate"])
        run([*driver, "simulate", "--out-dir", str(run_dir), "--object", str(k), "--replicate", str(r)])
        rep = next((run_dir / "runs").glob(f"obj{k:02d}_*/rep{r:03d}"))
        extra = ["--pairs-to-test", str(rep / "pairs_to_test.csv")] if (rep / "pairs_to_test.csv").exists() else []
        run([a.perturbo, "--input", str(rep / "sim.h5mu"), "--out-dir", str(rep / "perturbo"), "--device", a.device,
             "--no-progress-bar", *spec["cli_flags"], *extra], rep / "perturbo.log")
        if not rid.log_line_matches(rep / "perturbo.log", runtime["cli"]):
            raise SystemExit(f"{rep / 'perturbo.log'} does not name the identified CLI ({runtime['cli'].get('version')} in "
                             f"{runtime['cli'].get('location')}): a different PerTurbo ran")
        run([*driver, "collect", "--out-dir", str(run_dir), "--object", str(k), "--replicate", str(r), "--drop-large"])
        print(f"  {i + 1}/{len(tasks)} done ({(time.time() - t0) / 60:.1f} min)", flush=True)
    run([*driver, "summarize", "--out-dir", str(run_dir)], run_dir / "summarize.log")

    # export in the app's Analysis 3 table format
    summary = pd.read_csv(run_dir / "grid_summary.csv").rename(columns={"cells_per_guide_mean": "cells_per_unit_mean"})
    summary.insert(0, "screen", SCREEN)
    summary.insert(1, "screen_label", a.label)
    summary.insert(2, "cells_unit", "cells per guide")
    summary["umis_per_cell"] = summary["depth"] * ref["mean_umis_per_cell"]
    power = pd.read_parquet(run_dir / "pair_power.parquet")
    truth = pd.read_parquet(run_dir / "truth.parquet")
    power = power.merge(truth.loc[truth["planted"], ["element", "gene_id", "lfc", "baseline_theta"]], on=["element", "gene_id"], how="left")
    points = summary[["object", "cells_level", "depth"]].rename(columns={"object": "object_name"})
    power = power.drop(columns=["object"]).merge(points, on="object_name", how="left")
    power["gene_symbol"] = power["gene_id"].map(dict(zip(fit.gene_ids, fit.gene_symbols))).fillna("")
    power.insert(0, "screen", SCREEN)
    summary.to_csv(calc_dir / "screen_grid_summary.csv", index=False)
    power.to_parquet(calc_dir / "screen_pair_power.parquet", index=False)
    design = json.loads((run_dir / "design.json").read_text())
    provenance = {"created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                  "perturbo": rid.describe(runtime["fit"], runtime["simulator"], runtime["cli"]), "runtime": runtime,
                  "grids": {SCREEN: {
                      "label": a.label, "run_folder": str(run_dir), "replicates": [a.replicates], "grid_points": len(grid),
                      "planted_pairs": int(design["n_planted"]), "bh_denominator": sorted(summary["bh_denominator"].unique().tolist()),
                      "lfc": [round(spec["lfc"], 10)], "spec": {k: spec[k] for k in ("design_seed", "replicates", "lfc", "n_elements", "n_planted", "grid", "grid_kind", "cli_flags")},
                      "fit_perturbo_version": fit.perturbo_version, "reference_screen": ref, "fitted_file": str(a.fitted.resolve())}}}
    (calc_dir / "screen_provenance.json").write_text(json.dumps(provenance, indent=1, default=str))
    print(f"\nDone in {(time.time() - t0) / 60:.1f} min. Load {calc_dir} in Analysis 3 (Simulation results -> Your own screen).")
    print(summary[["cells_level", "depth", "planted_recovery_mean", "null_element_fpr_p05"]].to_string(index=False))


if __name__ == "__main__":
    main()
