#!/usr/bin/env python3
"""Fit a calculator baseline with the released PerTurbo CLI (audit H7, M1, L5).

The baseline is PerTurbo's own fit folder: ``perturbo --crt-only --save-model-params`` runs
stage one (the control model the calculator needs) and the CRT on the screen, and writes the
light bundle (``metadata.json`` + ``control_fit.npz``) the app reads directly. Nothing is
hand-built: size factors are observed library sizes, batch and continuous covariates are the
screen's own, every control cell is used (no cap), and no winsorizing or outlier filter is added
beyond PerTurbo's defaults. Settings per screen type are the ones the bundled baselines were
fitted with (``scripts/rc12/fit_rc12_bundles.sbatch``). rc12 has no stage-one-only CLI mode, so
the CRT runs too; its results (``element_effects.parquet``) can be used as observed calls.

Datasets:
  gasperini  high-MOI MuData in the Gasperini layout (gene/guide modalities)
  replogle   low-MOI AnnData in the Replogle layout (gene_transcript, UMI_count, gem_group)
  custom     any low-MOI AnnData/MuData through the Data Setup mapping; a normalized copy is
             written first (controls labelled ``non-targeting``, library size, gene IDs/symbols)

After the fit: ``expression_reference.csv`` (H3), ``gene_symbols.csv`` and ``provenance.json``.
Output: ``<output-dir>/bundle/``.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import platform
import shutil
import socket
import subprocess
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from services.baseline_catalog import validate_baseline  # noqa: E402
from services.custom_data import (  # noqa: E402
    _check_raw_counts, _close_backed_data, _open_custom_data, _rna_data, control_cell_mask,
    custom_mapping_from_options, validate_custom_data_structure,
)

MISSING_MODEL_MESSAGE = (
    "The PerTurbo package (`perturbo`) is not installed in this Python environment, so a new "
    "baseline cannot be fitted. Install the pinned version with `pip install -r requirements.txt` "
    "(see README: 'Fit a new baseline'), or use one of the included baselines."
)
CONTROL_LABEL = "non-targeting"
EVERY_CELL = "1000000000"   # --max-control-cells larger than any screen: no subsampling (L5)

SCREEN_FLAGS = {
    "gasperini": [
        "--modality-key", "gene", "--perturbation-modality-key", "guide",
        "--perturbation-element-varm-key", "guide_intended_target_pairs",
        "--perturbation-element-names-uns-key", "intended_targets",
        "--library-size-key", "total_umis", "--size-factor-mode", "observed",
        "--continuous-covariates", "total_umis", "percent_mito", "--batch-covariate", "prep_batch",
        "--num-steps-control", "4000", "--minibatch-size-control", "20000", "--num-steps-betas", "300",
        "--crt-pool", "all-cells", "--crt-gene-chunk-size", "2000",
    ],
    "replogle": [
        "--perturbation-key", "gene_transcript", "--control-substring", CONTROL_LABEL,
        "--library-size-key", "UMI_count", "--size-factor-mode", "observed", "--batch-covariate", "gem_group",
        "--crt-pool", "control-anchored", "--backed",
    ],
    "custom": [
        "--perturbation-key", "perturbation", "--control-substring", CONTROL_LABEL,
        "--library-size-key", "library_size", "--size-factor-mode", "observed",
        "--crt-pool", "control-anchored",
    ],
}
SHARED_FLAGS = [
    "--max-control-cells", EVERY_CELL, "--guide-effect-strategy", "shared",
    "--crt", "--crt-only", "--crt-mechanism", "propensity", "--crt-tail-families", "saddlepoint",
    "--crt-saddlepoint-only", "--crt-allow-unconverged-baseline", "--crt-polish-baseline",
    "--crt-two-sided", "equal-tail", "--save-model-params", "--no-progress-bar",
]
SYMBOL_COLUMN = {"gasperini": "symbol", "replogle": "gene_name", "custom": "gene_name"}


def require_model_package() -> None:
    if importlib.util.find_spec("perturbo") is None:
        raise RuntimeError(MISSING_MODEL_MESSAGE)


def perturbo_executable() -> str:
    """The `perturbo` CLI of this Python environment (never a source tree on PYTHONPATH)."""
    candidate = Path(sys.executable).with_name("perturbo")
    if candidate.exists():
        return str(candidate)
    found = shutil.which("perturbo")
    if not found:
        raise RuntimeError(MISSING_MODEL_MESSAGE)
    return found


def obs_columns(path: Path, dataset: str) -> set[str] | None:
    """Column names of the RNA ``obs`` table, read with h5py (no data loaded); None if unreadable."""
    import h5py

    try:
        with h5py.File(path, "r") as handle:
            group = handle["mod"]["gene"]["obs"] if "mod" in handle and dataset == "gasperini" else handle["obs"]
            return {k for k in group.keys() if not k.startswith("__")} | set(group.attrs.get("column-order", []))
    except (OSError, KeyError):
        return None


def drop_missing_covariates(flags: list[str], columns: set[str] | None) -> tuple[list[str], list[str]]:
    """Leave out batch or continuous covariates the screen does not have; return (flags, dropped)."""
    if columns is None:
        return flags, []
    out, dropped, i = [], [], 0
    while i < len(flags):
        flag = flags[i]
        if flag == "--batch-covariate":
            if flags[i + 1] in columns:
                out += flags[i:i + 2]
            else:
                dropped.append(flags[i + 1])
            i += 2
        elif flag == "--continuous-covariates":
            j = i + 1
            values = []
            while j < len(flags) and not flags[j].startswith("--"):
                values.append(flags[j])
                j += 1
            kept = [v for v in values if v in columns]
            dropped += [v for v in values if v not in columns]
            if kept:
                out += [flag, *kept]
            i = j
        else:
            out.append(flag)
            i += 1
    return out, dropped


def build_command(dataset: str, input_path: Path, bundle_dir: Path, options: dict[str, str],
                  columns: set[str] | None = None) -> list[str]:
    """The exact CLI call for a screen type; user options only change the control-fit schedule and device.

    Covariates of the screen type that the input does not have are left out (and reported).
    """
    if dataset not in SCREEN_FLAGS:
        raise ValueError(f"Unknown dataset {dataset!r}")
    flags, dropped = drop_missing_covariates(list(SCREEN_FLAGS[dataset]), columns)
    if dropped:
        print("Note: the input has no obs column(s) " + ", ".join(dropped) + "; fitted without them.", flush=True)
    if options.get("steps"):
        if "--num-steps-control" in flags:
            flags[flags.index("--num-steps-control") + 1] = str(int(options["steps"]))
        else:
            flags += ["--num-steps-control", str(int(options["steps"])), "--num-steps-betas", "300"]
    if options.get("step_size"):
        flags += ["--step-size", str(float(options["step_size"]))]
    if options.get("device"):
        flags += ["--device", str(options["device"])]
    return [perturbo_executable(), "--input", str(input_path), "--out-dir", str(bundle_dir), *flags, *SHARED_FLAGS]


def write_custom_input(input_path: Path, options: dict[str, str], out_path: Path) -> Path:
    """A low-MOI h5ad the CLI reads directly: every cell, controls relabelled, mapped columns renamed.

    No count is changed. Labels: the mapped control cells become ``non-targeting`` (matched with
    the Data Setup rule, exact/contains/regex); other labels that happen to contain that text are
    prefixed so the CLI's substring rule cannot mistake them for controls.
    """
    import anndata as ad
    import scipy.sparse as sp

    mapping = custom_mapping_from_options(options)
    data = _open_custom_data(Path(input_path))
    try:
        validate_custom_data_structure(data, mapping)
        rna = _rna_data(data, mapping)
        labels = rna.obs[mapping.perturbation_column].astype("string")
        controls = control_cell_mask(labels, mapping.control_value, mapping.control_match).to_numpy()
        if not controls.any():
            raise ValueError("No cells match the declared negative-control value")
        matrix = rna.layers[mapping.counts_layer] if mapping.counts_layer else rna.X
        matrix = matrix[:, :] if not sp.issparse(matrix) else matrix
        counts = sp.csr_matrix(matrix.to_memory() if hasattr(matrix, "to_memory") else matrix, dtype=np.float32)
        _check_raw_counts(counts[: min(100, counts.shape[0])].toarray())
        named = labels.fillna("unlabelled").astype(str)
        named = named.where(~named.str.contains(CONTROL_LABEL, regex=False), "label_" + named)
        perturbation = np.where(controls, CONTROL_LABEL, named.to_numpy())
        library = (np.asarray(rna.obs[mapping.total_counts_column], dtype=float) if mapping.total_counts_column
                   else np.asarray(counts.sum(axis=1)).ravel())
        gene_ids = (np.asarray(rna.var[mapping.gene_id_column]).astype(str) if mapping.gene_id_column
                    else np.asarray(rna.var_names).astype(str))
        symbols = (np.asarray(rna.var[mapping.gene_symbol_column]).astype(str) if mapping.gene_symbol_column else gene_ids)
        obs = pd.DataFrame({"perturbation": pd.Categorical(perturbation), "library_size": library},
                           index=pd.Index(np.asarray(rna.obs_names).astype(str)))
        var = pd.DataFrame({"gene_name": symbols}, index=pd.Index(gene_ids))
    finally:
        _close_backed_data(data)
    if var.index.duplicated().any():
        raise ValueError("Gene identifiers must be unique")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ad.AnnData(X=counts, obs=obs, var=var).write_h5ad(out_path)
    print(f"Wrote normalized input {out_path.name}: {counts.shape[0]:,} cells ({int(controls.sum()):,} controls) "
          f"x {counts.shape[1]:,} genes", flush=True)
    return out_path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(16 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_provenance(bundle_dir: Path, *, dataset: str, command: list[str], input_path: Path, fit_input: Path,
                     started: str, status: int) -> None:
    from importlib.metadata import distribution

    import perturbo

    direct = json.loads(distribution("perturbo").read_text("direct_url.json") or "{}")
    record = {
        "screen_type": dataset,
        "perturbo_version": perturbo.__version__,
        "perturbo_source": direct.get("url"),
        "perturbo_commit": direct.get("vcs_info", {}).get("commit_id"),
        "command": command,
        "input": {"path": str(input_path), "bytes": Path(input_path).stat().st_size, "sha256": _sha256(input_path)},
        "fit_input": str(fit_input),
        "exit_status": int(status),
        "started_utc": started,
        "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "host": socket.gethostname(),
        "python": platform.python_version(),
        "writer": "scripts/fit_baseline.py",
    }
    (bundle_dir / "provenance.json").write_text(json.dumps(record, indent=2) + "\n")


def fit(dataset: str, input_path: Path, output_dir: Path, options: dict[str, str], *, runner=subprocess.run) -> Path:
    """Run the CLI, then the sidecar writers; return the validated bundle folder."""
    require_model_package()
    output_dir = Path(output_dir)
    bundle_dir = output_dir / "bundle"
    bundle_dir.mkdir(parents=True, exist_ok=True)
    fit_input = write_custom_input(input_path, options, output_dir / "custom_input.h5ad") if dataset == "custom" else Path(input_path)
    command = build_command(dataset, fit_input, bundle_dir, options, obs_columns(fit_input, dataset))
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    print("Running: " + " ".join(command), flush=True)
    status = runner(command, stdout=sys.stdout, stderr=subprocess.STDOUT).returncode
    write_provenance(bundle_dir, dataset=dataset, command=command, input_path=Path(input_path), fit_input=fit_input,
                     started=started, status=status)
    if status != 0:
        raise RuntimeError(f"perturbo exited with status {status}; see the log above")
    scripts = ROOT / "scripts" / "rc12"
    for step in (
        [sys.executable, str(scripts / "write_expression_reference.py"), "--bundle", str(bundle_dir), "--source", str(fit_input)],
        [sys.executable, str(scripts / "write_gene_symbols.py"), "--bundle", str(bundle_dir), "--source", str(fit_input),
         "--symbol-column", SYMBOL_COLUMN[dataset]],
    ):
        result = runner(step, stdout=sys.stdout, stderr=subprocess.STDOUT)
        if result.returncode != 0:
            raise RuntimeError(f"{Path(step[1]).name} failed (status {result.returncode})")
    validate_baseline(bundle_dir)
    return bundle_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--dataset", required=True, choices=sorted(SCREEN_FLAGS))
    parser.add_argument("--steps", type=int, default=None, help="control-fit steps (default: the screen type's production setting)")
    parser.add_argument("--step-size", type=float, default=None)
    parser.add_argument("--device", default=None, help="JAX device, e.g. gpu or cpu (default: PerTurbo's choice)")
    parser.add_argument("--max-cells", type=int, default=None, help=argparse.SUPPRESS)  # retired (L5): every control cell is used
    for key in ("rna_modality", "counts_layer", "perturbation_column", "control_value", "gene_id_column",
                "gene_symbol_column", "total_counts_column"):
        parser.add_argument("--" + key.replace("_", "-"))
    parser.add_argument("--control-match", choices=["exact", "contains", "regex"], default="exact")
    args = parser.parse_args()
    if args.steps is not None and args.steps < 1:
        parser.error("steps must be positive")
    if args.max_cells is not None:
        print("Note: --max-cells is retired; every control cell is used.", flush=True)
    options = {k: str(v) for k, v in vars(args).items()
               if k not in {"input", "output_dir", "dataset", "max_cells"} and v is not None}
    folder = args.output_dir
    folder.mkdir(parents=True, exist_ok=True)
    try:
        print(f"Fitting {args.dataset} baseline from {args.input} with the PerTurbo CLI", flush=True)
        fit(args.dataset, args.input, folder, options)
        payload = {"status": "complete"}
        print("Baseline fit complete", flush=True)
    except Exception as exc:
        traceback.print_exc()
        payload = {"status": "failed", "error": str(exc)}
    temp = folder / "status.tmp"
    temp.write_text(json.dumps(payload))
    temp.replace(folder / "status.json")
    if payload["status"] != "complete":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
