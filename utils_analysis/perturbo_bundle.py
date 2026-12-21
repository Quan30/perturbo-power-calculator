"""Read a PerTurbo model bundle (the folder `perturbo --save-model-params` writes) as a baseline.

A bundle is a folder with PerTurbo's own `metadata.json` (gene axis, setup, covariate transform)
and `control_fit.npz` (the fitted control model: `beta_0`, `theta`, size factors, covariate
coefficients). The calculator reads these files directly: it never imports `perturbo` (which
would pull in JAX) and never refits.

Rules, from the PerTurbo v2.0.0rc12/rc13 light bundle format (rc13's fitted.h5mu is read by perturbo_fitted):

* `metadata.json` must say `producer == "perturbo"`, `bundle_format == "light_model_params"` and
  `bundle_version == 2`.
* The PerTurbo version is not stored in `metadata.json`. The CLI writes it to `crt_metadata.json`
  and `covariate_metadata.json`; the calculator's own fit scripts also write `provenance.json`.
  A bundle without a version in any of them is refused, so every baseline in the app can be traced
  to a PerTurbo release.
* Size factors must be `observed` (log library size minus `library_size_center_log_mean`). Then
  `exp(beta_0)` is a gene's expected count at the mean log library size in the reference batch,
  the same definition the simulated design grids and Figure 6 use for "baseline expression".
* Gene identifiers are `metadata.json["gene_names"]`. Display symbols come from an optional
  `gene_symbols.csv` (columns `gene_id`, `gene_symbol`) in the same folder; without it, the
  identifiers are shown.
* A gene's mean expression in the screen (UMIs per cell at 1x depth) is not `exp(beta_0)`: the
  fitted mean of a cell is `exp(beta_0 + size_factor + covariates @ covariate_coef)` (audit H3).
  `scripts/rc12/write_expression_reference.py` averages it over the control-fit cells with rc12's
  own covariate transform and writes `expression_reference.csv` (`gene_id`,
  `population_mean_umis`) into the folder. Without that file the mean is exact only when the fit
  has no covariates (`exp(beta_0)` times the mean of `exp(size_factor)`); otherwise it is unknown
  and `population_mean_umis` is None.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

PINNED_PERTURBO_VERSION = "2.0.0rc13"   # the PyPI release (14 Dec 2026); analysis code of build 39462f9, the locked manuscript fits
METADATA_FILE = "metadata.json"
CONTROL_FIT_FILE = "control_fit.npz"
GENE_SYMBOLS_FILE = "gene_symbols.csv"
EXPRESSION_REFERENCE_FILE = "expression_reference.csv"
VERSION_FILES = ("provenance.json", "crt_metadata.json", "covariate_metadata.json")
BUNDLE_FORMAT = "light_model_params"
BUNDLE_VERSION = 2


@dataclass(frozen=True)
class PerturboBaseline:
    """Gene-level baseline read from a PerTurbo bundle, with the facts the app shows about it."""

    path: Path
    gene_ids: np.ndarray
    gene_symbols: np.ndarray
    has_gene_symbols: bool
    beta_0: np.ndarray
    theta: np.ndarray
    perturbo_version: str
    version_source: str
    input_mode: str | None
    n_fit_cells: int | None
    batch_covariate: str | None
    continuous_covariates: tuple[str, ...]
    source_file: str | None
    population_mean_umis: np.ndarray | None = None   # mean UMIs/cell at 1x depth, per gene (H3)
    population_mean_basis: str = "unavailable"

    @property
    def n_genes(self) -> int:
        return len(self.gene_ids)

    @property
    def matches_pinned_version(self) -> bool:
        return self.perturbo_version == PINNED_PERTURBO_VERSION


def bundle_root(path: str | Path) -> Path | None:
    """The bundle folder for `path` (the folder itself or a file inside it), or None."""
    path = Path(path).expanduser()
    folder = path if path.is_dir() else path.parent
    if (folder / METADATA_FILE).is_file() and (folder / CONTROL_FIT_FILE).is_file():
        return folder
    return None


def is_perturbo_bundle(path: str | Path) -> bool:
    """A bundle folder (or a file in it), or a fitted .h5mu/.h5ad (utils_analysis.perturbo_fitted)."""
    path = Path(path).expanduser()
    if path.is_file() and path.suffix.lower() in (".h5mu", ".h5ad"):
        from utils_analysis.perturbo_fitted import is_fitted_file
        return is_fitted_file(path)
    if path.is_file() and path.name not in (METADATA_FILE, CONTROL_FIT_FILE):
        return False
    return bundle_root(path) is not None


def _read_json(path: Path) -> dict:
    with path.open() as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"{path.name} is not a JSON object")
    return value


def _find_version(folder: Path) -> tuple[str, str]:
    for name in VERSION_FILES:
        candidate = folder / name
        if candidate.is_file():
            version = _read_json(candidate).get("perturbo_version")
            if isinstance(version, str) and version.strip():
                return version.strip(), name
    raise ValueError(
        "The PerTurbo version of this fit cannot be confirmed: none of "
        + ", ".join(VERSION_FILES)
        + " in the folder records perturbo_version. Copy crt_metadata.json or "
        "covariate_metadata.json from the same PerTurbo run into the folder."
    )


def _read_symbols(folder: Path, gene_ids: np.ndarray) -> tuple[np.ndarray, bool]:
    table = folder / GENE_SYMBOLS_FILE
    if not table.is_file():
        return gene_ids.copy(), False
    frame = pd.read_csv(table, dtype=str, keep_default_na=False)
    missing = {"gene_id", "gene_symbol"} - set(frame.columns)
    if missing:
        raise ValueError(f"{GENE_SYMBOLS_FILE} is missing columns: {', '.join(sorted(missing))}")
    if frame["gene_id"].duplicated().any():
        raise ValueError(f"{GENE_SYMBOLS_FILE} lists a gene_id more than once")
    lookup = dict(zip(frame["gene_id"], frame["gene_symbol"]))
    symbols = np.array([lookup.get(gene) or gene for gene in gene_ids], dtype=object).astype(str)
    return symbols, True


def _read_population_mean(folder: Path, gene_ids: np.ndarray, beta_0: np.ndarray,
                          size_factors: np.ndarray | None, n_covariate_terms: int) -> tuple[np.ndarray | None, str]:
    """Per-gene mean UMIs/cell at 1x depth: the sidecar file, or exact when there are no covariates."""
    table = folder / EXPRESSION_REFERENCE_FILE
    if table.is_file():
        frame = pd.read_csv(table, dtype={"gene_id": str})
        missing = {"gene_id", "population_mean_umis"} - set(frame.columns)
        if missing:
            raise ValueError(f"{EXPRESSION_REFERENCE_FILE} is missing columns: {', '.join(sorted(missing))}")
        if frame["gene_id"].tolist() != list(gene_ids):
            raise ValueError(f"{EXPRESSION_REFERENCE_FILE} does not list the bundle's genes in the bundle's order")
        values = pd.to_numeric(frame["population_mean_umis"], errors="coerce").to_numpy(float)
        if not np.isfinite(values).all() or (values <= 0).any():
            raise ValueError(f"{EXPRESSION_REFERENCE_FILE} has non-finite or non-positive means")
        return values, "mean over the control-fit cells of exp(beta_0 + size factor + covariates), from " + EXPRESSION_REFERENCE_FILE
    if n_covariate_terms == 0 and size_factors is not None and np.size(size_factors):
        factor = float(np.mean(np.exp(np.asarray(size_factors, dtype=float))))
        return np.exp(beta_0) * factor, "exp(beta_0) x mean exp(size factor) over the control-fit cells (fit has no covariates)"
    return None, "unavailable: the fit has covariates and the folder has no " + EXPRESSION_REFERENCE_FILE


def read_perturbo_bundle(path: str | Path) -> PerturboBaseline:
    """Read and check a PerTurbo bundle folder or fitted .h5mu/.h5ad. Raises ValueError with a readable reason."""
    if Path(path).expanduser().is_file() and Path(path).suffix.lower() in (".h5mu", ".h5ad"):
        from utils_analysis.perturbo_fitted import read_fitted
        return read_fitted(path)
    folder = bundle_root(path)
    if folder is None:
        raise ValueError(
            f"Not a PerTurbo model bundle: expected {METADATA_FILE} and {CONTROL_FIT_FILE} in "
            f"{Path(path).name or path}. Run perturbo with --save-model-params (the default)."
        )
    folder = folder.resolve()
    metadata = _read_json(folder / METADATA_FILE)
    if metadata.get("producer") != "perturbo":
        raise ValueError("metadata.json was not written by PerTurbo (producer is not 'perturbo')")
    if metadata.get("bundle_format") != BUNDLE_FORMAT:
        raise ValueError(
            f"Unsupported bundle format {metadata.get('bundle_format')!r}; expected {BUNDLE_FORMAT!r}"
        )
    if metadata.get("bundle_version") != BUNDLE_VERSION:
        raise ValueError(
            f"Unsupported bundle version {metadata.get('bundle_version')!r}; this calculator reads "
            f"version {BUNDLE_VERSION} (PerTurbo {PINNED_PERTURBO_VERSION})"
        )
    mode = metadata.get("size_factor_mode")
    if mode != "observed":
        raise ValueError(
            f"This fit used size_factor_mode={mode!r}. The calculator needs observed size factors "
            "(perturbo --size-factor-mode observed, the default) so that baseline expression is on "
            "the same scale as the simulated design grids."
        )
    version, version_source = _find_version(folder)

    gene_ids = np.asarray(metadata.get("gene_names") or [], dtype=object).astype(str)
    with np.load(folder / CONTROL_FIT_FILE, allow_pickle=False) as fit:
        missing = {"beta_0", "theta"} - set(fit.files)
        if missing:
            raise ValueError("control_fit.npz is missing: " + ", ".join(sorted(missing)))
        beta_0 = np.asarray(fit["beta_0"], dtype=float).reshape(-1)
        theta = np.asarray(fit["theta"], dtype=float).reshape(-1)
        size_factors = np.asarray(fit["size_factors"]) if "size_factors" in fit.files else None
        n_fit_cells = int(size_factors.shape[0]) if size_factors is not None else None
        n_covariate_terms = int(np.asarray(fit["covariate_coef"]).shape[0]) if "covariate_coef" in fit.files else 0
    if not len(gene_ids) or len({len(gene_ids), len(beta_0), len(theta)}) != 1:
        raise ValueError(
            f"metadata.json lists {len(gene_ids)} genes but control_fit.npz has "
            f"{len(beta_0)} beta_0 and {len(theta)} theta values"
        )
    if not np.isfinite(beta_0).all() or not np.isfinite(theta).all() or (theta <= 0).any():
        raise ValueError("control_fit.npz has non-finite beta_0 or non-positive theta values")
    if any(not gene or gene.lower() == "nan" for gene in gene_ids) or len(set(gene_ids)) != len(gene_ids):
        raise ValueError("metadata.json gene_names must be unique and nonempty")
    symbols, has_symbols = _read_symbols(folder, gene_ids)
    population_mean, population_basis = _read_population_mean(folder, gene_ids, beta_0, size_factors, n_covariate_terms)

    transform = metadata.get("covariate_transform_state") or {}
    setup = metadata.get("setup") or {}
    source = metadata.get("source") or {}
    return PerturboBaseline(
        path=folder,
        gene_ids=gene_ids,
        gene_symbols=symbols,
        has_gene_symbols=has_symbols,
        beta_0=beta_0,
        theta=theta,
        perturbo_version=version,
        version_source=version_source,
        input_mode=metadata.get("input_mode"),
        n_fit_cells=n_fit_cells,
        batch_covariate=transform.get("batch_covariate") or setup.get("batch_key"),
        continuous_covariates=tuple(transform.get("continuous_covariates") or setup.get("continuous_covariates_keys") or ()),
        source_file=Path(source["path"]).name if isinstance(source, dict) and source.get("path") else None,
        population_mean_umis=population_mean,
        population_mean_basis=population_basis,
    )


def describe_bundle(baseline: PerturboBaseline) -> str:
    """One line for the UI: version, genes, controls, design."""
    parts = [f"PerTurbo {baseline.perturbo_version}", f"{baseline.n_genes:,} genes"]
    if baseline.n_fit_cells:
        parts.append(f"{baseline.n_fit_cells:,} cells in baseline fit")
    if baseline.input_mode:
        parts.append(baseline.input_mode.replace("_", " ").replace("moi", "MOI"))
    if baseline.batch_covariate:
        parts.append(f"batch: {baseline.batch_covariate}")
    if baseline.source_file:
        parts.append(f"input: {baseline.source_file}")
    return " · ".join(parts)
