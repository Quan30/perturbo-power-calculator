"""Read PerTurbo's native fitted MuData (``fitted.h5mu``, PerTurbo >= 2.0.0rc13) as a calculator baseline.

PerTurbo writes one self-contained file per run: the screen's assays plus the fit under
``uns["_perturbo"]`` (export schema 1, ``bundle_format = "fitted_mudata"``):

* ``metadata``: gene axis (``gene_names``), ``setup`` (modality names, keys), ``perturbo_version``,
  ``size_factor_mode``, ``covariate_transform_state``, ``n_baseline_cells``, ``baseline_cell_mapping``;
* ``control_fit``: ``beta_0``, ``theta``, ``covariate_coef`` (features x genes), ``size_factors``
  (baseline cells x 1), ...;
* ``cell_covariates``: the transformed covariate matrix of the analysed cells; ``baseline_cell_indices``
  when the baseline used a subset of them;
* ``effects``: element x gene results (``posterior_mean``, ``p_value``, ``q_global``, ``q_element``,
  ``q_cis`` when a cis family was declared).

The calculator reads only these groups and the RNA ``var`` table (for gene symbols) with
``anndata.io.read_elem``; it never loads the count matrix and never imports ``perturbo``. A gene's
mean UMIs per cell in the screen (the expression the app shows) is the mean over the baseline
cells of exp(beta_0 + size factor + covariates @ covariate_coef), computed in blocks.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

UNS_KEY = "_perturbo"
BUNDLE_FORMAT = "fitted_mudata"
SCHEMA_VERSION = 1
SUFFIXES = (".h5mu",)
SYMBOL_COLUMNS = ("symbol", "gene_symbol", "gene_symbols", "gene_name", "feature_name")
_BLOCK = 4096


def _open(path: Path):
    import h5py
    return h5py.File(path, "r")


def is_fitted_file(path: str | Path) -> bool:
    """True for an .h5mu file that carries PerTurbo's fitted results (uns['_perturbo'])."""
    path = Path(path).expanduser()
    if not path.is_file() or path.suffix.lower() not in SUFFIXES:
        return False
    try:
        with _open(path) as handle:
            return f"uns/{UNS_KEY}/metadata" in handle
    except OSError:
        return False


def _plain(value):
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, bytes):
        return value.decode()
    return value


def _legacy_categorical(group, name: str) -> np.ndarray | None:
    """Old AnnData categorical column: integer codes with labels in ``__categories/<name>``; None if not that layout."""
    column = group[name]
    if not hasattr(column, "dtype") or column.dtype.kind not in "iu":
        return None
    if "__categories" not in group or name not in group["__categories"]:
        return None
    labels = np.asarray(group["__categories"][name].asstr()[()] if group["__categories"][name].dtype.kind in "OSU"
                        else group["__categories"][name][()]).astype(str)
    codes = np.asarray(column[()], dtype=np.int64)
    out = np.where(codes >= 0, labels[np.clip(codes, 0, len(labels) - 1)], "")
    return out.astype(str)


def _read_var(group) -> pd.DataFrame | None:
    """The RNA gene table: its index plus the readable symbol/ID columns only.

    Large screen files can carry legacy-encoded categorical columns (categories stored as an HDF5
    reference) that anndata cannot read; the calculator needs only identifiers and symbols, so
    unreadable columns are skipped instead of failing the import.
    """
    from anndata.io import read_elem
    try:
        var = read_elem(group)
        for name in (*SYMBOL_COLUMNS, "gene_ids", "gene_id", "gene_name"):
            if name in var.columns:
                decoded = _legacy_categorical(group, name)
                if decoded is not None and len(decoded) == len(var):
                    var[name] = decoded
        return var
    except (KeyError, ValueError, TypeError, OSError):
        pass
    index_key = group.attrs.get("_index", "_index")
    index_key = index_key.decode() if isinstance(index_key, bytes) else str(index_key)
    try:
        index = pd.Index(np.asarray(read_elem(group[index_key])).astype(str))
    except (KeyError, ValueError, TypeError, OSError):
        return None
    columns = {}
    for name in (*SYMBOL_COLUMNS, "gene_ids", "gene_id", "gene_name"):
        if name in group and name != index_key:
            try:
                values = _legacy_categorical(group, name)
                if values is None:
                    values = np.asarray(read_elem(group[name])).astype(str)
            except (KeyError, ValueError, TypeError, OSError):
                continue
            if len(values) == len(index):
                columns[name] = values
    return pd.DataFrame(columns, index=index)


def _population_mean(beta_0, coef, size_factors, covariates) -> np.ndarray:
    """Mean over baseline cells of exp(beta_0 + size factor + covariates @ coef), in cell blocks."""
    total = np.zeros(len(beta_0), dtype=np.float64)
    n = len(size_factors)
    for start in range(0, n, _BLOCK):
        eta = beta_0[None, :] + size_factors[start:start + _BLOCK, None]
        if covariates is not None and coef is not None and coef.size:
            eta = eta + covariates[start:start + _BLOCK] @ coef
        total += np.exp(eta).sum(axis=0)
    return total / n


def read_fitted(path: str | Path):
    """Read and check a PerTurbo fitted.h5mu; returns a PerturboBaseline. Raises ValueError with a readable reason."""
    from anndata.io import read_elem
    from utils_analysis.perturbo_bundle import PerturboBaseline

    path = Path(path).expanduser().resolve()
    if path.suffix.lower() not in SUFFIXES:
        raise ValueError(f"A fitted PerTurbo file is a .h5mu (PerTurbo's fitted.h5mu), not {path.suffix or 'a folder'}")
    with _open(path) as handle:
        if f"uns/{UNS_KEY}/metadata" not in handle:
            raise ValueError(f"{path.name} holds data but no PerTurbo fit (no uns['{UNS_KEY}']). Run PerTurbo on it first; "
                             "it writes fitted.h5mu.")
        pt = handle[f"uns/{UNS_KEY}"]
        meta = _plain(read_elem(pt["metadata"]))
        if meta.get("method") != "perturbo" or meta.get("bundle_format") != BUNDLE_FORMAT:
            raise ValueError(f"uns['{UNS_KEY}'] is not a PerTurbo fitted MuData "
                             f"(method {meta.get('method')!r}, format {meta.get('bundle_format')!r})")
        if int(meta.get("export_schema_version", -1)) != SCHEMA_VERSION:
            raise ValueError(f"Unsupported PerTurbo export schema {meta.get('export_schema_version')!r}; this calculator "
                             f"reads schema {SCHEMA_VERSION}")
        version = str(meta.get("perturbo_version") or "").strip()
        if not version:
            raise ValueError("The fit does not record perturbo_version, so it cannot be traced to a release")
        if meta.get("size_factor_mode") != "observed":
            raise ValueError(f"This fit used size_factor_mode={meta.get('size_factor_mode')!r}; the calculator needs "
                             "observed size factors (perturbo --size-factor-mode observed)")
        if "control_fit" not in pt:
            raise ValueError("The fit has no control_fit (baseline) group")
        control = read_elem(pt["control_fit"])
        missing = {"beta_0", "theta"} - set(control)
        if missing:
            raise ValueError("control_fit is missing: " + ", ".join(sorted(missing)))
        beta_0 = np.asarray(control["beta_0"], dtype=float).reshape(-1)
        theta = np.asarray(control["theta"], dtype=float).reshape(-1)
        coef = np.asarray(control["covariate_coef"], dtype=float) if "covariate_coef" in control else None
        size_factors = np.asarray(control["size_factors"], dtype=float).reshape(-1) if "size_factors" in control else None
        covariates = None
        if "cell_covariates" in pt:
            covariates = read_elem(pt["cell_covariates"]).to_numpy(dtype=float)
            if "baseline_cell_indices" in pt:
                covariates = covariates[np.asarray(pt["baseline_cell_indices"][:], dtype=np.int64)]
        setup = meta.get("setup") or {}
        modality = setup.get("rna_modality")
        var = _read_var(handle[f"mod/{modality}/var"]) if modality and f"mod/{modality}/var" in handle else None

    gene_ids = np.asarray(meta.get("gene_names") or [], dtype=object).astype(str)
    if not len(gene_ids) or len({len(gene_ids), len(beta_0), len(theta)}) != 1:
        raise ValueError(f"The fit lists {len(gene_ids)} genes but has {len(beta_0)} beta_0 and {len(theta)} theta values")
    if not np.isfinite(beta_0).all() or not np.isfinite(theta).all() or (theta <= 0).any():
        raise ValueError("control_fit has non-finite beta_0 or non-positive theta values")
    if any(not g or g.lower() == "nan" for g in gene_ids) or len(set(gene_ids)) != len(gene_ids):
        raise ValueError("The fit's gene identifiers must be unique and nonempty")

    symbols, has_symbols = gene_ids.copy(), False
    if var is not None:
        key = setup.get("gene_name_key")
        ids = var[key].astype(str) if key and key in var else pd.Index(var.index.astype(str))
        column = next((c for c in SYMBOL_COLUMNS if c in var.columns and c != key), None)
        if column is not None:
            lookup = dict(zip(ids, var[column].astype(str)))
            symbols = np.array([lookup.get(g) or g for g in gene_ids], dtype=object).astype(str)
            symbols = np.where(np.isin(symbols, ["", "nan", "None"]), gene_ids, symbols)
            has_symbols = True

    population, basis = None, "unavailable: the fit stores no baseline size factors"
    if size_factors is not None and len(size_factors):
        if covariates is not None and coef is not None and covariates.shape != (len(size_factors), coef.shape[0]):
            raise ValueError(f"cell_covariates ({covariates.shape}) do not match the baseline cells and covariate "
                             f"coefficients ({len(size_factors)} cells, {coef.shape[0]} features)")
        population = _population_mean(beta_0, coef, size_factors, covariates if coef is not None and coef.size else None)
        basis = "mean over the baseline cells of exp(beta_0 + size factor + covariates), from the fitted MuData"

    transform = meta.get("covariate_transform_state") or {}
    source = meta.get("source") or {}
    return PerturboBaseline(
        path=path, gene_ids=gene_ids, gene_symbols=np.asarray(symbols).astype(str), has_gene_symbols=has_symbols,
        beta_0=beta_0, theta=theta, perturbo_version=version, version_source=f"uns['{UNS_KEY}']['metadata']",
        input_mode=meta.get("input_mode"), n_fit_cells=int(meta.get("n_baseline_cells") or (len(size_factors) if size_factors is not None else 0)) or None,
        batch_covariate=transform.get("batch_covariate") or setup.get("batch_key"),
        continuous_covariates=tuple(transform.get("continuous_covariates") or setup.get("continuous_covariates_keys") or ()),
        source_file=Path(source["path"]).name if isinstance(source, dict) and source.get("path") else path.name,
        population_mean_umis=population, population_mean_basis=basis,
    )


def read_fitted_effects(path: str | Path, columns: tuple[str, ...] | None = None) -> pd.DataFrame:
    """The fit's element x gene results table (posterior_mean, p_value, q_global, q_element, q_cis when declared)."""
    from anndata.io import read_elem
    with _open(Path(path).expanduser()) as handle:
        if f"uns/{UNS_KEY}/effects" not in handle:
            raise ValueError("The fit has no effects table")
        table = read_elem(handle[f"uns/{UNS_KEY}/effects"])
    return table[list(columns)] if columns else table
