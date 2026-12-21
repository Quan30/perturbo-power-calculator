from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


_REQUIRED_PAIR_COLUMNS = {
    "gRNAgroup.chr",
    "gRNAgroup.start",
    "gRNAgroup.stop",
    "gRNAgroup",
    "general_group",
    "chr.targetgene",
    "start.targetgene",
    "stop.targetgene",
    "ENSG.targetgene",
    "targetgene_short_name",
}
_REQUIRED_DETECTION_COLUMNS = {
    "gene",
    "n_cells_total",
    "n_cells_detected",
    "fraction_cells_detected",
}
_EXCLUDED_DEFAULT_GROUPS = {"NTC", "TSS", "positive_ctrl"}
# Genome build of the coordinates in the Gasperini pair table (GEO GSE120861). Gasperini et al.
# 2019 used hg19; the table's TSS positions match GRCh37 and not GRCh38 (GATA1 chrX:48,644,962;
# MYC chr8:128,747,680; PPP2R5A chr1:212,458,879). Positions are single-base TSS coordinates.
GASPERINI_GENOME_BUILD = "GRCh37"


def _require_columns(frame: pd.DataFrame, required: Iterable[str], label: str) -> None:
    missing = sorted(set(required) - set(frame.columns))
    if missing:
        raise ValueError(f"{label} is missing required columns: {', '.join(missing)}")


EXP_BETA0_BASIS = "exp(beta_0) only (size factors and covariates not included; about 10 % below the screen mean)"


def baseline_arrays(path: str | Path) -> dict:
    """Gene-level baseline arrays from a PerTurbo bundle folder or a baseline ``.npz`` file.

    Returns ``beta_0``, ``theta``, ``gene_ids`` (stable identifiers), ``gene_symbols``
    (display names; the identifiers when no symbols are known), ``population_mean`` (mean
    UMIs/cell at 1x depth, or None when it cannot be computed exactly) and ``expression_basis``
    (how ``population_mean`` was obtained). In a ``.npz``, ``gene_ids`` is optional: without it,
    ``gene_names`` serves as both (Gasperini stores Ensembl IDs there); ``population_mean_umis``
    is optional.
    """
    from utils_analysis.perturbo_bundle import is_perturbo_bundle, read_perturbo_bundle

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Baseline parameters not found: {path}")
    if is_perturbo_bundle(path):
        bundle = read_perturbo_bundle(path)
        return {"beta_0": bundle.beta_0, "theta": bundle.theta,
                "gene_ids": bundle.gene_ids, "gene_symbols": bundle.gene_symbols,
                "population_mean": bundle.population_mean_umis,
                "expression_basis": bundle.population_mean_basis}
    with np.load(path, allow_pickle=False) as params:
        required = {"beta_0", "theta", "gene_names"}
        missing = sorted(required - set(params.files))
        if missing:
            raise ValueError(f"baseline_params.npz is missing keys: {', '.join(missing)}")
        beta_0 = np.asarray(params["beta_0"], dtype=float).reshape(-1)
        theta = np.asarray(params["theta"], dtype=float).reshape(-1)
        gene_names = np.asarray(params["gene_names"], dtype=object).astype(str).reshape(-1)
        if "gene_ids" in params.files:
            gene_ids = np.asarray(params["gene_ids"], dtype=object).astype(str).reshape(-1)
        else:
            gene_ids = gene_names
        population_mean = (np.asarray(params["population_mean_umis"], dtype=float).reshape(-1)
                           if "population_mean_umis" in params.files else None)
    if not (len(gene_ids) == len(gene_names) == len(beta_0) == len(theta)):
        raise ValueError("gene identifiers, beta_0, and theta must have equal lengths")
    if population_mean is not None and len(population_mean) != len(beta_0):
        raise ValueError("population_mean_umis must have one value per gene")
    return {"beta_0": beta_0, "theta": theta, "gene_ids": gene_ids, "gene_symbols": gene_names,
            "population_mean": population_mean,
            "expression_basis": "population_mean_umis stored in the .npz" if population_mean is not None else "unavailable"}


def _expression_columns(arrays: dict) -> dict[str, np.ndarray | str]:
    """``reference_expression`` (mean UMIs/cell at 1x, shown and filtered on) and ``engine_expression``.

    ``engine_expression`` is ``exp(beta_0)``: the power engine was trained on design grids whose
    expression axis is the simulation bundle's ``beta_0`` (``truth.parquet: baseline_log_mean``),
    so the engine is always queried on that axis. ``reference_expression`` is the gene's mean in
    the screen when it is known (audit H3), otherwise ``exp(beta_0)`` with the basis saying so.
    """
    engine = np.exp(arrays["beta_0"])
    population = arrays.get("population_mean")
    if population is None:
        return {"reference_expression": engine, "engine_expression": engine, "expression_basis": EXP_BETA0_BASIS}
    return {"reference_expression": np.asarray(population, dtype=float), "engine_expression": engine,
            "expression_basis": str(arrays.get("expression_basis") or "population mean")}


def expression_basis(path: str | Path) -> str:
    """How the baseline's reference expression was obtained, for the UI and downloads."""
    return str(_expression_columns(baseline_arrays(path))["expression_basis"])


def reference_depth_counts(path: str | Path) -> float:
    """Return the baseline's total expected UMIs per cell over the modelled genes, at 1x depth.

    The sum of every gene's reference expression (its mean UMIs/cell in the screen when known,
    audit H3; ``exp(beta_0)`` otherwise), so a depth multiplier of one is the screen's own depth.
    """
    counts = float(np.sum(_expression_columns(baseline_arrays(path))["reference_expression"]))
    if not np.isfinite(counts) or counts <= 0:
        raise ValueError("Reference counts per cell must be finite and positive")
    return counts


def counts_to_depth_multiplier(counts_per_cell: float, reference_counts: float) -> float:
    """Convert an absolute expected count depth to the model's relative scale."""
    counts = float(counts_per_cell)
    reference = float(reference_counts)
    if not np.isfinite(counts) or not np.isfinite(reference) or counts <= 0 or reference <= 0:
        raise ValueError("Counts per cell and reference counts must be finite and positive")
    return counts / reference


def reference_depth_from_gene_reference(reference: pd.DataFrame) -> float:
    """Reuse a loaded gene reference instead of reopening its baseline archive."""
    if "reference_expression" not in reference.columns:
        raise ValueError("Gene reference is missing reference_expression")
    expression = pd.to_numeric(reference["reference_expression"], errors="coerce")
    counts = float(expression.sum())
    if not np.isfinite(counts) or counts <= 0:
        raise ValueError("Reference counts per cell must be finite and positive")
    return counts


def load_baseline_reference(path: str | Path) -> pd.DataFrame:
    """Per-gene baseline keyed by the stable gene identifier (column ``gene``), for Analysis 1."""
    arrays = baseline_arrays(path)
    return pd.DataFrame(
        {
            "gene": arrays["gene_ids"],
            "beta_0": arrays["beta_0"],
            **_expression_columns(arrays),
            "theta": arrays["theta"],
        }
    )


def load_gene_reference(path: str | Path) -> pd.DataFrame:
    """Load dataset-neutral gene-level baseline parameters.

    Works for a PerTurbo bundle folder (identifiers from ``metadata.json``, symbols from an
    optional ``gene_symbols.csv``) and for a baseline ``.npz``. In a ``.npz``, Replogle baselines
    carry stable Ensembl IDs in ``gene_ids`` and display symbols in ``gene_names``; Gasperini
    baselines only carry ``gene_names``, which are already stable Ensembl IDs.
    """
    arrays = baseline_arrays(path)
    return pd.DataFrame(
        {
            "gene_id": arrays["gene_ids"],
            "gene_symbol": arrays["gene_symbols"],
            "beta_0": arrays["beta_0"],
            **_expression_columns(arrays),
            "theta": arrays["theta"],
        }
    )

def build_gasperini_cis_reference(
    pair_table_path: str | Path,
    baseline_path: str | Path,
    detection_path: str | Path,
) -> pd.DataFrame:
    pair_table_path = Path(pair_table_path)
    detection_path = Path(detection_path)
    if not pair_table_path.exists():
        raise FileNotFoundError(f"Gasperini pair table not found: {pair_table_path}")
    if not detection_path.exists():
        raise FileNotFoundError(f"Gene detection summary not found: {detection_path}")

    pairs = pd.read_csv(pair_table_path, sep="\t", low_memory=False)
    _require_columns(pairs, _REQUIRED_PAIR_COLUMNS, "Gasperini pair table")

    suffix = detection_path.suffix.lower()
    if suffix == ".parquet":
        detection = pd.read_parquet(detection_path)
    elif suffix == ".csv":
        detection = pd.read_csv(detection_path)
    elif suffix in {".tsv", ".txt"}:
        detection = pd.read_csv(detection_path, sep="\t")
    else:
        raise ValueError(f"Unsupported detection-summary format: {detection_path.suffix}")
    _require_columns(detection, _REQUIRED_DETECTION_COLUMNS, "Gene detection summary")

    baseline = load_baseline_reference(baseline_path)
    baseline["in_baseline"] = True

    frame = pairs.rename(
        columns={
            "gRNAgroup": "element",
            "gRNAgroup.chr": "element_chr",
            "chr.targetgene": "gene_chr",
            "ENSG.targetgene": "gene",
            "targetgene_short_name": "gene_symbol",
        }
    ).copy()

    # Match the Gasperini cis-table convention used in the benchmark
    # inspection: distance is measured from element start to target-gene start.
    frame["element_position"] = pd.to_numeric(
        frame["gRNAgroup.start"], errors="coerce"
    )
    frame["element_end"] = pd.to_numeric(frame["gRNAgroup.stop"], errors="coerce")
    frame["gene_position"] = pd.to_numeric(
        frame["start.targetgene"], errors="coerce"
    )
    frame["distance_bp"] = np.where(
        frame["element_chr"].astype(str) == frame["gene_chr"].astype(str),
        np.abs(frame["gene_position"] - frame["element_position"]),
        np.nan,
    )

    keep = [
        "element",
        "general_group",
        "element_chr",
        "element_position",
        "element_end",
        "gene",
        "gene_symbol",
        "gene_chr",
        "gene_position",
        "distance_bp",
    ]
    frame = frame[keep].drop_duplicates(subset=["element", "gene"], keep="first")
    # Keep candidate genes the fitted baseline does not model: they are "absent" (not measured
    # or not modelled in the screen), which Analysis 1 reports separately from filtered and
    # evaluated genes (completion plan C6). Their expression and power stay missing.
    frame = frame.merge(baseline, on="gene", how="left", validate="many_to_one")
    frame["in_baseline"] = frame["in_baseline"].eq(True)
    frame = frame.merge(
        detection[list(_REQUIRED_DETECTION_COLUMNS)],
        on="gene",
        how="left",
        validate="many_to_one",
    )
    return frame.sort_values(["element", "distance_bp", "gene"], kind="stable").reset_index(drop=True)


def available_gasperini_elements(reference: pd.DataFrame) -> list[str]:
    _require_columns(reference, {"element", "general_group"}, "Cis reference table")
    eligible = reference.loc[~reference["general_group"].isin(_EXCLUDED_DEFAULT_GROUPS), "element"]
    return sorted(eligible.dropna().astype(str).unique().tolist())
