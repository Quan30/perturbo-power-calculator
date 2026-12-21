"""Per-gene cis power for every fitted Gasperini gene (Figure 6d/6e), from the rc12 all-gene simulations.

Written by ``scripts/rc12/export_allgene_artifacts.py`` from ``grids/allgene_power.py`` runs: one
element with two guides, 10,000 controls, every gene at the same lnFC, detected when the CRT p-value
is at or below the real screen's frozen cis cutoff. Pure pandas; no Streamlit.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

FILES = {"genes": "allgene_rc12_gene_power.parquet", "summary": "allgene_rc12_summary.csv",
         "provenance": "allgene_rc12_provenance.json"}


def available(folder: str | Path) -> bool:
    return all((Path(folder) / f).is_file() for f in FILES.values())


def signature(folder: str | Path) -> tuple:
    return tuple((f, (Path(folder) / f).stat().st_mtime_ns) for f in FILES.values() if (Path(folder) / f).is_file())


def load(folder: str | Path) -> dict:
    folder = Path(folder)
    genes = pd.read_parquet(folder / FILES["genes"])
    summary = pd.read_csv(folder / FILES["summary"])
    for frame in (genes, summary):
        frame["cells_level"] = frame["cells_level"].astype(int)
        frame["depth"] = frame["depth"].astype(float)
    return {"genes": genes, "summary": summary, "provenance": json.loads((folder / FILES["provenance"]).read_text())}


def design_points(summary: pd.DataFrame) -> list[tuple[int, float]]:
    """Designs, real depth first, then by cells."""
    return sorted(zip(summary["cells_level"].astype(int), summary["depth"].astype(float)), key=lambda p: (p[1] != 1.0, p[1], p[0]))


def genes_at(genes: pd.DataFrame, cells: int, depth: float) -> pd.DataFrame:
    out = genes.loc[genes["cells_level"].eq(int(cells)) & np.isclose(genes["depth"], float(depth))]
    if out.empty:
        raise ValueError(f"No all-gene simulation at {cells} cells per guide and {depth}x depth")
    return out.reset_index(drop=True)


def cumulative_power(genes: pd.DataFrame) -> pd.DataFrame:
    """Genes ranked by power, highest first: cumulative fraction of genes (x) against power (y) (Figure 6e)."""
    power = np.sort(genes["gene_power"].to_numpy(float))[::-1]
    return pd.DataFrame({"fraction_of_genes": np.arange(1, len(power) + 1) / len(power), "gene_power": power})


def fraction_at_least(genes: pd.DataFrame, target: float) -> float:
    return float((genes["gene_power"] >= target - 1e-12).mean())


def power_by_expression(genes: pd.DataFrame, n_bins: int = 12) -> pd.DataFrame:
    """Binned mean power along log mean expression (the Figure 6d line)."""
    x = np.log10(genes["population_mean_umis"].clip(lower=1e-6))
    bins = pd.qcut(x, q=min(n_bins, x.nunique()), duplicates="drop")
    out = genes.groupby(bins, observed=True).agg(population_mean_umis=("population_mean_umis", "median"),
                                                 pair_power=("gene_power", "mean"), n_genes=("gene_power", "size"))
    return out.reset_index(drop=True)
