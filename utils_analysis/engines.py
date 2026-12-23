"""Resolve the empirical CRT power engine for a dataset family.

An engine is any object with ``.power(baseline_mean, cells_per_arm, lfc, depth_multiplier)``
(broadcasting like :class:`EmpiricalPowerModel`); ``theta`` is not used.
"""
from __future__ import annotations

import os
from pathlib import Path

from .empirical_power import EmpiricalPowerModel
from .figure5_example import load as _load_example
from utils_analysis.settings import env

_ARTIFACTS = Path(__file__).resolve().parent.parent / "artifacts"
ENV_GASPERINI = "EMPIRICAL_PAIRS_GASPERINI"   # PERTURBO_CALC_ (or legacy CORTADO_) + name
ENV_REPLOGLE = "EMPIRICAL_PAIRS_REPLOGLE"
FAMILIES = ("gasperini", "replogle")
SIMULATION_LABELS = {
    "gasperini": "Gasperini all-gene simulations (high MOI, cis)",
    "replogle": "Replogle genome-wide regulon simulations (low MOI, trans)",
}
EFFECT_CHOICES = (10, 20, 25, 35, 50)
DEPTH_CHOICES = (0.5, 1.0, 2.0)
# Default assumed effect, as in Figure 5: a 35 % decrease for cis (enhancer on nearby genes), 20 % for trans (a
# perturbation on a gene set; Luca, 4 Dec 2026). Before: 35 % everywhere (2 Dec), 25 % (Nov).
# The defaults come from the paper's example configuration (configs/figure5.json), shared with the vignettes and figure.
EXAMPLE = _load_example("figure5", verify=False)
DEFAULT_CIS_EFFECT = int(EXAMPLE["cis"]["effect_percent"])
DEFAULT_TRANS_EFFECT = int(EXAMPLE["trans"]["effect_percent"])
DEFAULT_EFFECT_PERCENT = {"gasperini": DEFAULT_CIS_EFFECT, "replogle": 35}


def default_effect_percent(dataset_family: str | None) -> int:
    """Default assumed effect (%) for a dataset name/label/family; Gasperini-like unless Replogle-like."""
    return DEFAULT_EFFECT_PERCENT[normalize_family(dataset_family, "gasperini")]


def normalize_family(name: str | None, fallback: str = "gasperini") -> str:
    """Map a dataset name/label/file name to 'gasperini' or 'replogle'."""
    low = str(name or "").lower()
    if low in {"cis"} or "gasperini" in low:
        return "gasperini"
    if low in {"trans"} or "replogle" in low:
        return "replogle"
    if fallback not in FAMILIES:
        raise ValueError(f"Unknown fallback family {fallback!r}")
    return fallback


ENGINE_TABLES = {"gasperini": "engine_rc12_gasperini_pairs.parquet",   # all-gene simulations (scripts/rc12/build_engine_gasperini.py)
                 "replogle": "engine_rc12_replogle_pairs.parquet"}     # regulon simulations (scripts/rc12/build_engine_tables.py)


def pairs_path(family: str) -> Path:
    """The power model's training table: the bundled rc12 table, or the file named by the setting.

    There is no fallback to older (rc11) tables (Luca's Figure 5 checklist, "Verify inputs"): a missing table is an error.
    """
    fam = normalize_family(family)
    setting = ENV_GASPERINI if fam == "gasperini" else ENV_REPLOGLE
    path = Path(env(setting, _ARTIFACTS / ENGINE_TABLES[fam]))
    if not path.is_file():
        raise FileNotFoundError(f"The {fam} power model's training table is missing: {path}. "
                                f"It is bundled with the calculator as artifacts/{ENGINE_TABLES[fam]}; "
                                f"or set PERTURBO_CALC_{setting} to your own table.")
    return path


def default_engine(dataset_family: str) -> EmpiricalPowerModel:
    """Gasperini-like for 'gasperini'/'cis'; Replogle-like for 'replogle'/'trans'."""
    low = str(dataset_family).lower()
    if not ("gasperini" in low or "replogle" in low or low in {"cis", "trans"}):
        raise ValueError(f"Unknown dataset family {dataset_family!r}; use gasperini/cis or replogle/trans")
    fam = normalize_family(dataset_family)
    return EmpiricalPowerModel.from_parquet(pairs_path(fam), f"{fam}-like")


def resolve_engine(model, dataset_family: str):
    return model if model is not None else default_engine(dataset_family)


def support_description(model) -> str:
    return ("Power is predicted by a model learned from PerTurbo simulations of the reference screen "
            "(details under *How power is computed* at the top of the page).")


def power_definition(dataset_family: str) -> str:
    """One line for download tables: what 'power' means for this family's model."""
    decision = engine_provenance(dataset_family).get("decision") or "a hit in the simulated screen"
    return f"share of simulated screens in which PerTurbo's test called the effect: {decision}"


def engine_provenance(dataset_family: str) -> dict:
    """Which training table the family's power model uses: file, SHA-256, producing PerTurbo version, decision rule."""
    import hashlib
    import json
    path = pairs_path(dataset_family)
    digest = hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None
    info = {"training_table": path.name, "sha256": digest}
    sidecar = path.with_name(path.name.replace("_pairs.parquet", "_provenance.json"))
    if sidecar.is_file():
        meta = json.loads(sidecar.read_text())
        info.update({"perturbo": meta.get("perturbo"), "decision": meta.get("decision"),
                     "holdout": meta.get("holdout")})
    else:
        info.update({"perturbo": "unverified: no provenance record next to the training table"})
    return info
