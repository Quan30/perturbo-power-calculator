"""The paper's worked example (Figure 5) as one named configuration: configs/<name>.json (Luca's checklist, 9 Dec 2026).

The app's defaults, the vignettes (``--config figure5``) and scripts/figure5/make_figure5.py read the same file and derive
the original and recommended designs with the same functions here, so the three give the same tables. ``load`` checks
that the bundled baseline is the fit named in the configuration (source fitted.h5mu checksum and PerTurbo commit).
Pure functions (no Streamlit).
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from utils_analysis import design as design_model
from utils_analysis import fig6

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"
ARTIFACTS = ROOT / "artifacts"
COVERAGE = ARTIFACTS / "gasperini_element_coverage.csv"
ELEMENT_DEPTHS = (0.5, 1.0, 2.0)          # depths the cis and gene-set power models were simulated at


class ConfigError(ValueError):
    """The configuration does not match the files it names."""


@lru_cache(maxsize=8)
def _read(name: str) -> str:
    path = Path(name) if name.endswith(".json") else CONFIGS / f"{name}.json"
    if not path.is_file():
        raise ConfigError(f"No configuration {path}")
    return path.read_text()


def load(name: str = "figure5", *, verify: bool = True) -> dict:
    """The configuration as a dict (a fresh copy), with ``baseline.abs_path``; ``verify`` checks the baseline's identity."""
    cfg = json.loads(_read(name))
    cfg["baseline"]["abs_path"] = str(ROOT / cfg["baseline"]["path"])
    if verify:
        verify_baseline(cfg)
    return cfg


def verify_baseline(cfg: dict) -> dict:
    """Raise ConfigError unless the bundled baseline records the configured source fit and PerTurbo commit."""
    prov_path = Path(cfg["baseline"]["abs_path"]) / "provenance.json"
    if not prov_path.is_file():
        raise ConfigError(f"Baseline {cfg['baseline']['path']} has no provenance.json")
    prov = json.loads(prov_path.read_text())
    found = {"source_fit_sha256": (prov.get("source") or {}).get("sha256"), "perturbo_commit": prov.get("perturbo_commit")}
    for key, value in found.items():
        if not cfg["baseline"].get(key):                  # nothing to compare against is not a pass
            raise ConfigError(f"The configuration records no {key} for {cfg['baseline']['path']}")
        if value != cfg["baseline"][key]:
            raise ConfigError(f"Baseline {cfg['baseline']['path']}: {key} is {value}, the configuration expects "
                              f"{cfg['baseline'][key]}")
    return found


def provenance(cfg: dict) -> dict:
    """What a run used: configuration name, its checksum, the baseline and its recorded source fit."""
    import hashlib
    return {"config": cfg["name"], "config_sha256": hashlib.sha256(_read(cfg["name"]).encode()).hexdigest(),
            "baseline": cfg["baseline"]["path"], "source_fit_sha256": cfg["baseline"]["source_fit_sha256"],
            "perturbo_commit": cfg["baseline"]["perturbo_commit"]}


# ---- designs --------------------------------------------------------------------------------------------------------
def screen_designs(cfg: dict, data: dict, screen: str | None = None, budget: float | None = None) -> dict:
    """Row 1: the recommended design within the budget and the original (real coverage; its nearest grid design).

    ``screen``/``budget`` override the configuration (the genome-wide supplement: its own screen and the page's starting
    budget when ``budget`` is None); for the configured screen the budget is the configured one."""
    sd = cfg["screen_design"]
    own = screen is None or screen == sd["screen"]
    screen = sd["screen"] if screen is None else screen
    if own:
        budget = float(sd["budget_usd"]) if budget is None else float(budget)
        grid_lfc = (data["provenance"]["grids"][screen].get("spec") or {}).get("lfc")
        if grid_lfc is not None and not np.isclose(np.log(1 - sd["effect_percent"] / 100), grid_lfc, atol=1e-6):
            raise ConfigError(f"screen_design.effect_percent {sd['effect_percent']} is not the simulated effect (lnFC {grid_lfc})")
    ref = fig6.reference_screen(data["provenance"], screen)
    rec = design_model.recommend(data, screen, budget=budget)
    original_cells = design_model.real_coverage(ref)
    levels = design_model.design_grid(data, screen)["cells_level"].unique()
    return {"screen": screen, "recommended": rec, "original_cells": original_cells,
            "original_grid": (design_model.snap_cells(original_cells, levels), 1.0)}


def _element_designs(element_cells: float, screen: dict, engine) -> dict:
    """Original = the element's own coverage at 1x; recommended = the screen-wide change applied to it (the app's
    element_designs), clipped to the power model's simulated cells and snapped to its simulated depths."""
    rec = screen["recommended"]
    lo, hi = engine.support["cells"]
    both = design_model.element_designs(element_cells, screen["original_cells"], rec)
    return {"original": (int(np.clip(both["original"]["cells"], lo, hi)), 1.0),
            "recommended": (int(np.clip(both["recommended"]["cells"], lo, hi)), design_model.snap_depth(rec["depth"], ELEMENT_DEPTHS))}


def element_coverage(elements) -> float:
    """Mean cells per guide of one element or several guide groups in the real Gasperini screen."""
    cov = pd.read_csv(COVERAGE).set_index("element")
    return float(cov.loc[list(elements), "cells_per_guide_mean"].mean())


def cis_designs(cfg: dict, screen: dict, engine) -> dict:
    return _element_designs(element_coverage([cfg["cis"]["element"]]), screen, engine)


def trans_designs(cfg: dict, screen: dict, engine) -> dict:
    return _element_designs(element_coverage(cfg["trans"]["guide_groups"]), screen, engine)


def all_designs(cfg: dict, data: dict | None = None) -> dict:
    """The designs of all three rows: {"screen": ..., "cis": {name: (cells, depth)}, "trans": {...}}."""
    from utils_analysis.engines import default_engine
    data = data if data is not None else fig6.load(ARTIFACTS)
    screen = screen_designs(cfg, data)
    return {"screen": screen, "cis": cis_designs(cfg, screen, default_engine("gasperini")),
            "trans": trans_designs(cfg, screen, default_engine(cfg["trans"]["power_model"]))}


# ---- tables shared by the figure and the vignettes ---------------------------------------------------------------
def locus_table(results: dict[str, pd.DataFrame], observed: pd.DataFrame | None = None) -> pd.DataFrame:
    """Genes with an estimate, nearest first: fitted baseline mean UMIs per cell and power at each design (Figure 5f)."""
    o = results["original"].set_index("gene")
    t = o[["gene_symbol", "distance_bp", "status", "reference_expression"]].copy()
    t = t.rename(columns={"reference_expression": "mean_umis_per_cell"})   # the fit's mean UMIs per cell at 1x (not exp(beta_0))
    for name, r in results.items():
        t[name] = r.set_index("gene")["power"]
    if observed is not None:
        obs = observed.set_index(observed["gene"].astype(str))
        t["observed_q"] = t.index.astype(str).map(obs["q_value"])
    t = t.loc[t["status"].isin(["below_target", "powered"])].sort_values("distance_bp")
    return t.reset_index()


def target_eligibility(match, result: pd.DataFrame, floor: float) -> pd.DataFrame:
    """Every annotated target of a gene set with the reason it is or is not evaluated (Figure 5g; Luca's item 7): not in
    the fit, ambiguous gene symbol, below ``floor`` mean UMIs per cell, outside the model's simulated range (at the
    evaluated design), or eligible. ``match``: match_target_genes(); ``result``: evaluate_target_program() at one design."""
    expr = pd.to_numeric(match.matched["reference_expression"], errors="coerce")
    status = result.set_index("gene_id")["status"]
    return pd.concat([
        pd.DataFrame({"gene_symbol": list(match.unmatched), "gene_id": None, "reference_expression": np.nan,
                      "reason": "not in the fit"}),
        pd.DataFrame({"gene_symbol": list(match.ambiguous), "gene_id": None, "reference_expression": np.nan,
                      "reason": "ambiguous gene symbol"}),
        match.matched[["gene_symbol", "gene_id"]].assign(reference_expression=expr.to_numpy(), reason=np.where(
            expr < floor, f"below {floor:g} UMIs per cell",
            match.matched["gene_id"].map(status).map({"outside_simulated_range": "outside the model's simulated range"})
            .fillna("eligible")))], ignore_index=True)


ELIGIBILITY_REASONS = ("not in the fit", "ambiguous gene symbol", "below {floor:g} UMIs per cell",
                       "outside the model's simulated range", "eligible")


def eligibility_summary(table: pd.DataFrame, by: list[str], floor: float) -> pd.DataFrame:
    """Counts per reason (every reason as a column, zeros kept) and the number of annotated targets, per ``by`` group."""
    reasons = [r.format(floor=floor) for r in ELIGIBILITY_REASONS]
    counts = table.groupby(by + ["reason"]).size().unstack("reason").reindex(columns=reasons).fillna(0).astype(int)
    counts.insert(0, "annotated", counts.sum(axis=1))
    return counts.reset_index()


def set_test_lfcs(cfg: dict) -> np.ndarray:
    """Figure 5i's x axis: lnFC of every target (rounded as the figure draws them)."""
    t = cfg["trans"]["set_test"]
    return np.round(np.arange(t["lfc_from"], t["lfc_to"], t["lfc_step"]), 3)


def set_test(cfg: dict, effects: pd.DataFrame, match, designs: dict, engine, programs: pd.DataFrame,
             gene_reference: pd.DataFrame) -> dict:
    """Figure 5i: the matched-set test (utils_analysis.gene_set_test.matched_set_test; Jiaqi, 10 Dec 2026) for the
    configured TF and guide groups, at the original design only (the reference exists only on real calls), for every
    configured share of responding targets; the app's gene-set page calls the same function."""
    from utils_analysis import gene_set_test as gst
    t, st = cfg["trans"], cfg["trans"]["set_test"]
    return gst.matched_set_test(
        effects, t["tf"], match.matched, programs, gene_reference, t["guide_groups"], designs["original"], engine,
        floor=float(t["min_expression"]), lfcs=set_test_lfcs(cfg), shares=st["responding"], n_sim=int(st["n_sim"]),
        seed=int(st["seed"]), target_power=float(cfg["target_power"]), n_matched=int(st.get("n_matched", gst.N_MATCHED)),
        min_set=int(st.get("min_set", 10)), negative_set=t["negative_control_tf"])


def simple_set_test(cfg: dict, match, designs: dict, engine, gene_reference: pd.DataFrame,
                    background_fraction: float | None = None, effect_percent: float | None = None) -> pd.DataFrame:
    """Figure 5i and the app (Matthias, 18 Dec): power of the two-proportion gene-set test (gene_set_test.simple_set_curve)
    at each design, from the targets' per-gene powers at the assumed effect; background = every other gene in the fit."""
    from utils_analysis.analysis2 import evaluate_target_program
    from utils_analysis import gene_set_test as gst
    t, ss = cfg["trans"], cfg["trans"]["set_test_simple"]
    eff = float(t["effect_percent"] if effect_percent is None else effect_percent)
    powers = {name: evaluate_target_program(match.matched, effect_percent=eff, cells_per_guide=cells, depth_multiplier=depth,
                                            target_power=float(cfg["target_power"]), min_reference_expression=float(t["min_expression"]),
                                            direction="decrease", model=engine)["power"].dropna().to_numpy(float)
              for name, (cells, depth) in designs.items()}
    shares = np.round(np.arange(float(ss["share_from"]), float(ss["share_to"]) + 1e-9, float(ss["share_step"])), 4)
    bf = float(ss["background_fraction"] if background_fraction is None else background_fraction)
    return gst.simple_set_curve(powers, bf, len(gene_reference) - len(match.matched), float(ss["alpha"]), shares)


def set_test_sensitivity(cfg: dict, effects: pd.DataFrame, match, designs: dict, engine, programs: pd.DataFrame,
                         gene_reference: pd.DataFrame) -> dict:
    """Figure 5i sensitivity (Luca, 16 Dec: "retain 67 as a sensitivity analysis"): the same real-screen test with every
    target in the fit at >= the expression floor (adds the targets outside the gene-set model's range, HBE1 and HBG2 for
    GATA1). No power curves: those targets have no model power."""
    from utils_analysis import gene_set_test as gst
    t, st = cfg["trans"], cfg["trans"]["set_test"]
    return gst.matched_set_test(
        effects, t["tf"], match.matched, programs, gene_reference, t["guide_groups"], designs["original"], engine,
        floor=float(t["min_expression"]), lfcs=set_test_lfcs(cfg), shares=st["responding"], n_sim=int(st["n_sim"]),
        seed=int(st["seed"]), target_power=float(cfg["target_power"]), n_matched=int(st.get("n_matched", gst.N_MATCHED)),
        min_set=int(st.get("min_set", 10)), negative_set=t["negative_control_tf"], set_scope="expressed", curves=False)


def observed_set_calls(effects: pd.DataFrame, guide_groups, eligible: set[str], q: float) -> pd.DataFrame:
    """Targets called in the real screen by each guide group (Figure 5h), among the eligible targets."""
    cov = pd.read_csv(COVERAGE).set_index("element")
    rows = []
    for element in guide_groups:
        e = effects.loc[effects["element"].eq(element) & effects["gene"].astype(str).isin(eligible)]
        rows.append({"element": element, "n_tested": int(len(e)), "n_called": int((e["q_global"] < q).sum()),
                     "n_eligible": len(eligible), "cells": int(cov.loc[element, "cells_any_guide"]),
                     "cells_per_guide": float(cov.loc[element, "cells_per_guide_mean"])})
    return pd.DataFrame(rows)
