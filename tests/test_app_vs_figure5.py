"""The app's three pages, with the paper's settings, give the same tables as Figure 5 (frozen copies in
tests/data/figure5_frozen; Luca's 16 Dec review: "check the app against frozen tables").

Each page runs in Streamlit's test harness with the paper's example (Gasperini, the default on the screen-design and locus
pages; the gene-set page opens on the genome-wide screen, so Gasperini is chosen there, as a user would; then the defaults:
PPP2R5A enhancer; GATA1 enhancer with CollecTRI GATA1 targets), the report is prepared as a user would ("Prepare a report"), and its tables are
compared with the figure's on their keys: every shared numeric column to 1e-9 (relative), text exactly, same rows.
"""
from __future__ import annotations

import importlib.util
import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT / "tests" / "data" / "figure5_frozen"
_spec = importlib.util.spec_from_file_location("check_figure5_example", ROOT / "scripts/figure5/check_figure5_example.py")
check = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(check)

pytestmark = pytest.mark.skipif(not (ROOT / "artifacts" / "fig6_rc12_pair_power.parquet").is_file(), reason="artifacts missing")


def _frozen(name: str) -> pd.DataFrame:
    return pd.read_csv(FROZEN / name)


def _report(page: str, key: str, design: str = "original", choose_gasperini: bool = False) -> dict[str, pd.DataFrame]:
    """Run a page (screen Gasperini, the given design preset), prepare its report and return its tables by name."""
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file(str(ROOT / "pages" / page), default_timeout=900).run()
    assert not app.exception, app.exception
    screen = next(w for w in app.sidebar.radio if w.label == "Fitted screen")
    if choose_gasperini:
        screen.set_value("Gasperini").run()
        assert not app.exception, app.exception
        screen = next(w for w in app.sidebar.radio if w.label == "Fitted screen")
    assert screen.value == "Gasperini", screen.value
    if design != "original":
        next(w for w in app.sidebar.radio if w.label == "Start from").set_value(design).run()
        assert not app.exception, app.exception
    next(b for b in app.sidebar.button if b.label == "Prepare a report").click().run()
    assert not app.exception, app.exception
    with zipfile.ZipFile(io.BytesIO(app.session_state[f"report_zip_{key}"][1])) as z:
        return {Path(n).stem.split("_", 1)[1]: pd.read_csv(io.BytesIO(z.read(n))) for n in z.namelist() if n.startswith("tables/")}


def _table(tables: dict, start: str) -> pd.DataFrame:
    hits = [v for k, v in tables.items() if k.startswith(start)]
    assert len(hits) == 1, (start, list(tables))
    return hits[0]


def _same(app: pd.DataFrame, fig: pd.DataFrame, keys: list[str] | None, cols: list[str] | None = None) -> None:
    ok, msg = check.compare(app.reset_index(drop=True), fig.reset_index(drop=True), keys, cols)
    assert ok, msg


def test_screen_design_page_equals_figure_5b_d():
    t = {d: _report("analysis3_screen_power.py", "screen_designs", d) for d in ("original", "recommended")}
    o = t["original"]
    _same(_table(o, "every_simulated_design"), _frozen("b_design_grid.csv"), ["cells_level", "depth"])
    _same(_table(o, "average_power_by_expression_quintile"), _frozen("c_expression_quintiles.csv"), ["group"])
    _same(_table(o, "average_power_vs_assumed_effect"), _frozen("d_power_vs_effect_size.csv"), ["design", "effect_percent"])
    planted = _frozen("b_c_d_planted_effects.csv")
    cols = ["pair_power", "population_mean_umis", "baseline_log_mean", "cells_level", "depth", "lfc", "gene_symbol"]
    for design in ("original", "recommended"):
        app = _table(t[design], "every_true_effect_at_the_selected_design")
        _same(app, planted.loc[planted["design"].eq(design)], ["element", "gene_id"], cols)


def test_locus_page_equals_figure_5e_f():
    fig = _frozen("e_f_locus_genes_with_observed.csv")
    for design in ("original", "recommended"):
        app = _table(_report("analysis1_cis_power.py", "cis_power", design), "every_gene_in_the_window")
        app = app.loc[app["power"].notna(), ["gene", "gene_symbol", "distance_bp", "power"]].rename(columns={"power": design})
        _same(app, fig[["gene", "gene_symbol", "distance_bp", design]], ["gene"])     # the same 17 genes with an estimate


def test_gene_set_page_equals_figure_5g_and_i():
    fig_g = _frozen("g_gene_set_genes.csv")
    cols = ["gene_symbol", "reference_expression", "engine_expression", "effect_percent", "lfc", "power", "status", "powered"]
    t = {d: _report("analysis2_target_program.py", "gene_set_power", d, choose_gasperini=True) for d in ("original", "recommended")}
    for design in ("original", "recommended"):
        app = _table(t[design], "every_gene_of_the_set")
        _same(app, fig_g.loc[fig_g["design"].eq(design)], ["gene_id"], cols)
    o = t["original"]
    _same(_table(o, "gene_set_test_two_proportions"), _frozen("i_gene_set_power_simple.csv"), ["design", "share_responding"])
    _same(_table(o, "gene_set_test_power_against"), _frozen("i_gene_set_test_power.csv"),
          ["set", "design", "guide_group", "responding", "lfc"])
    _same(_table(o, "gene_set_test_on_the_real"), _frozen("i_gene_set_test_real_screen.csv"), ["guide_group", "set"])
    _same(_table(o, "gene_set_test_reference_sets"), _frozen("i_gene_set_test_reference_sets.csv"), None)



def test_gene_set_page_shows_no_estimate_for_genes_outside_the_model():
    """HBE1 and HBG2 (GATA1 targets above the gene-set model's expression range on Gasperini) say "No estimate",
    not "Below target" (Luca's 16 Dec review: show missing predictions as "No estimate")."""
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file(str(ROOT / "pages" / "analysis2_target_program.py"), default_timeout=900).run()
    next(w for w in app.sidebar.radio if w.label == "Fitted screen").set_value("Gasperini").run()
    assert not app.exception, app.exception
    table = next(d.value for d in app.dataframe if "Status" in getattr(d.value, "columns", []) and "Gene symbol" in d.value.columns)
    status = table.set_index("Gene symbol")["Status"]
    assert status.loc["HBE1"].startswith("No estimate") and status.loc["HBG2"].startswith("No estimate")
    assert not status.str.startswith("No estimate").drop(["HBE1", "HBG2"]).any()
    assert set(status) <= {"Powered", "Below target", "No estimate (outside the simulated range)"}
