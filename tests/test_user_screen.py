"""Analysis 3 on a user's own screen: output of scripts/simulate_screen.py (Luca's end-to-end example).

The fixture is a real, tiny run: the PerTurbo tutorial fit (tests/data/rc13_tutorial_gasperini_fitted.h5mu) simulated
at 50 and 200 cells per guide (1x) and 200 at 2x, 2 replicates, 30 planted cis effects of 35%, PerTurbo rc13 39462f9.
"""
import json
import subprocess
import sys
from pathlib import Path

import pytest

from utils_analysis import fig6

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "data" / "user_screen_calculator"


def test_load_user_folder():
    assert fig6.user_available(FIXTURE) and not fig6.user_available(ROOT / "tests")
    data = fig6.load_user(FIXTURE)
    grid = data["grid"]
    assert set(grid["screen"]) == {fig6.USER_SCREEN} and len(grid) == 3
    assert grid.set_index(["cells_level", "depth"])["planted_recovery_mean"].to_dict() == pytest.approx(
        {(50, 1.0): 0.1833, (200, 1.0): 0.5, (200, 2.0): 0.65}, abs=1e-3)
    assert grid["null_element_fpr_p05"].between(0.04, 0.06).all()          # calibrated decoys
    ref = fig6.reference_screen(data["provenance"], fig6.USER_SCREEN)
    assert ref["mean_umis_per_cell"] > 0 and ref["n_units"] > 0
    rec = fig6.recovery_by_design(fig6.eligible_pairs(data["pairs"], fig6.USER_SCREEN, 0.0))
    assert rec[(200, 1.0)] == pytest.approx(0.5, abs=1e-6)                   # pairs reproduce the grid


def test_a3_page_on_your_own_screen():
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file(str(ROOT / "pages" / "analysis3_screen_power.py"), default_timeout=120).run()
    next(r for r in app.sidebar.radio if r.label == "Fitted screen").set_value("Custom").run()
    assert not app.exception and any("calculator/ folder" in i.value for i in app.info)
    next(t for t in app.text_input if t.label.startswith("Folder written by")).set_value(str(FIXTURE)).run()
    assert not app.exception
    support = " ".join(c.value for c in app.caption)
    assert "high-MOI (cis)" in support and "3 designs" in support and "these designs only" in support
    next(r for r in app.sidebar.radio if r.label == "Start from").set_value("manual").run()
    next(s for s in app.sidebar.selectbox if s.label.startswith("Cells per")).set_value(200).run()
    next(s for s in app.sidebar.selectbox if s.label == "Sequencing depth").set_value(1.0).run()
    assert not app.exception
    assert any(m.label == "Average power" and m.value == "50.0%" for m in app.metric)
    next(s for s in app.sidebar.selectbox if s.label == "Sequencing depth").set_value(2.0).run()
    assert not app.exception
    assert any(m.label == "Average power" and m.value == "65.0%" for m in app.metric)


def test_a3_vignette_on_your_own_screen(tmp_path):
    subprocess.run([sys.executable, str(ROOT / "scripts" / "vignettes" / "a3_screen_design.py"), "--out", str(tmp_path),
                    "--simulation", str(FIXTURE)], check=True, capture_output=True, text=True)
    record = json.loads((tmp_path / "summary.json").read_text())
    assert record["results"]["true_effects_found"] == pytest.approx(0.5)
    assert record["results"]["denominator"].startswith("30 of 30")
    assert set(record["provenance"]["artifacts"]) == {"screen_grid_summary.csv", "screen_pair_power.parquet"}
    assert (tmp_path / "budget_heatmap.html").exists()


def _simulate_screen():
    import importlib.util
    spec = importlib.util.spec_from_file_location("simulate_screen", ROOT / "scripts" / "simulate_screen.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_sampled_and_full_design_grids():
    ss = _simulate_screen()
    sampled = ss.design_list([500, 50, 200, 100], [0.5, 1.0, 2.0], full=False)
    assert [(g["cells"], g["depth"]) for g in sampled] == [(50, 1.0), (100, 1.0), (200, 1.0), (500, 1.0), (200, 0.5), (200, 2.0)]
    full = ss.design_list([50, 100, 200, 500], [0.5, 2.0], full=True)            # 1x is always included
    assert len(full) == 12 and {(g["cells"], g["depth"]) for g in full} == {(c, d) for c in (50, 100, 200, 500) for d in (0.5, 1.0, 2.0)}


def test_low_moi_fits_are_refused_with_a_reason():
    ss = _simulate_screen()
    ss.check_supported({"input_mode": "high_moi"})
    with pytest.raises(SystemExit, match="high-MOI .* this fit is 'low_moi'.*not supported as a user workflow yet"):
        ss.check_supported({"input_mode": "low_moi"})
    with pytest.raises(SystemExit, match="'unknown'"):
        ss.check_supported({})


def test_user_designs_are_listed_with_their_kind():
    designs, kind = fig6.user_designs(fig6.load_user(FIXTURE)["provenance"])
    assert designs == [(50, 1.0), (200, 1.0), (200, 2.0)] and kind == "sampled"
    full = {"grids": {fig6.USER_SCREEN: {"spec": {"grid": [{"cells": c, "depth": d} for c in (50, 200) for d in (1.0, 2.0)]}}}}
    assert fig6.user_designs(full)[1] == "full"
