"""The three vignette scripts (Luca's priority 5) run headless and give the web pages' numbers."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
VIGNETTES = ROOT / "scripts" / "vignettes"


def _run(script, out, *args):
    subprocess.run([sys.executable, str(VIGNETTES / script), "--out", str(out), *args], check=True, capture_output=True, text=True)
    return json.loads((out / "summary.json").read_text())["results"]


def test_a3_matches_the_page(tmp_path):
    res = _run("a3_screen_design.py", tmp_path)
    assert res["true_effects_found"] == pytest.approx(0.5425, abs=5e-4)   # 200 cells/guide at 1x, 500-pair grid (8 Dec)
    best = res["best_design_within_budget"]
    assert best["design"] == "500 cells per guide · 36,400 UMIs per cell" and best["kits"] == 1 and best["flow_cells"] == 1
    assert {"budget_heatmap.html", "design_costs.csv", "power_by_expression_quintile.html"} <= {p.name for p in tmp_path.iterdir()}


def test_a2_gata1(tmp_path):
    res = _run("a2_target_program.py", tmp_path)
    assert res["n_eligible"] >= res["n_powered"] > 0
    assert res["observed_recovery"]["k562_essential"] == "23/67 at 108 cells"
    assert res["regulon_median_power_gwps"]["200"] == pytest.approx(0.94, abs=0.005)   # 35 % overview; JSON keys are strings


def test_a1_ppp2r5a_locus(tmp_path):
    res = _run("a1_enhancer_locus.py", tmp_path)
    # default 35 % at 200 cells per guide: PPP2R5A, the real screen's hit, meets 80 % (power ~0.92); at 100 cells it does not
    assert res["powered_genes"] == ["PPP2R5A", "NENF", "NEK2", "NSL1", "TATDN3", "RCOR3"] and res["observed_hits"] == ["PPP2R5A"]
    few = _run("a1_enhancer_locus.py", tmp_path / "few", "--cells-per-guide", "100")
    assert "PPP2R5A" not in few["powered_genes"]
    assert (tmp_path / "locus_view.html").stat().st_size > 1000


def _record(out):
    return json.loads((out / "summary.json").read_text())


def test_summaries_record_the_actual_fit_and_model(tmp_path):
    _run("a1_enhancer_locus.py", tmp_path / "a1")
    a1 = _record(tmp_path / "a1")["provenance"]
    assert a1["fit"]["fit_perturbo_version"] == "2.0.0rc13" and a1["fit"]["sha256"]
    assert a1["power_model"]["training_table"] == "engine_rc12_gasperini_pairs.parquet" and "39462f9" in a1["power_model"]["perturbo"]
    _run("a2_target_program.py", tmp_path / "a2")
    a2 = _record(tmp_path / "a2")["provenance"]
    assert a2["power_model"]["training_table"] == "engine_rc12_replogle_pairs.parquet" and "rc12" in a2["power_model"]["perturbo"]
    assert (tmp_path / "a2" / "power_vs_depth.html").exists()


def test_a3_vignette_matches_the_page_for_gwps_and_with_a_filter(tmp_path):
    from streamlit.testing.v1 import AppTest
    res = _run("a3_screen_design.py", tmp_path, "--screen", "gwps_trans", "--min-umis", "0.5")
    app = AppTest.from_file(str(ROOT / "pages" / "analysis3_screen_power.py"), default_timeout=120).run()
    next(r for r in app.sidebar.radio if r.label == "Fitted screen").set_value("Replogle").run()
    next(n for n in app.sidebar.number_input if n.label.startswith("Minimum expression")).set_value(0.5).run()
    page = {m.label: m.value for m in app.metric}
    assert page["Average power"] == f"{res['true_effects_found']:.1%}"
    assert page["Effects found in ≥ 80 % of screens"] == f"{res['effects_found_in_at_least_80%_of_screens']:.1%}"
    for name in ("found_reliably_vs_cells.html", "found_reliably_vs_depth.html", "found_reliably_by_expression.html",
                 "pair_power_distribution.html", "budget_heatmap.html"):
        assert (tmp_path / name).exists(), name
    assert _record(tmp_path)["provenance"]["artifacts"]["fig6_rc12_pair_power.parquet"]
