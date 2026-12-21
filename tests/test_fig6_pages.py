"""Figure 6 (rc12) tables and the page sections built on them (A3 grids, A1 locus/Fig 6d, A2 regulon heatmap)."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from services import charts
from utils_analysis import fig6

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"
pytestmark = pytest.mark.skipif(not fig6.available(ART), reason="Figure 6 artifacts not exported")


@pytest.fixture(scope="module")
def data():
    return fig6.load(ART)


def test_grids_match_the_matched_design(data):
    grid, pairs = data["grid"], data["pairs"]
    assert set(grid["screen"]) == set(fig6.SCREENS)
    # Gasperini (8 Dec): the 500-pair grid, 6 cell levels x 7 depths (0.275x-5.5x = 5K-100K UMIs per cell);
    # GWPS: 6 cell levels x 5 depths + 2,000 at 1x only
    layout = {"gasperini_cis": (42, [0.275, 0.5, 1.0, 2.0, 3.0, 4.0, 5.5], [25, 50, 100, 200, 500, 1000]),
              "gwps_trans": (31, [0.5, 1.0, 2.0, 3.0, 4.0], [25, 50, 100, 200, 500, 1000, 2000])}
    for screen in fig6.SCREENS:
        g = grid.loc[grid["screen"].eq(screen)]
        n_points, depths, cells_1x = layout[screen]
        assert len(g) == n_points and set(g["replicates"]) == {20} and g["bh_denominator"].nunique() == 1
        assert sorted(g["depth"].unique()) == depths
        assert fig6.grid_points(grid, screen)[0] == (25, 1.0)
        curve = fig6.cells_curve(grid, screen)
        assert curve["cells_level"].tolist() == cells_1x
        assert curve["planted_recovery_mean"].is_monotonic_increasing
        assert (curve["lo"] <= curve["planted_recovery_mean"]).all() and (curve["hi"] >= curve["planted_recovery_mean"]).all()
        for cells in (25, 50, 100, 200, 500, 1000):
            d = fig6.depth_curve(grid, screen, cells)
            assert d["depth"].tolist() == depths and d["planted_recovery_mean"].is_monotonic_increasing
        for depth in (0.5, 2.0, 3.0, 4.0):
            assert fig6.cells_curve(grid, screen, depth)["planted_recovery_mean"].is_monotonic_increasing
        assert g["null_element_fpr_p05"].between(0.03, 0.07).all()  # calibrated nulls
        p = pairs.loc[pairs["screen"].eq(screen)]
        assert np.allclose(p["lfc"], np.log(0.65)) and p["baseline_theta"].gt(0).all()
        # per-pair power averages back to the recovery in grid_summary
        mean_power = p.groupby(["cells_level", "depth"])["pair_power"].mean()
        for _, row in g.iterrows():
            assert mean_power[(row["cells_level"], row["depth"])] == pytest.approx(row["planted_recovery_mean"], abs=1e-9)


def test_fraction_powered_at_80_matches_summary(data):
    for screen in fig6.SCREENS:
        fp = fig6.fraction_powered(data["pairs"], screen, 0.8, depth=1.0)
        ref = data["grid"].loc[data["grid"]["screen"].eq(screen) & data["grid"]["depth"].eq(1.0)].set_index("cells_level")
        assert np.allclose(fp.set_index("cells_level")["fraction_powered"], ref.loc[fp["cells_level"], "fraction_pairs_ge_target"], atol=1e-9)


def test_regulon_tables(data):
    table = fig6.regulon_table(data["regulon"], "gwps", "median_power")
    assert len(table) == 89 and "GATA1" in table.index and list(table.columns) == [50, 100, 200, 400, 800, 1600]
    assert table[200].is_monotonic_decreasing
    assert fig6.regulon_table(data["regulon"], "k562_essential", "fraction_at_80pct").shape[0] == 88
    gata = fig6.regulon_targets(data["regulon_pairs"], "gwps", "GATA1")
    assert len(gata) == int(table.attrs["n_targets"]["GATA1"])
    assert gata.median()[200] == pytest.approx(table.loc["GATA1", 200])
    diff = fig6.regulon_comparison(data["regulon"])
    assert diff["regulon"].nunique() == 88 and diff["difference"].mean() < 0


def test_chart_builders(data):
    grid, pairs = data["grid"], data["pairs"]
    fig = charts.band_curves_chart([{"name": "x", "frame": fig6.cells_curve(grid, "gwps_trans"), "color": "#009E73"}],
                                   "cells_level", "Cells", y_col="planted_recovery_mean", ylabel="Recovered", unit="cells",
                                   current_x=200)
    assert any(t.fill == "toself" for t in fig.data)
    at = fig6.pairs_at(pairs, "gasperini_cis", 500, 1.0)
    assert len(at) == 500                                    # the 500-pair grid (8 Dec)
    charts.expression_theta_chart(at, fig6.power_by_expression(at), target_power=0.8)
    table = fig6.regulon_table(data["regulon"], "gwps")
    heat = charts.regulon_heatmap_chart(table, metric_label="median", highlight="GATA1", n_targets=table.attrs["n_targets"])
    assert heat.layout.shapes  # highlight box
    result = pd.DataFrame({"gene": ["a", "b", "c"], "gene_symbol": ["A", "B", "C"], "gene_position": [1e6, 1.2e6, 1.4e6],
                           "element_position": [1.1e6] * 3, "power": [0.9, 0.2, np.nan],
                           "status": ["powered", "below_target", "absent"], "reference_expression": [2.0, 0.3, np.nan]})
    observed = pd.DataFrame({"gene": ["a"], "effect_log2fc": [-0.6], "significant": [True]})
    track = charts.locus_track_chart(result, target_power=0.8, element_label="e1", observed=observed)
    names = [t.name for t in track.data]
    assert "significant in the real screen" in names and "measured effect (colour)" in names
    assert "not tested in the real screen" in names and any("no estimate" in str(n) for n in names)
    plain = charts.locus_track_chart(result, target_power=0.8, element_label="e1", observed=None)
    assert "predicted power (square area)" in [t.name for t in plain.data]


def test_reference_screens_give_absolute_depth(data):
    gas = fig6.reference_screen(data["provenance"], "gasperini_cis")
    gwps = fig6.reference_screen(data["provenance"], "gwps_trans")
    assert gas["n_cells"] == 207_324 and gas["n_units"] == 13_189 and round(gas["mean_umis_per_cell"]) == 18_181
    assert gwps["n_cells"] == 1_989_578 and gwps["units_per_cell_mean"] == 1.0 and round(gwps["mean_umis_per_cell"]) == 11_878
    assert fig6.design_label(200, fig6.umis_per_cell(data["provenance"], "gasperini_cis", 2.0), "cells per guide") == \
        "200 cells per guide · 36,400 UMIs per cell"


def test_cost_model_matches_the_grid_search_formula():
    from utils_analysis import cost
    p = cost.CostParameters()
    n_cells = cost.total_cells(200, 13_189, 30.115)
    out = cost.experiment_cost(n_cells, 18_181, p)
    # 87,592 cells: 1 GEM-X kit (16 x 20,000 cells, $27,575.58); 45,453 reads/cell -> 3.98e9 reads -> 1 25B flow cell ($20,000)
    assert out["kits"] == 1 and out["library_cost"] == pytest.approx(27_575.58)
    assert out["flow_cells"] == 1 and out["cost"] == pytest.approx(27_575.58 + 20_000)
    assert cost.nice_budget(47_575.58) == 50_000 and cost.nice_budget(342_123) == 350_000   # next $10,000
    designs = pd.DataFrame({"cells_level": [100, 200, 500, 2000], "umis_per_cell": [18_200] * 4,
                            "planted_recovery_mean": [0.3, 0.5, 0.7, 0.9]})
    costed = cost.design_costs(designs, n_units=13_189, units_per_cell=30.115, params=p)
    assert costed["cost"].is_monotonic_increasing and costed["cost"].iloc[0] == costed["cost"].iloc[2]  # whole kits/flow cells
    assert cost.best_under_budget(costed, 48_000)["cells_level"] == 500 and cost.best_under_budget(costed, 100) is None
    line = cost.budget_line(float(costed.loc[1, "cost"]), np.array([18_200.0]), n_units=13_189, units_per_cell=30.115, params=p)
    assert line[0] > 200  # without the ceilings the same money stretches further than the 200-cell design


def test_a3_page_runs_on_both_screens():
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file(str(ROOT / "pages" / "analysis3_screen_power.py"), default_timeout=120).run()
    assert not app.exception
    # opens on the original design: the real screen (~473 cells per guide, 1x) at the nearest simulated design
    data = fig6.load(ART)
    expected = fig6.recovery_by_design(fig6.eligible_pairs(data["pairs"], "gasperini_cis", 0.0))[(500, 1.0)]
    assert any(m.label == "Average power" and m.value == f"{expected:.1%}" for m in app.metric)
    assert next(r for r in app.sidebar.radio if r.label == "Start from").value == "original"
    assert any(m.value.startswith("**500 cells per guide · 18,181 UMIs per cell** (the real screen)") for m in app.sidebar.markdown)
    # $50,000 buys 1 kit + 1 flow cell: up to 500 cells/guide at 2x depth (36,400 UMIs per cell) fits
    assert any(s.value.startswith("**Recommended design within \\$50,000: 500 cells per guide at 36,400 UMIs per cell") for s in app.success)
    next(r for r in app.sidebar.radio if r.label == "Start from").set_value("manual").run()
    assert next(s for s in app.sidebar.selectbox if s.label == "Cells per guide").value == 500     # starts from the preset
    assert 2000 not in next(s for s in app.sidebar.selectbox if s.label == "Cells per guide").options   # left out (2 Dec)
    next(r for r in app.sidebar.radio if r.label == "Fitted screen").set_value("Replogle").run()
    assert not app.exception
    next(s for s in app.sidebar.selectbox if s.label == "Sequencing depth").set_value(2.0).run()
    assert not app.exception
    assert any(h.value == "2 · Selected design: 200 cells per target · 23,800 UMIs per cell" for h in app.header)


def test_a2_shows_regulon_overview_with_gwps_default():
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file(str(ROOT / "pages" / "analysis2_target_program.py"), default_timeout=300).run()
    assert not app.exception
    assert any(h.value == "Regulon overview" for h in app.header)
    assert not any(r.label == "Screen" for r in app.radio)       # the screen follows the sidebar Dataset (genome-wide)
    assert next(r for r in app.radio if r.label == "Tile").value == "mean_power"          # as in the paper's Figure 6h
    next(r for r in app.radio if r.label == "Tile").set_value("median_power").run()
    assert not app.exception
    assert any("89 regulons" in c.value for c in app.caption) and any("drop by 35 %" in c.value for c in app.caption)
    next(r for r in app.sidebar.radio if r.label == "Fitted screen").set_value("Replogle K562 essential").run()
    assert not app.exception and any("88 regulons" in c.value for c in app.caption)


def test_a1_shows_locus_view():
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file(str(ROOT / "pages" / "analysis1_cis_power.py"), default_timeout=300).run()
    assert not app.exception
    assert any("the perturbed element" in m.value for m in app.markdown)           # legend row of the browser view
    assert any(e.label.startswith("Why some genes are hard to detect") for e in app.expander)
    assert any("in the real Gasperini screen" in c.value or "No measured results" in c.value for c in app.caption)
    assert any("Reference data:" in c.value for c in app.caption)


def test_expression_quartiles_as_in_figure_6f(data):
    for screen in fig6.SCREENS:
        curves, edges = fig6.quartile_curves(data["pairs"], screen)
        assert sorted(curves) == ["Q1", "Q2", "Q3", "Q4"] and len(edges) == 5 and edges == sorted(edges)
        sizes = [int(c["n_pairs"].iloc[0]) for c in curves.values()]
        n_planted = data["pairs"].loc[data["pairs"]["screen"].eq(screen)].drop_duplicates(["element", "gene_id"]).shape[0]
        assert sum(sizes) == n_planted and max(sizes) - min(sizes) <= max(1, 0.01 * n_planted)  # ~equal (ties in GWPS)
        assert (curves["Q4"]["recovery"].to_numpy() >= curves["Q1"]["recovery"].to_numpy()).all()


def test_observed_gata1_recovery_matches_figure_6i(data):
    obs = fig6.observed_recovery(data["regulon_observed"], "GATA1").set_index("screen")
    assert (obs.loc["k562_essential", ["n_called", "n_eligible", "cells"]].tolist() == [23, 67, 108])
    assert (obs.loc["gwps", ["n_called", "n_eligible", "cells"]].tolist() == [6, 68, 46])


def test_a2_shows_observed_recovery_for_the_selected_tf():
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file(str(ROOT / "pages" / "analysis2_target_program.py"), default_timeout=300).run()
    assert not app.exception
    values = {m.label: m.value for m in app.metric}
    assert values.get(fig6.REGULON_SCREENS["k562_essential"]) == "23 / 67" and values.get(fig6.REGULON_SCREENS["gwps"]) == "6 / 68"


def test_figure_6h_effect_size_table(data):
    table = fig6.effect_size_table(data["regulon_effects"], "gwps", "GATA1")
    assert list(table.columns) == [50, 100, 200, 400, 800] and len(table) == 9          # 8 effects + the 35 % decrease
    assert table.loc["lnFC -0.43 (35 % decrease)", 200] == pytest.approx(0.94, abs=0.005)
    assert table.index[0].startswith("lnFC +1.00") and table.index[-1].startswith("lnFC -1.00")
    assert table.loc["lnFC -0.25 (22 % decrease)", 200] == pytest.approx(0.59)
    assert (table.diff(axis=1).iloc[:, 1:] >= -1e-9).all().all()     # power rises with cells for every effect
    assert fig6.effect_size_table(data["regulon_effects"], "gwps", "GATA1", depth=2.0).shape == (3, 5)   # -0.25, -0.43, -0.5
    assert fig6.effect_size_table(data["regulon_effects"], "gwps", "NOT_A_TF").empty


def test_a2_engine_is_rc12_and_validated():
    prov = __import__("json").loads((ART / "engine_rc12_replogle_provenance.json").read_text())
    # trained on lnFC -1 ... +1 plus the 35 % decrease of Figure 6 (lnFC -0.4308, 2 Dec)
    assert prov["lfc"] == [-1.0, -0.5, -0.4308, -0.25, -0.1, 0.1, 0.25, 0.5, 1.0] and prov["depth"] == [0.5, 1.0, 2.0]
    assert prov["holdout"]["design_max_abs_error"] < 0.05 and prov["holdout"]["n_outside_support"] == 0


def test_a2_page_shows_figure_6h_for_the_selected_tf():
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file(str(ROOT / "pages" / "analysis2_target_program.py"), default_timeout=300).run()
    assert not app.exception
    assert any(m.value.startswith("**GATA1: how strong must the effect be?**") for m in app.markdown)
    assert any("Figure 5 supplement (panel d), for any transcription factor" in c.value for c in app.caption)


def test_expression_filter_and_per_pair_views(data):
    pairs = data["pairs"]
    everything = fig6.eligible_pairs(pairs, "gasperini_cis", 0.0)
    rec = fig6.recovery_by_design(everything)
    grid = data["grid"].loc[data["grid"]["screen"].eq("gasperini_cis")].set_index(["cells_level", "depth"])
    assert np.allclose(rec.reindex(grid.index), grid["planted_recovery_mean"], atol=1e-9)   # unfiltered = grid summary
    kept = fig6.eligible_pairs(pairs, "gasperini_cis", 0.1)
    assert 0 < kept.drop_duplicates(["element", "gene_id"]).shape[0] < 500
    assert fig6.recovery_by_design(kept)[(200, 1.0)] > rec[(200, 1.0)]                   # dropping low expression raises power
    bins = fig6.powered_by_expression(fig6.pairs_at(everything, "gasperini_cis", 200, 1.0), 0.8)
    assert len(bins) == 5 and bins["n_pairs"].sum() == 500 and bins["fraction_powered"].iloc[-1] > bins["fraction_powered"].iloc[0]


def test_effect_size_points_follow_the_expression_filter(data):
    """Figure 5d / app: the circles average the same true effects as the model curve (Luca's 16 Dec review)."""
    anchors, per_pair = data["effect_anchors"], data["effect_anchor_pairs"]
    assert len(per_pair) and set(per_pair["effect_percent"]) == {10.0, 20.0, 35.0, 50.0}
    everything = fig6.eligible_pairs(data["pairs"], "gasperini_cis", 0.0)
    kept = fig6.eligible_pairs(data["pairs"], "gasperini_cis", 0.1)
    for cells, depth in ((500, 1.0), (500, 2.0)):
        plain = fig6.effect_anchor_points(anchors, "gasperini_cis", cells, depth)
        assert [e for e, _ in plain] == [10.0, 20.0, 35.0, 50.0]
        # every true effect kept = the run summaries (the points drawn in Figure 5d)
        all_kept = fig6.effect_anchor_points(anchors, "gasperini_cis", cells, depth, anchor_pairs=per_pair,
                                             keep=fig6.pairs_at(everything, "gasperini_cis", cells, depth))
        assert np.allclose([v for _, v in all_kept], [v for _, v in plain], atol=1e-9)
        # filtered: the 35 % point equals the filtered grid tile, and every point rises (low-expression effects dropped)
        here = fig6.pairs_at(kept, "gasperini_cis", cells, depth)
        assert 0 < len(here) < 500
        filt = dict(fig6.effect_anchor_points(anchors, "gasperini_cis", cells, depth, anchor_pairs=per_pair, keep=here))
        assert np.isclose(filt[35.0], fig6.recovery_by_design(kept)[(cells, depth)], atol=1e-9)
        assert all(filt[e] > v for e, v in plain)
    with pytest.raises(ValueError, match="per-pair table"):
        fig6.effect_anchor_points(anchors, "gasperini_cis", 500, 1.0, anchor_pairs=pd.DataFrame(), keep=here)


def test_a3_expression_filter_and_new_panels():
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file(str(ROOT / "pages" / "analysis3_screen_power.py"), default_timeout=120).run()
    assert not app.exception
    for title in ("**Found reliably vs depth**", "**Found reliably by expression**", "**Power of each true effect**"):
        assert any(m.value.startswith(title) for m in app.markdown)
    assert any(c.value.startswith("**Denominator:** 500 of the 500 simulated true effects") for c in app.caption)
    assert any("best **among the 42 simulated designs**" in c.value for c in app.caption)
    next(n for n in app.sidebar.number_input if n.label.startswith("Minimum expression")).set_value(0.1).run()
    assert not app.exception
    found = next(m for m in app.metric if m.label == "Average power").value
    assert float(found.rstrip("%")) > 49.6
    assert any("(genes with ≥ 0.1 UMIs per cell)" in c.value for c in app.caption)
    assert any("Lines and circles both average the" in c.value and "≥ 0.1 UMIs per cell" in c.value for c in app.caption)


def test_a3_heatmap_first_use_this_design_and_tile_selection():
    """Logan / meeting M05-M06: overview first; the best design can be selected; the real screen is marked."""
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file(str(ROOT / "pages" / "analysis3_screen_power.py"), default_timeout=120).run()
    assert not app.exception
    headers = [h.value for h in app.header]
    assert headers[0] == "1 · Power and cost of every simulated design" and headers[1].startswith("2 · Selected design: 500 cells")
    assert {"Design", "Power settings", "Budget and cost"} <= {h.value for h in app.sidebar.header}
    assert any(n.label == "Budget (USD)" for n in app.sidebar.number_input)
    assert any("The red square marks the **original design**, the real screen (~473 cells per guide" in c.value for c in app.caption)
    assert any("ties go to the cheaper design" in c.value for c in app.caption)
    next(b for b in app.button if b.label == "Use the recommended design").click().run()
    assert not app.exception
    assert app.header[1].value == "2 · Selected design: 500 cells per guide · 36,400 UMIs per cell"
    assert next(r for r in app.sidebar.radio if r.label == "Start from").value == "recommended"
    assert not any(b.label == "Use the recommended design" for b in app.button)      # already selected
    next(t for t in app.toggle if t.label == "Show the cost in every tile").set_value(True).run()
    assert not app.exception
    assert any("Costs \\$" in c.value and "within your budget" in c.value for c in app.caption)


def test_heatmap_chart_marks_selection_real_screen_and_clickable_tiles():
    from services import charts
    from utils_analysis import cost
    data = fig6.load(ART)
    grid = data["grid"].loc[data["grid"]["screen"].eq("gasperini_cis")].copy()
    grid["umis_per_cell"] = (grid["depth"] * 18181).round(-2)
    costed = cost.design_costs(grid, n_units=13189, units_per_cell=30.1, params=cost.CostParameters())
    costed["affordable"] = costed["cost"] < 48000
    fig = charts.budget_heatmap_chart(costed, unit="cells per guide", best=(500, 36400.0), selected=(200, 18200.0),
                                      real=(473, 18200.0), replicates=20)
    tiles = next(t for t in fig.data if t.name == "tiles")
    assert len(tiles.x) == 42 and list(tiles.customdata[0])[:2] == [25, 5000.0]  # 42 simulated tiles, no filler
    assert tiles.hoverinfo != "skip"                          # "skip" would also block clicks
    heat = fig.data[0]
    assert np.asarray(heat.z).shape == (6, 7)                 # cells up (rows), UMIs per cell across (columns)
    assert fig.layout.xaxis.title.text == "Mean UMIs per cell" and heat.colorbar.title.text == "Average power"
    real = next(t for t in fig.data if str(t.name).startswith("original: the real screen"))
    assert real.x[0] == 2 and real.y[0] == 4 and real.marker.symbol == "square-open"   # 1x (third depth), nearest row 500 cells
    names = {t.name for t in fig.data}
    assert {"recommended: best within budget", "selected design (details below)", "budget limit"} <= names
    assert next(t for t in fig.data if t.name == "recommended: best within budget").marker.symbol == "star"
    with_cost = charts.budget_heatmap_chart(costed, unit="cells per guide", show_cost=True)
    assert "$" in np.asarray(with_cost.data[0].text)[4, 1]          # power and cost in each tile
    hist = charts.power_histogram_chart(np.array([0.0, 0.05, 0.5, 0.9, 1.0]), 0.8, low_power=0.1)
    texts = [a.text for a in hist.layout.annotations]
    assert "≤ 10% power: 2 (40%)" in texts and "≥ 80% power: 2 (40%)" in texts


def test_locus_page_opens_on_the_locus_with_a_visible_gene_table():
    """Meeting M07 / Logan: locus first; Meets-target column; fewest cells; observed q beside predicted power."""
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file(str(ROOT / "pages" / "analysis1_cis_power.py"), default_timeout=300).run()
    assert not app.exception
    assert next(s for s in app.sidebar.selectbox if s.label == "Enhancer").value == "chr1.11573_top_two"
    assert app.header[0].value.startswith("chr1.11573_top_two: ") and "nearby genes meet the 80 % power target" in app.header[0].value
    table = next(d.value for d in app.dataframe if "✓ Meets 80 % target" in d.value.columns)
    hit = "★ Significant in the real screen (q < 0.1)"
    assert {"Predicted power (%)", "Fewest cells per guide to meet the target", "Observed q (this locus)", hit} <= set(table.columns)
    ppp = table.loc[table["Gene"].eq("PPP2R5A")].iloc[0]
    assert ppp[hit] == "★" and ppp["Observed q (this locus)"] == "0.0129" and ppp["✓ Meets 80 % target"] == "✓"
    assert (table[hit] == "★").sum() == 1                          # PPP2R5A is the only real hit at this enhancer
    # measured hits are not drawn by default (Figure 5e-f, Luca 4 Dec); they stay in the full table above
    assert any("Measured results of the real screen are not drawn" in c.value for c in app.caption)
    assert not any("★ Real screen" in d.value.columns for d in app.dataframe)
    app.toggle(key="a1_show_observed").set_value(True).run()
    assert not app.exception
    assert any("**1 of 17 tested genes** is significant: PPP2R5A" in c.value for c in app.caption)
    compact = next(d.value for d in app.dataframe if "★ Real screen" in d.value.columns)
    assert compact.loc[compact["Gene"].eq("PPP2R5A"), "★ Real screen"].iloc[0] == "★"
    assert 100 < float(ppp["Fewest cells per guide to meet the target"].replace(",", "")) <= 200
    assert any(b.label == "Download the gene table (CSV)" for b in app.get("download_button"))
    # the original design here is this enhancer's real coverage (699 cells with either guide, ~350 per guide)
    assert any(m.value.startswith("**350 cells per guide") and "this enhancer in the real screen" in m.value for m in app.sidebar.markdown)
    assert any("699 cells carry either of its 2 guides" in c.value for c in app.sidebar.caption)
    assert any(e.label.startswith("Compare with the nearby enhancers") for e in app.expander)
    next(r for r in app.sidebar.radio if r.label == "Start from").set_value("manual").run()
    assert next(n for n in app.sidebar.number_input if n.label == "Cells per guide").value == 350     # starts from the preset
    next(n for n in app.sidebar.number_input if n.label == "Cells per guide").set_value(100).run()
    table = next(d.value for d in app.dataframe if "✓ Meets 80 % target" in d.value.columns)
    assert table.loc[table["Gene"].eq("PPP2R5A"), "✓ Meets 80 % target"].iloc[0] == ""


def test_locus_helpers_stagger_labels_and_find_the_cells_needed():
    from services.charts import stagger_labels
    rows = stagger_labels([0.0, 0.001, 0.002, 0.5], ["PPP2R5A", "NENF", "LPGAT1", "TATDN3"], span=1.0)
    assert len(set(rows[:3])) == 3 and rows[3] == rows[0]          # close labels go to different rows
    from utils_analysis.analysis1 import cells_to_reach_target
    from utils_analysis.engines import default_engine
    model = default_engine("gasperini")
    frame = pd.DataFrame({"status": ["powered", "below_target", "absent"], "power": [0.9, 0.1, np.nan],
                          "baseline_log_mean": [2.0, -4.5, np.nan], "reference_expression": [7.4, 0.011, np.nan]})
    needed = cells_to_reach_target(frame, 25, "decrease", 1.0, 0.8, model=model)
    assert needed.iloc[0] <= 200 and np.isnan(needed.iloc[2])


def test_tf_page_opens_on_the_tf_with_predicted_next_to_observed():
    """Meeting M08 / Logan: TF chosen in the sidebar; predicted and observed side by side; other programs browsable."""
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file(str(ROOT / "pages" / "analysis2_target_program.py"), default_timeout=300).run()
    assert not app.exception
    assert any(h.value == "Gene set" for h in app.sidebar.header)
    assert app.header[0].value.startswith("GATA1: ") and "eligible genes meet the 80 % power target" in app.header[0].value
    # the original design for a perturbed TF is its own coverage in the real screen (GATA1: 46 cells in GWPS -> 50, the model's floor)
    assert any(m.value.startswith("**50 cells per target") and "GATA1 in the real screen" in m.value for m in app.sidebar.markdown)
    compare = next(d.value for d in app.dataframe if "Design" in d.value.columns)
    assert list(compare["Design"]) == ["Original", "Recommended", "This page"]
    values = {m.label: m.value for m in app.metric}
    assert values["Called in the real screen"] == "6 / 68"             # GWPS, the default dataset on this page
    assert int(values["Both predicted and called"]) <= int(values["Called in the real screen"].split(" / ")[0])
    assert any(e.label.startswith("Browse other programs") for e in app.expander)
    assert not app.info                                     # results first: no blue boxes above them
    assert any(e.label.startswith("About this analysis") for e in app.expander)
    next(r for r in app.sidebar.radio if r.label == "Fitted screen").set_value("Replogle K562 essential").run()
    assert not app.exception
    assert {m.label: m.value for m in app.metric}["Called in the real screen"] == "23 / 67"


def test_selected_design_histogram_bins_and_download_use_the_same_pairs():
    """Logan's acceptance check: the best design gives identical pairs and counts in histogram, expression bins, download."""
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file(str(ROOT / "pages" / "analysis3_screen_power.py"), default_timeout=120).run()
    next(b for b in app.button if b.label == "Use the recommended design").click().run()
    assert not app.exception
    label = next(d.label for d in app.get("download_button") if d.label.startswith("Download these "))
    n = int(label.split()[2].replace(",", ""))
    data = fig6.load(ART)
    at = fig6.pairs_at(fig6.eligible_pairs(data["pairs"], "gasperini_cis", 0.0), "gasperini_cis", 500, 2.0)
    assert n == len(at) == 500
    assert int(fig6.power_by_expression(at, n_bins=8)["n_pairs"].sum()) == n
    assert any(f"of the {n} true effects" in c.value for c in app.caption)


def test_a3_zooms_from_the_design_to_one_true_effect(data):
    """Luca's sketch: heatmap tile -> recovery of each true effect by expression -> one true effect across designs."""
    from streamlit.testing.v1 import AppTest
    at = fig6.pairs_at(fig6.eligible_pairs(data["pairs"], "gasperini_cis", 0.0), "gasperini_cis", 200, 1.0)
    pick = at.sort_values("population_mean_umis").iloc[-1]
    app = AppTest.from_file(str(ROOT / "pages" / "analysis3_screen_power.py"), default_timeout=120).run()
    assert not app.exception
    assert any(m.value == "### One true effect across designs" for m in app.markdown)
    assert any(s.label.startswith("True effect") for s in app.selectbox)
    # what a click on a dot does: store that true effect (AppTest cannot click a chart)
    app.session_state["a3_pair_gasperini_cis"] = f"{pick['element']}|{pick['gene_id']}"
    app.run()
    assert not app.exception
    assert any(m.value.startswith(f"**{pick['gene_symbol']} · {pick['element']}**") and "a 35 % decrease" in m.value
               for m in app.markdown)


def test_locus_map_reproduces_figure_6g_for_ppp2r5a():
    """The default region of the enhancer x gene map is the paper's Figure 6g window, with its arcs."""
    import json
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file(str(ROOT / "pages" / "analysis1_cis_power.py"), default_timeout=300).run()
    assert not app.exception
    specs = [json.loads(c.proto.spec) for c in app.get("plotly_chart")]
    grid = next(s for s in specs if s.get("layout", {}).get("xaxis3", {}).get("ticktext"))
    assert grid["layout"]["xaxis3"]["ticktext"] == ["PPP2R5A", "TMEM206", "NENF", "ATF3", "BATF3", "NSL1", "TATDN3",
                                                    "FLVCR1", "ANGEL2", "RPS6KC1"]
    assert [e.split("_")[0] for e in grid["layout"]["yaxis3"]["ticktext"]] == [
        "chr1.11573", "chr1.11573", "chr1.11574", "chr1.11588", "chr1.11590", "chr1.11595", "chr1.11631", "chr1.11646"]
    arcs = sorted(d["hovertemplate"].split(":")[0] for s in specs for d in s["data"]
                  if d.get("mode") == "lines" and "→" in str(d.get("hovertemplate", "")))
    assert arcs == ["chr1.11573_second_two → PPP2R5A", "chr1.11573_top_two → PPP2R5A", "chr1.11595_top_two → NENF",
                    "chr1.11646_top_two → RPS6KC1"]
