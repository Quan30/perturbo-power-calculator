"""Shared design across the three applications (meeting 2 Dec 2026, D07) and the browser-style locus view (D06)."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from utils_analysis import design, fig6

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"
pytestmark = pytest.mark.skipif(not fig6.available(ART), reason="Figure 6 artifacts not exported")


@pytest.fixture(scope="module")
def data():
    return fig6.load(ART)


def test_original_and_recommended_designs(data):
    orig = design.original_design(data["provenance"], "gasperini_cis")
    assert round(orig["cells"]) == 473 and orig["depth"] == 1.0          # 207,324 cells x 30.1 guides per cell / 13,189 guides
    rec = design.recommend(data, "gasperini_cis")
    # the page's starting budget ($50,000: 1 kit + 1 flow cell = $47,576) buys 500 cells per guide at 2x depth
    assert rec["budget"] == 50_000 and (rec["cells"], rec["depth"]) == (500, 2.0) and rec["cost"] <= 50_000
    assert design.recommend(data, "gasperini_cis", budget=100) is None
    gwps = design.original_design(data["provenance"], "gwps_trans")
    assert round(gwps["cells"]) == 178


def test_element_designs_apply_the_screen_wide_change():
    both = design.element_designs(349.6, 473.4, {"cells": 500, "depth": 2.0})
    assert both["original"] == {"cells": 350, "depth": 1.0} and both["recommended"] == {"cells": 370, "depth": 2.0}
    gata1 = design.element_designs(664.5, 473.4, {"cells": 500, "depth": 2.0})
    assert gata1["original"]["cells"] == 664 and gata1["recommended"]["cells"] == 701


def test_gene_set_test_is_calibrated_and_detects_a_responding_set():
    import math
    from fractions import Fraction
    from scipy.stats import hypergeom
    from utils_analysis import gene_set_test as gst
    # the fast Fisher statistic equals scipy's logsf and exact integer arithmetic
    k, n, b, m = np.array([0, 1, 5, 20, 60]), 60, np.array([300, 300, 1000, 1000, 50]), 11_000
    fast = gst.fisher_stat(k, n, b, m)
    assert np.allclose(fast, -hypergeom.logsf(k - 1.0, n + m, k + b, n) / np.log(10), rtol=1e-9, atol=1e-12)
    kk, bb = 20, 1000
    exact = Fraction(sum(math.comb(kk + bb, j) * math.comb(n + m - kk - bb, n - j) for j in range(kk, n + 1)), math.comb(n + m, n))
    assert abs(float(gst.fisher_stat(kk, n, bb, m)) + (math.log10(exact.numerator) - math.log10(exact.denominator))) < 1e-9
    # matched threshold and p: with 99 reference sets (0..98) at most 3 may reach the set (p = 4/100 < 0.05), so the
    # threshold is 95 and the set must be above it (at 95 itself, 4 reach it: p = 5/100, not detected)
    ref = np.arange(99, dtype=float)
    thr = gst.matched_threshold(ref)
    assert thr == 95.0 and gst.matched_p(95.5, ref) < gst.ALPHA and gst.matched_p(95.0, ref) >= gst.ALPHA
    # calibration: a set that does not change, against a threshold from sets that do not change, is detected in ~5 % or less
    rng = np.random.default_rng(1)
    p0, m = 0.025, 13_000
    null = gst.fisher_stat(rng.binomial(60, p0, 2000), 60, rng.binomial(m, p0, 2000), m)
    null_thr = gst.matched_threshold(null)
    assert gst.matched_set_power(np.full(60, 0.9), 0.0, p0, m, null_thr, 4000, rng) <= 0.06
    # every target responding with high power: always detected; a tenth responding with low power: rarely
    assert gst.matched_set_power(np.full(60, 0.9), 1.0, p0, m, null_thr, 2000, rng) == 1.0
    assert gst.matched_set_power(np.full(60, 0.05), 0.1, p0, m, null_thr, 2000, rng) <= 0.1


def test_snapping():
    assert design.snap_cells(473, [25, 50, 100, 200, 500, 1000]) == 500
    assert design.snap_cells(140, [100, 200]) == 100 and design.snap_cells(142, [100, 200]) == 200   # log midpoint 141
    assert design.snap_depth(4.0, [0.5, 1.0, 2.0]) == 2.0


def _page(name, **state):
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file(str(ROOT / "pages" / name), default_timeout=300)
    for key, value in state.items():
        app.session_state[key] = value
    return app.run()


def test_recommended_design_from_page_one_reaches_the_locus_and_gene_set_pages():
    one = _page("analysis3_screen_power.py")
    next(b for b in one.button if b.label == "Use the recommended design").click().run()
    assert not one.exception
    carried = {"shared_design_preset": one.session_state["shared_design_preset"],
               "design_recommended": one.session_state["design_recommended"]}
    assert carried["shared_design_preset"] == "recommended"
    assert carried["design_recommended"]["Gasperini"]["cells"] == 500
    two = _page("analysis1_cis_power.py", **carried)
    assert not two.exception
    # the locus page applies the screen-wide change to the enhancer's own coverage: 350 -> 370 cells per guide at 2x
    assert any(m.value.startswith("**370 cells per guide · ") and "applied here" in m.value for m in two.sidebar.markdown)
    assert any("370 cells per guide" in c.value for c in two.caption)


def test_no_affordable_design_means_no_recommended_design_anywhere():
    """Luca's review (16 Dec): at $40,000 no simulated design fits, so no page may offer the $47,576 design."""
    one = _page("analysis3_screen_power.py")
    budget = next(n for n in one.sidebar.number_input if n.label == "Budget (USD)")
    budget.set_value(40000.0).run()
    assert not one.exception
    assert one.session_state["design_recommended"]["Gasperini"] == {"no_design": True, "budget": 40000.0}
    assert not any(b.label == "Use the recommended design" for b in one.button)
    carried = {"shared_design_preset": "recommended", "design_recommended": one.session_state["design_recommended"]}
    two = _page("analysis1_cis_power.py", **carried)
    assert not two.exception
    assert any("No simulated design fits the budget" in c.value for c in two.sidebar.caption)
    assert not any("applied here" in m.value for m in two.sidebar.markdown)       # the original design is used instead
    # back at $50,000 the recommendation returns (500 cells per guide at 2x)
    next(n for n in one.sidebar.number_input if n.label == "Budget (USD)").set_value(50000.0).run()
    assert one.session_state["design_recommended"]["Gasperini"]["cells"] == 500


def test_manual_design_and_effect_carry_over():
    two = _page("analysis1_cis_power.py")
    next(r for r in two.sidebar.radio if r.label == "Start from").set_value("manual").run()
    next(n for n in two.sidebar.number_input if n.label == "Cells per guide").set_value(300).run()
    next(s for s in two.sidebar.selectbox if s.label == "Assumed expression change (%)").set_value(25).run()
    assert not two.exception
    keys = ["shared_design_preset", "shared_design_cells_Gasperini", "shared_design_depth_Gasperini", "shared_effect_percent_cis",
            "shared_target_power", "shared_direction", "gpu_dataset", "gpu_baseline_path"]
    carried = {k: two.session_state[k] for k in keys if k in two.session_state}
    assert carried["shared_design_cells_Gasperini"] == 300 and carried["shared_effect_percent_cis"] == 25
    three = _page("analysis2_target_program.py", **carried)
    assert not three.exception
    assert next(n for n in three.sidebar.number_input if n.label.startswith("Cells per")).value == 300   # same design, this model's unit name
    # cis and trans effects are separate settings (Figure 5: 35 % cis, 20 % trans): the gene-set page keeps its own 20 %
    assert next(s for s in three.sidebar.selectbox if s.label == "Assumed expression change (%)").value == 20


def test_locus_browser_chart_packs_overlapping_genes_and_marks_the_element():
    from services import charts
    result = pd.DataFrame({
        "gene": ["g1", "g2", "g3", "g4"], "gene_symbol": ["AAA", "BBB", "CCC", "DDD"],
        "gene_position": [1.00e6, 1.01e6, 1.30e6, 1.50e6], "distance_bp": [5e4, 4e4, 2.5e5, 4.5e5],
        "power": [0.9, 0.3, np.nan, 0.85], "status": ["powered", "below_target", "absent", "powered"],
        "reference_expression": [5.0, 0.2, np.nan, 3.0]})
    models = pd.DataFrame({
        "gene": ["g1", "g2", "g4"], "start": [1.00e6, 0.99e6, 1.45e6], "end": [1.08e6, 1.01e6, 1.50e6],
        "strand": ["+", "-", "-"], "exon_starts": [[1.00e6, 1.05e6], [0.99e6], [1.45e6, 1.49e6]],
        "exon_ends": [[1.001e6, 1.08e6], [1.01e6], [1.46e6, 1.50e6]]})
    observed = pd.DataFrame({"gene": ["g1", "g2"], "effect_log2fc": [-0.6, 0.0], "q_value": [0.01, 0.8],
                             "significant": [True, False]})
    fig = charts.locus_browser_chart(result, models, target_power=0.8, element_label="e1", element_start=1.05e6,
                                     element_end=1.0515e6, other_elements=pd.DataFrame({"element": ["e2"], "position": [1.2e6]}),
                                     observed=observed, chrom="chr1")
    hover = next(t for t in fig.data if t.customdata is not None and len(t.customdata) == 4)
    ys = dict(zip(hover.customdata[:, 0], hover.y))
    assert ys["g1"] != ys["g2"]                                     # overlapping genes on separate rows
    labels = next(t for t in fig.data if t.mode == "text" and len(t.text) == 4).text
    assert "✓" in labels[0] and "★" in labels[0] and "★" not in labels[1] and "✓" in labels[3]
    assert any(s.fillcolor == charts.OBSERVED for s in fig.layout.shapes)          # the perturbed element
    assert fig.layout.xaxis.title.text == "chr1 position (Mb, GRCh37)"
    assert dict(zip(hover.customdata[:, 0], hover.customdata[:, 5]))["g2"] == "tested, not significant"



def test_two_proportion_gene_set_test():
    """Figure 5i (Matthias, 18 Dec): exact power of a one-sided Fisher test of set vs background DE proportions."""
    import numpy as np
    from scipy.stats import hypergeom
    from utils_analysis import gene_set_test as gst
    n, m, bf = 65, 13047, 0.025
    k = gst.fisher_critical_calls(n, m, bf, 0.05)
    b = round(bf * m)
    assert hypergeom.sf(k - 1, n + m, k + b, n) < 0.05 <= hypergeom.sf(k - 2, n + m, k - 1 + b, n)   # smallest passing count
    assert np.isclose(gst.poisson_binomial_tail([0.5, 0.5], 1), 0.75) and gst.poisson_binomial_tail([0.2] * 3, 4) == 0.0
    low, high = np.full(n, 0.6), np.full(n, 0.9)
    c = gst.simple_set_curve({"original": low, "recommended": high}, bf, m, 0.05, [0.0, 0.05, 0.1, 0.2])
    un = c.loc[c["design"].eq("unrelated set")].iloc[0]
    assert un["odds_ratio"] == 1.0 and un["power"] <= 0.05                       # nothing responds: the chance rate
    for name in ("original", "recommended"):
        pw = c.loc[c["design"].eq(name)].sort_values("share_responding")["power"].to_numpy()
        assert np.all(np.diff(pw) >= -1e-12) and np.isclose(pw[0], un["power"])  # more responders, more power
    o = c.loc[c["design"].eq("original")].set_index("share_responding")
    r = c.loc[c["design"].eq("recommended")].set_index("share_responding")
    assert (r["power"] >= o["power"] - 1e-12).all() and r.loc[0.1, "power"] > o.loc[0.1, "power"]
    assert np.isclose(o.loc[0.2, "set_proportion"], 0.2 * 0.6 + 0.8 * bf)
