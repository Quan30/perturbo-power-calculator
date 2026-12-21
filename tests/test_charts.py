import ast
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from services import charts

ROOT = Path(__file__).resolve().parent.parent


def _fraction_df():
    return pd.DataFrame({
        "cells_per_guide": [25, 50, 100, 200],
        "fraction_powered": [0.1, 0.4, 0.625, 0.9],
        "n_powered": [4, 16, 25, 36],
        "n_evaluable": [40, 40, 40, 40],
    })


def _shape_or_trace_names(fig):
    return {s.name for s in fig.layout.shapes} | {t.name for t in fig.data}


def _annotations(fig):
    return [a.text for a in fig.layout.annotations]


def _assert_percent(fig):
    assert fig.layout.yaxis.tickformat == ".0%"
    assert tuple(fig.layout.yaxis.range) == (0, 1.0)


def _assert_hover(fig):
    for t in fig.data:
        if getattr(t, "hovertemplate", None) is not None:
            assert t.hovertemplate


def test_curve_chart_basics():
    fig = charts.curve_chart(_fraction_df(), "cells_per_guide", "Cells per guide", log_x=True,
                             target_power=0.8, current_x=100)
    assert isinstance(fig, go.Figure)
    series = [t for t in fig.data if t.mode == "lines+markers"]
    assert len(series) == 1 and series[0].line.width == 2 and series[0].marker.size == 7
    assert len(fig.data) == 2  # curve + current-design line
    _assert_percent(fig)
    assert fig.layout.xaxis.type == "log"
    assert list(fig.layout.xaxis.ticktext)[:2] == ["25", "50"]
    assert "target 80%" in _annotations(fig)
    assert any(s.name == "target power" for s in fig.layout.shapes)
    assert fig.layout.showlegend is True  # the current-design line carries a legend entry
    assert fig.data[1].name == "current design (100 cells per guide)" and fig.data[1].showlegend is True
    assert not any("current design" in t for t in _annotations(fig))
    assert fig.layout.title.text is None
    assert "of" in fig.data[0].hovertemplate and "cells per guide" in fig.data[0].hovertemplate
    _assert_hover(fig)


def test_curve_chart_without_reference_lines_or_data():
    fig = charts.curve_chart(_fraction_df(), "cells_per_guide", "x")
    assert len(fig.data) == 1 and not fig.layout.shapes
    empty = charts.curve_chart(pd.DataFrame(), "cells_per_guide", "x", target_power=0.8)
    assert len(empty.data) == 0 and len(empty.layout.shapes) == 1


def test_effect_curves_chart_ramp_and_legend():
    curves = {float(e): _fraction_df().assign(fraction_powered=lambda d, e=e: d.fraction_powered * e / 50)
              for e in (10, 25, 50)}
    fig = charts.effect_curves_chart(curves, "cells_per_guide", "Cells", y_col="fraction_powered",
                                     ylabel="Power", unit="cells", target_power=0.8, direction="decrease",
                                     k_col="n_powered", n_col="n_evaluable")
    assert len(fig.data) == 3
    assert [t.line.color for t in fig.data] == ["#9ecae1", "#4292c6", "#08519c"]
    assert fig.layout.showlegend is True and fig.layout.legend.orientation == "h"
    _assert_percent(fig)
    assert "10% decrease" in [t.name for t in fig.data]
    _assert_hover(fig)
    single = charts.effect_curves_chart({25.0: _fraction_df()}, "cells_per_guide", "Cells",
                                        y_col="fraction_powered", ylabel="Power", unit="cells")
    assert single.layout.showlegend is False


def test_effect_overview_chart():
    df = pd.DataFrame({"effect_percent": [10.0, 25.0, 50.0], "fraction_powered": [0.2, 0.5, 0.8],
                       "n_powered": [2, 5, 8], "n_evaluable": [10, 10, 10]})
    fig = charts.effect_overview_chart(df, ylabel="Pairs powered", direction="decrease", target_power=None)
    assert len(fig.data) == 1
    assert list(fig.layout.xaxis.tickvals) == [10.0, 25.0, 50.0]
    _assert_percent(fig)


def test_decile_chart():
    df = pd.DataFrame({"expression_bin": [1, 2, 3], "detection_rate": [0.1, 0.5, 0.9], "n_pairs": [10, 10, 10],
                       "n_detected": [1, 5, 9], "expression_min": [0.1, 1, 10], "expression_max": [1, 10, 100]})
    fig = charts.decile_chart(df, "detection_rate", "Fraction detected", y_noun="detected",
                              k_col="n_detected", n_col="n_pairs")
    assert len(fig.data) == 1
    _assert_percent(fig)
    _assert_hover(fig)


def test_histograms():
    fig = charts.power_histogram_chart([0.1, 0.5, 0.9, np.nan], 0.8)
    assert len(fig.data) == 1 and any(s.name == "target power" for s in fig.layout.shapes)
    assert "target 80%" in _annotations(fig)
    _assert_hover(fig)
    h = charts.expression_histogram_chart([0.0, 1.0, 10.0, 100.0, np.nan])
    assert len(h.data) == 1 and sum(h.data[0].y) == 3
    _assert_hover(h)


def test_expression_scatter_reference_lines():
    result = pd.DataFrame({"gene_symbol": list("abcd"), "reference_expression": [0.5, 1, 5, 0.0],
                           "power": [0.2, 0.5, 0.9, 0.1]})
    fig = charts.expression_scatter_chart(result, 0.8, 2.0, 0.3)
    assert any(s.name == "target power" for s in fig.layout.shapes)
    assert _annotations(fig) == ["target 80%"]  # vertical lines are labelled in the legend only
    assert fig.layout.showlegend is True and fig.layout.legend.orientation == "h"
    pts = fig.data[0]
    assert len(pts.x) == 3 and pts.marker.opacity == 0.5 and pts.marker.size == 5
    assert isinstance(pts, go.Scatter)
    assert "%{customdata}" in pts.hovertemplate
    dashes = {t.name: t.line.dash for t in fig.data[1:]}
    assert dashes == {"observed median 2": "dash", "min expression 0.3": "dot"}
    assert {t.name: t.line.color for t in fig.data[1:]}["observed median 2"] == "#E69F00"
    _assert_percent(fig)
    plain = charts.expression_scatter_chart(result)
    assert len(plain.data) == 1


def test_scatter_uses_webgl_for_many_points():
    n = 2500
    result = pd.DataFrame({"gene_symbol": [f"g{i}" for i in range(n)],
                           "reference_expression": np.linspace(0.1, 100, n), "power": np.linspace(0, 1, n)})
    assert isinstance(charts.expression_scatter_chart(result).data[0], go.Scattergl)


def test_no_matplotlib_in_app_code():
    offenders = []
    for path in [ROOT / "app.py", *ROOT.glob("pages/*.py"), *ROOT.glob("services/*.py"),
                 *ROOT.glob("utils_analysis/*.py")]:
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            if any(n.split(".")[0] == "matplotlib" for n in names):
                offenders.append(str(path))
        assert "use_container_width" not in path.read_text(), path
        assert "st.pyplot" not in path.read_text(), path
    assert not offenders


def test_axis_ticks_round_vs_awkward():
    assert charts.axis_ticks([100, 200, 500, 1000, 2000]) == [100, 200, 500, 1000, 2000]
    assert charts.axis_ticks([10, 25, 50]) == [10, 25, 50]
    awkward = np.unique(np.round(np.geomspace(100, 2000, 12)))
    assert charts.axis_ticks(awkward) == [100, 200, 500, 1000, 2000]
    assert charts.axis_ticks(np.unique(np.round(np.geomspace(25, 400, 12)))) == [25, 50, 100, 200, 400]
    assert charts._fmt_tick(2000.0) == "2,000"


def test_log_axis_uses_round_ticks():
    df = pd.DataFrame({"cells_per_guide": np.unique(np.round(np.geomspace(100, 2000, 12))), "fraction_powered": 0.5})
    fig = charts.curve_chart(df, "cells_per_guide", "Cells", log_x=True)
    assert list(fig.layout.xaxis.ticktext) == ["100", "200", "500", "1,000", "2,000"]


def test_legend_with_two_entries_is_horizontal_above_plot():
    fig = charts.effect_curves_chart({10.0: _fraction_df(), 25.0: _fraction_df()}, "cells_per_guide", "Cells",
                                     y_col="fraction_powered", ylabel="Power", unit="cells", current_x=100)
    assert fig.layout.showlegend is True and fig.layout.legend.orientation == "h" and fig.layout.legend.y > 1
    assert [t.showlegend for t in fig.data] == [True, True, True]
