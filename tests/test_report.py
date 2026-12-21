"""Report export (meeting 2 Dec 2026, D14): plots, tables and settings of a page in one zip."""
import io
import json
import zipfile
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import pytest

from services import charts
from services.report import Report, app_commit

ROOT = Path(__file__).resolve().parents[1]


def test_report_zip_holds_settings_tables_and_figures():
    report = Report("demo", "Demo page")
    report.settings(design={"cells": 200, "depth": 1.0}, target_power=0.8, nan_value=float("nan"))
    fig = go.Figure(go.Scatter(x=[1, 2], y=[3, 4]))
    fig.update_layout(xaxis_title="Cells", yaxis_title="Power")
    report.figure(fig)
    report.table(pd.DataFrame({"gene": ["A"], "power": [0.9]}), "Genes")
    with zipfile.ZipFile(io.BytesIO(report.to_zip())) as zf:
        names = set(zf.namelist())
        assert {"settings.json", "README.md", "tables/01_genes.csv", "figures/plotly.min.js",
                "figures/01_power_vs_cells.html", "figures/01_power_vs_cells.json"} <= names
        settings = json.loads(zf.read("settings.json"))
        assert settings["design"] == {"cells": 200, "depth": 1.0} and settings["nan_value"] is None
        assert settings["app_commit"] == app_commit()
        assert 'src="plotly.min.js"' in zf.read("figures/01_power_vs_cells.html").decode()   # offline, one shared copy
    before = report.signature()
    report.settings(target_power=0.9)
    assert report.signature() != before


def test_charts_save_vector_images():
    assert charts.PLOT_CONFIG["toImageButtonOptions"]["format"] == "svg"


@pytest.mark.parametrize("page, key", [("analysis3_screen_power.py", "report_zip_screen_designs"),
                                       ("analysis1_cis_power.py", "report_zip_cis_power"),
                                       ("analysis2_target_program.py", "report_zip_gene_set_power")])
def test_each_page_saves_a_report(page, key):
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file(str(ROOT / "pages" / page), default_timeout=300).run()
    assert not app.exception
    assert any(h.value == "Save this analysis" for h in app.sidebar.header)
    next(b for b in app.sidebar.button if b.label == "Prepare a report").click().run()
    assert not app.exception
    assert any(d.label == "Download the report (zip)" for d in app.get("download_button"))
    with zipfile.ZipFile(io.BytesIO(app.session_state[key][1])) as zf:
        names = zf.namelist()
        settings = json.loads(zf.read("settings.json"))
        assert "design" in settings and "target_power" in settings and "preset" in settings["design"]
        assert any(n.startswith("tables/") for n in names) and any(n.endswith(".html") for n in names)
    # a changed setting withdraws the old zip
    slider = next(s for s in app.sidebar.slider if s.label.startswith("Target power"))
    slider.set_value(90).run()
    assert not any(d.label == "Download the report (zip)" for d in app.get("download_button"))
