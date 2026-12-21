"""Shared navigation (Logan, 1 Dec): three links, one Dataset box kept across pages, a fit loaded on any page."""
from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
FIT = ROOT / "tests" / "data" / "rc13_tutorial_gasperini_fitted.h5mu"


def _dataset(app):
    return next(r for r in app.sidebar.radio if r.label == "Fitted screen")


def test_router_lists_the_three_analyses_in_figure_order():
    from services.navigation import ANALYSES, DATASETS
    assert [title for _, title, _ in ANALYSES] == ["Compare screen designs for power and cost", "Estimate cis power for an enhancer or variant on nearby genes",
                                                   "Estimate trans power for a perturbation on a gene set"]
    assert list(DATASETS) == ["Gasperini", "Replogle", "Replogle K562 essential", "Custom"]
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120).run()
    assert not app.exception
    assert [p.label for p in app.sidebar.get("page_link")][1:] == [title for _, title, _ in ANALYSES]


def test_a_fit_loaded_on_one_page_stays_selected_on_the_others():
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=300).run()
    app.switch_page("pages/analysis1_cis_power.py").run()
    assert not app.exception and _dataset(app).value == "Gasperini"
    _dataset(app).set_value("Custom").run()
    next(t for t in app.sidebar.text_input if t.label.startswith("fitted.h5mu")).set_value(str(FIT)).run()
    next(b for b in app.sidebar.button if b.label == "Use this fit").click().run()
    assert not app.exception
    assert app.session_state["gpu_dataset"] == "Custom" and app.session_state["gpu_baseline_path"] == str(FIT)
    app.switch_page("pages/analysis2_target_program.py").run()
    assert not app.exception and _dataset(app).value == "Custom"
    assert any("Active baseline" in w.value and FIT.name in w.value for w in app.info)
    _dataset(app).set_value("Replogle").run()                       # back to an example, then to the fit again
    assert app.session_state["gpu_baseline_path"].endswith("replogle_gwps_rc13")
    _dataset(app).set_value("Custom").run()
    assert app.session_state["gpu_baseline_path"] == str(FIT)
