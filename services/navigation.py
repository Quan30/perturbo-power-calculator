"""Shared navigation and dataset selection for every page (Logan, 1 Dec 2026).

The sidebar of every page starts with three unnumbered links, in the order of the paper figure, then one
"Fitted screen" box: a provided reference fit, or "My screen" (a PerTurbo fitted.h5mu). The choice is kept across
pages in ``st.session_state["gpu_dataset"]`` and ``["gpu_baseline_path"]`` (the keys Data Setup also
writes), so a fit loaded on one page is selected on the others. Inputs that only one page needs (a
cis-pair table, a target list, a simulation folder) are asked for on that page.
"""
from __future__ import annotations

import os
from pathlib import Path

import streamlit as st
from utils_analysis.settings import env  # noqa: E402

APP_ROOT = Path(__file__).resolve().parents[1]

# (file, title, url path) - the application titles of Figure 5 (Luca's layout, 7 Dec 2026; manuscript and app match)
ANALYSES = [
    ("pages/analysis3_screen_power.py", "Compare screen designs for power and cost", "screen-designs"),
    ("pages/analysis1_cis_power.py", "Estimate cis power for an enhancer or variant on nearby genes", "cis-power"),
    ("pages/analysis2_target_program.py", "Estimate trans power for a perturbation on a gene set", "gene-set-power"),
]
SETUP_PAGE = ("pages/0_Data_Setup.py", "Use my data: import or fit", "my-data")
HOME_PAGE = ("pages/home.py", "PerTurbo Power Calculator", "")
SUBTITLES = {
    "pages/analysis3_screen_power.py": "Detection power and experimental cost of every design",
    "pages/analysis1_cis_power.py": "Choose an enhancer, regulatory element or variant and a genomic window",
    "pages/analysis2_target_program.py": "Choose a pathway, a regulon or your own list of genes",
}

DATASETS = {
    "Gasperini": "Reference fit: Gasperini K562 enhancer screen",
    "Replogle": "Reference fit: Replogle K562 genome-wide screen",
    "Replogle K562 essential": "Reference fit: Replogle K562 essential-gene screen",
    "Custom": "My screen: its fitted MuData from PerTurbo",
}
DATASET_LABEL = "Fitted screen"
EXAMPLE_BASELINES = {
    "Gasperini": env("GASPERINI_BASELINE", str(APP_ROOT / "baselines" / "gasperini_atscale_rc13")),
    "Replogle": env("REPLOGLE_BASELINE", str(APP_ROOT / "baselines" / "replogle_gwps_rc13")),
    "Replogle K562 essential": env("K562_ESSENTIAL_BASELINE",
                                              str(APP_ROOT / "baselines" / "replogle_k562_essential_rc13")),
}
WIDGET = "shared_dataset"


def build_navigation():
    """The router's page list (app.py); the links themselves are drawn by :func:`sidebar`."""
    pages = [st.Page(HOME_PAGE[0], title=HOME_PAGE[1], default=True)]
    pages += [st.Page(path, title=title, url_path=url) for path, title, url in ANALYSES]
    pages.append(st.Page(SETUP_PAGE[0], title=SETUP_PAGE[1], url_path=SETUP_PAGE[2]))
    return st.navigation(pages, position="hidden")


def _link(path: str, label: str, **kwargs) -> None:
    """A page link; skipped when the page runs on its own (tests), where no navigation is registered."""
    try:
        st.sidebar.page_link(path, label=label, **kwargs)
    except Exception:  # noqa: BLE001 - StreamlitAPIException / KeyError outside the router
        pass


def _on_change() -> None:
    choice = st.session_state[WIDGET]
    st.session_state["gpu_dataset"] = choice
    if choice == "Custom":
        if st.session_state.get("custom_fit_path"):
            st.session_state["gpu_baseline_path"] = st.session_state["custom_fit_path"]
        else:
            st.session_state.pop("gpu_baseline_path", None)
    else:
        st.session_state["gpu_baseline_path"] = EXAMPLE_BASELINES[choice]


@st.cache_resource(show_spinner="Reading the fit...")
def _read_fit(path: str, signature: tuple):
    from utils_analysis.perturbo_bundle import read_perturbo_bundle
    return read_perturbo_bundle(Path(path))


def _custom_fit_box() -> None:
    current = st.session_state.get("custom_fit_path")
    if current:
        st.sidebar.caption(f"Using **{Path(current).name}** ({st.session_state.get('custom_fit_label', '')}).")
    text = st.sidebar.text_input("fitted.h5mu (server path)", value=current or "", key="custom_fit_input",
                                 help="The fitted.h5mu that PerTurbo writes for every run, or an older PerTurbo "
                                      "output folder. The calculator reads the stored fit and never refits.")
    if text.strip() and text.strip() != current and st.sidebar.button("Use this fit", type="primary", key="custom_fit_use"):
        path = Path(text.strip()).expanduser()
        if not path.is_absolute():
            path = APP_ROOT / path
        try:
            stat = path.stat()
            fit = _read_fit(str(path), (stat.st_size, stat.st_mtime_ns))
        except Exception as exc:  # noqa: BLE001
            st.sidebar.error(f"Cannot use this fit: {exc}")
        else:
            st.session_state["custom_fit_path"] = str(fit.path)
            st.session_state["custom_fit_label"] = f"{fit.n_genes:,} genes, PerTurbo {fit.perturbo_version}"
            st.session_state["gpu_baseline_path"] = str(fit.path)
            st.session_state["gpu_dataset"] = "Custom"
            st.rerun()
    _link(SETUP_PAGE[0], "Fit raw data (AnnData/MuData) instead", icon=":material/arrow_forward:")


def sidebar(default: str = "Gasperini") -> str:
    """Links to the three analyses and the shared Dataset box; returns the selected dataset key.

    ``default`` is the example used when the user has not chosen a dataset yet (the page's natural
    example: Gasperini for designs and loci, Replogle for TF targets).
    """
    from services import warmup
    warmup.start()
    st.sidebar.markdown("### PerTurbo Power Calculator")
    st.sidebar.caption("Start from a fitted screen, choose a design, and see which effects it could detect.")
    _link(HOME_PAGE[0], "Start page", icon=":material/home:")
    for path, title, _ in ANALYSES:
        _link(path, title)
    st.sidebar.divider()
    state = st.session_state
    if state.get("gpu_dataset") not in DATASETS:
        state["gpu_dataset"] = default
        state["gpu_baseline_path"] = EXAMPLE_BASELINES[default]
    if state["gpu_dataset"] == "Custom" and state.get("gpu_baseline_path") and not state.get("custom_fit_path"):
        state["custom_fit_path"] = state["gpu_baseline_path"]          # a fit selected on the Data Setup page
    # Always hand the stored choice to the widget: on a page switch Streamlit creates it anew and would
    # otherwise fall back to the first option for one run.
    state[WIDGET] = state["gpu_dataset"]
    st.sidebar.radio(DATASET_LABEL, list(DATASETS), format_func=DATASETS.get, key=WIDGET, on_change=_on_change,
                     help="The fitted screen every application uses; your choice is kept when you switch pages.")
    st.sidebar.caption("Two ways in: use a reference fit provided here, or run your own screen through PerTurbo and give "
                       "the fitted MuData it writes (fitted.h5mu).")
    if state[WIDGET] == "Custom":
        _custom_fit_box()
    st.sidebar.divider()
    return state["gpu_dataset"]
