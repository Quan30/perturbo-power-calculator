"""Sidebar settings shared by the three pages (meeting 2 Dec 2026, D07): design, assumed effect, target power.

Every page shows the same controls; a value set on one page is kept on the others. The design starts from a
preset (the original screen, or the recommended design from *Compare screen designs*) or is set by hand. Each page
then uses the nearest design it can compute and says so when that differs.

Values live in plain session keys (``shared_*``, ``design_*``); each widget gets a page-specific key that is filled
from the shared value before it is drawn and copied back on change, so a value survives page switches (Streamlit
drops the state of widgets that are not drawn).
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import streamlit as st

from utils_analysis import design as design_model
from utils_analysis import fig6

ARTIFACTS = Path(__file__).resolve().parents[1] / "artifacts"
ORIGINAL, RECOMMENDED, MANUAL = "original", "recommended", "manual"
PRESETS = (ORIGINAL, RECOMMENDED, MANUAL)
PRESET_LABELS = {ORIGINAL: "Original design (the real screen)", RECOMMENDED: "Recommended design (best within budget)",
                 MANUAL: "Set by hand"}
PRESET_KEY = "shared_design_preset"


def _synced(widget: str, label: str, shared: str, page: str, default, *, valid=None, container=None, **kwargs):
    """A sidebar widget whose value is kept in ``st.session_state[shared]`` across pages."""
    state = st.session_state
    value = state.get(shared, default)
    if valid is not None and not valid(value):
        value = default
    state[shared] = value
    key = f"{page}__{shared}"
    state[key] = value

    def _copy() -> None:
        state[shared] = state[key]

    return getattr(container or st.sidebar, widget)(label, key=key, on_change=_copy, **kwargs)


def target_power(page: str, *, label: str = "Target power (%)", help: str | None = None) -> int:
    from utils_analysis.engines import EXAMPLE
    default = int(round(100 * float(EXAMPLE["target_power"])))   # 80 %, the paper's example (configs/figure5.json)
    return int(_synced("slider", label, "shared_target_power", page, default, valid=lambda v: isinstance(v, int) and 50 <= v <= 99,
                       min_value=50, max_value=99, step=1,
                       help=help or "A gene or pair meets the target when its chance of being detected is at least this high."))


def assumed_effect(page: str, choices, default: int, kind: str = "cis") -> tuple[int, str]:
    """Assumed change in the affected genes: percent and direction. The percent is kept separately for cis (locus page) and
    trans (gene-set page), as Figure 5 assumes 35 % and 20 %; the direction is shared."""
    direction = _synced("radio", "Assumed direction", "shared_direction", page, "decrease",
                        valid=lambda v: v in ("decrease", "increase"), options=["decrease", "increase"], horizontal=True,
                        help="The direction of the assumed change in each gene.")
    reason = ("the median significant enhancer effect in the Gasperini screen" if kind == "cis" else
              "the trans setting of Figure 5; trans effects on targets are usually smaller than cis effects")
    percent = _synced("selectbox", "Assumed expression change (%)", f"shared_effect_percent_{kind}", page, int(default),
                      valid=lambda v: v in tuple(choices), options=list(choices),
                      help=f"The change assumed in each affected gene; default {default} % ({reason}). An assumption, not a "
                           "measurement.")
    return int(percent), str(direction)


# ---- original and recommended designs ------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def _fig6(directory: str, signature: tuple) -> dict:
    return fig6.load(directory)


@st.cache_data(show_spinner=False)
def _default_recommendation(directory: str, signature: tuple, screen: str) -> dict | None:
    """At the page's starting budget: the configured budget for the paper's example screen (configs/figure5.json)."""
    from utils_analysis.engines import EXAMPLE
    budget = EXAMPLE["screen_design"]["budget_usd"] if screen == EXAMPLE["screen_design"]["screen"] else None
    return design_model.recommend(fig6.load(directory), screen, budget=budget)


def original(dataset: str) -> dict | None:
    screen = design_model.SCREEN_OF_DATASET.get(dataset)
    if screen is None or dataset == "Replogle K562 essential" or not fig6.available(ARTIFACTS):
        return None
    return design_model.original_design(_fig6(str(ARTIFACTS), fig6.signature(ARTIFACTS))["provenance"], screen)


def recommended(dataset: str) -> dict | None:
    """The design recommended on *Compare screen designs* (its budget), or at its starting budget if not opened yet.

    None when that page found no simulated design within the user's budget: the other pages then offer no recommended
    design either, instead of falling back to the starting budget's design (Luca's review, 16 Dec)."""
    stored = st.session_state.get("design_recommended", {}).get(dataset)
    if stored and stored.get("no_design"):
        return None
    if stored:
        return stored
    screen = design_model.SCREEN_OF_DATASET.get(dataset)
    if screen is None or not fig6.available(ARTIFACTS):
        return None
    return _default_recommendation(str(ARTIFACTS), fig6.signature(ARTIFACTS), screen)


def store_recommended(dataset: str, rec: dict | None, budget: float | None = None) -> None:
    """Remember the recommended design. ``rec`` None with a ``budget``: no simulated design fits that budget, a state
    kept until the budget changes (not the same as "not computed yet", which falls back to the starting budget)."""
    st.session_state.setdefault("design_recommended", {})
    if rec is not None:
        st.session_state["design_recommended"][dataset] = rec
    elif budget is not None:
        st.session_state["design_recommended"][dataset] = {"no_design": True, "budget": float(budget)}
    else:
        st.session_state["design_recommended"].pop(dataset, None)


def no_design_budget(dataset: str) -> float | None:
    """The budget at which *Compare screen designs* found no affordable design, or None."""
    stored = st.session_state.get("design_recommended", {}).get(dataset)
    return float(stored["budget"]) if stored and stored.get("no_design") else None


def choose(preset: str) -> None:
    """Switch the shared preset (for buttons and callbacks)."""
    st.session_state[PRESET_KEY] = preset


def set_manual(dataset: str, cells: float, depth: float) -> None:
    """Set the design by hand (e.g. a clicked tile) and switch to it."""
    st.session_state[f"shared_design_cells_{dataset}"] = cells
    st.session_state[f"shared_design_depth_{dataset}"] = float(depth)
    st.session_state[PRESET_KEY] = MANUAL
    st.session_state["design_prev_preset"] = MANUAL


def design_controls(page: str, dataset: str, *, cells_name: str, depth_options, umis_at_1x: float,
                    cells_options=None, cells_range: tuple[int, int] | None = None, original_override: dict | None = None,
                    original_note: str = "", container=None, element: bool = False) -> SimpleNamespace:
    """Draw the design controls in the sidebar; return the design this page uses.

    ``cells_options`` (a list) gives a discrete choice (simulated designs), ``cells_range`` a number input. Depth is a
    multiple of the real screen's UMIs per cell. ``original_override`` replaces the screen's original design (e.g. the
    real coverage of one enhancer); its ``label`` is shown. With ``element=True`` (locus and gene-set pages) the override is
    one element's coverage and the recommended design applies the screen-wide recommended change to it
    (utils_analysis.design.element_designs). ``container`` (default: the sidebar) places the controls.
    """
    state = st.session_state
    ui = container or st.sidebar
    orig = original_override or original(dataset)
    rec = recommended(dataset)
    screen_orig = original(dataset) or original("Gasperini" if dataset == "Custom" else dataset)
    if element and original_override and rec and screen_orig:   # an element's own design: the screen-wide change applied
        both = design_model.element_designs(original_override["cells"], screen_orig["cells"], rec)
        orig = {**original_override, "cells": float(both["original"]["cells"])}
        rec = {**rec, **both["recommended"], "element_factor": both["factor"]}
    available = [p for p in PRESETS if (p != ORIGINAL or orig) and (p != RECOMMENDED or rec)]
    preset = _synced("radio", "Start from", PRESET_KEY, page, ORIGINAL if orig else MANUAL, valid=lambda v: v in PRESETS, container=ui,
                     options=list(PRESETS), format_func=PRESET_LABELS.get,
                     help="The original design is the real screen; the recommended design is the best one within your "
                          "budget on *Compare screen designs*. Both fill the cells and depth below; choose *Set by hand* to "
                          "change them.")
    if preset not in available:
        short = no_design_budget(dataset)
        missing = {ORIGINAL: "No original design is known for this screen",
                   RECOMMENDED: (f"No simulated design fits the budget of \\${short:,.0f} set on *Compare screen designs*, so "
                                 "there is no recommended design" if short is not None else
                                 "No recommended design for this screen (no screen-design simulations)")}.get(preset, "")
        ui.caption(f"{missing}; using {'the original design' if orig else 'the values below'}.")
        preset = ORIGINAL if orig else MANUAL
    last = state.setdefault("design_last", {}).get(dataset)
    cells_key, depth_key = f"shared_design_cells_{dataset}", f"shared_design_depth_{dataset}"
    if preset == MANUAL and state.get("design_prev_preset") not in (None, MANUAL) and last:
        state[cells_key], state[depth_key] = last          # "set by hand" starts from the preset's design
    state["design_prev_preset"] = preset
    depth_options = [float(d) for d in depth_options]
    if preset == MANUAL:
        start = last or ((orig["cells"], orig["depth"]) if orig else (200, 1.0))
        if cells_options is not None:
            options = [int(c) for c in cells_options]
            raw_cells = _synced("selectbox", cells_name, cells_key, page, design_model.snap_cells(start[0], options), container=ui,
                                valid=lambda v: v in options, options=options, format_func=lambda c: f"{c:,}")
        else:
            lo, hi = cells_range
            raw_cells = _synced("number_input", cells_name, cells_key, page, int(min(max(round(start[0]), lo), hi)), container=ui,
                                valid=lambda v: isinstance(v, int) and lo <= v <= hi, min_value=lo, max_value=hi,
                                step=25, help=f"Within the simulated range {lo:,}–{hi:,}; the calculator does not extrapolate.")
        raw_depth = _synced("selectbox", "Sequencing depth", depth_key, page, design_model.snap_depth(start[1], depth_options), container=ui,
                            valid=lambda v: v in depth_options, options=depth_options,
                            format_func=lambda d: f"{d * umis_at_1x:,.0f} UMIs per cell ({d:g}× the real screen)",
                            help="Unique transcripts (UMIs) counted per cell, not sequencing reads.")
        label = "set by hand"
    else:
        chosen = orig if preset == ORIGINAL else rec
        raw_cells, raw_depth = float(chosen["cells"]), float(chosen["depth"])
        label = "original" if preset == ORIGINAL else "recommended"
    if cells_options is not None:
        cells = design_model.snap_cells(raw_cells, cells_options)
    else:
        lo, hi = cells_range
        cells = int(min(max(round(raw_cells), lo), hi))
    depth = design_model.snap_depth(raw_depth, depth_options)
    state["design_last"][dataset] = (float(raw_cells), float(raw_depth))
    note = ""
    if preset != MANUAL and (abs(cells - raw_cells) > 0.5 or abs(depth - raw_depth) > 1e-9):
        note = (f"The {label} design is {raw_cells:,.0f} {cells_name.lower()} at {raw_depth:g}× depth; this page uses the "
                f"nearest design it can compute: {cells:,} at {depth:g}×.")
    if preset != MANUAL:
        if preset == ORIGINAL:
            source = orig.get("label") or "the real screen"
        elif rec.get("element_factor"):
            source = (f"the screen's recommended design within \\${rec['budget']:,.0f} applied here: "
                      f"{rec['element_factor']:.2f}× the cells, {rec['depth']:g}× depth")
        else:
            source = f"best average power within \\${rec['budget']:,.0f} ({rec.get('source', 'Compare screen designs')})"
        ui.markdown(f"**{cells:,} {cells_name.lower()} · {depth * umis_at_1x:,.0f} UMIs per cell** ({source})")
        if original_note and preset == ORIGINAL:
            ui.caption(original_note)
    if note:
        ui.caption(note)
    return SimpleNamespace(cells=cells, depth=depth, preset=preset, label=label, note=note, original=orig, recommended=rec,
                           umis=depth * umis_at_1x)
