from services.dataset_labels import dataset_label


def test_builtin_dataset_labels_explain_screen_design():
    assert dataset_label("Gasperini") == "Enhancer screen — high MOI (Gasperini)"
    assert dataset_label("Replogle") == "Genome-wide screen — low MOI (Replogle)"


def test_custom_dataset_label_is_unchanged():
    assert dataset_label("Custom") == "Custom"


def test_analysis3_formats_dataset_names_without_changing_values():
    from pathlib import Path

    page = Path(__file__).resolve().parents[1] / "pages" / "analysis3_screen_power.py"
    text = page.read_text(encoding="utf-8")
    # the built-in screens are shown with their labels (fig6.SCREENS); your own screen with its provenance label
    assert "screens, stories = fig6.SCREENS, fig6.SCREEN_STORIES" in text and "{screens[screen]}" in text


def test_design_grid_dataset_labels_and_cells_wording():
    from services.dataset_labels import cells_label, cells_unit

    gas = "Gasperini-like (PerTurbo rc11, perturbo-simulated)"
    rep = "Replogle-like (PerTurbo rc11, perturbo-simulated)"
    assert dataset_label(gas).startswith("Enhancer screen — high MOI (Gasperini-like")
    assert dataset_label(rep).startswith("Genome-wide screen — low MOI (Replogle-like")
    assert dataset_label("something else") == "something else"
    assert cells_unit(gas) == "guide" and cells_label(gas) == "Cells per guide"
    assert cells_unit(rep) == "target" and cells_label(rep, capitalize=False) == "cells per target"
