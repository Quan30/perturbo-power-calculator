"""A fresh Figure 5 build (e.g. from the public repo) writes the same validation sentences as ours (21 Dec)."""
from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("make_figure5", ROOT / "scripts/figure5/make_figure5.py")
mf = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mf)


def test_empty_output_folder_uses_the_bundled_checks(tmp_path):
    check = mf.read_model_check(tmp_path)
    assert check is not None and {"original", "recommended"} <= set(check.index)
    text = mf.gene_set_transfer_text(check)
    assert "conservative" in text and "not\nyet validated" not in text
    same = mf.read_same_rule(tmp_path)
    assert same is not None and "within 1.5 points" in mf.same_rule_text(same, 17156)


def test_bundled_checks_are_copied_but_a_local_run_wins(tmp_path):
    local = tmp_path / "validation_gene_set_model"
    local.mkdir()
    (local / "summary.csv").write_text("design,screens\nonly,1\n")
    mf.copy_bundled_validation(tmp_path)
    assert (tmp_path / "validation_cis_model_same_rule" / "by_design.csv").is_file()
    assert (local / "summary.csv").read_text() == "design,screens\nonly,1\n"
    assert "not\nyet validated" in mf.gene_set_transfer_text(mf.read_model_check(tmp_path))
