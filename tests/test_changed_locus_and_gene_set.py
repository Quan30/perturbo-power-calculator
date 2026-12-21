"""The app beyond the paper's examples: another enhancer, a variant position, another TF and a user's own gene list
(Luca's Figure 5 checklist, "Publish the tested calculator": test a changed locus or gene set)."""
from pathlib import Path

import pytest

from utils_analysis import fig6

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(not fig6.available(ROOT / "artifacts"), reason="Figure 5 artifacts not present")
GENE_TABLE = "✓ Meets 80 % target"


def _app(page):
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file(str(ROOT / "pages" / page), default_timeout=300).run()
    assert not app.exception
    return app


def _gene_table(app):
    return next(d.value for d in app.dataframe if GENE_TABLE in d.value.columns)


def test_locus_page_on_another_enhancer_and_on_a_variant():
    app = _app("analysis1_cis_power.py")
    default = _gene_table(app)
    box = next(s for s in app.sidebar.selectbox if s.label == "Enhancer")
    other = "chrX.952_top_two" if "chrX.952_top_two" in box.options else next(o for o in box.options if o != box.value)
    box.set_value(other).run()
    assert not app.exception
    assert app.header[0].value.startswith(f"{other}: ")
    table = _gene_table(app)
    assert len(table) > 0 and set(table["Gene"]) != set(default["Gene"])      # a different window of genes
    assert table["Predicted power (%)"].notna().any()

    next(r for r in app.sidebar.radio if r.label == "Locus type").set_value("Variant (SNP position)").run()
    assert not app.exception
    next(t for t in app.sidebar.text_input if t.label == "Variant chromosome").set_value("1").run()
    next(n for n in app.sidebar.number_input if n.label == "Variant position (1-based)").set_value(203_200_000).run()
    assert not app.exception
    assert app.header[0].value.startswith("chr1:203200000")
    assert len(_gene_table(app)) > 0


def test_gene_set_page_on_another_tf_and_on_a_pasted_gene_list():
    app = _app("analysis2_target_program.py")
    assert app.header[0].value.startswith("GATA1: ")
    box = next(s for s in app.sidebar.selectbox if s.label == "CollecTRI transcription factor / complex")
    other = next(tf for tf in ("MYC", "SPI1", "TAL1") if tf in box.options)
    box.set_value(other).run()
    assert not app.exception
    assert app.header[0].value.startswith(f"{other}: ") and "eligible genes meet the 80 % power target" in app.header[0].value

    next(r for r in app.sidebar.radio if r.label == "Gene set source").set_value("Custom gene list").run()
    assert not app.exception
    next(t for t in app.sidebar.text_input if t.label == "Name of the gene set").set_value("heme genes").run()
    next(t for t in app.text_area if t.label == "Gene symbols or Ensembl IDs").set_value("HBG1\nHBG2\nKLF1\nTAL1\nGATA2\nMYC").run()
    assert not app.exception
    assert app.header[0].value.startswith("heme genes: ")
    assert any(d.value.shape[0] > 0 for d in app.dataframe)
