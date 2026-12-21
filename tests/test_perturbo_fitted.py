"""PerTurbo's native fitted MuData (fitted.h5mu, rc13+) as a calculator baseline: reader, checks, catalog, Data Setup."""
import shutil
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest
from anndata.io import read_elem, write_elem

from utils_analysis.perturbo_bundle import is_perturbo_bundle, read_perturbo_bundle
from utils_analysis.perturbo_fitted import is_fitted_file, read_fitted, read_fitted_effects

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "data" / "rc13_tutorial_gasperini_fitted.h5mu"


def test_reads_the_rc13_fit():
    assert is_fitted_file(FIXTURE) and is_perturbo_bundle(FIXTURE)
    fit = read_perturbo_bundle(FIXTURE)                       # dispatches to read_fitted
    assert fit.perturbo_version == "2.0.0rc13" and fit.n_genes == 256 and fit.n_fit_cells == 8000
    assert fit.gene_ids[0] == "ENSG00000142676" and fit.has_gene_symbols and fit.gene_symbols[0] != fit.gene_ids[0]
    assert fit.batch_covariate == "prep_batch" and fit.continuous_covariates == ("total_umis", "percent_mito")
    assert fit.input_mode == "high_moi" and (fit.theta > 0).all()


def test_population_mean_matches_the_model_and_the_counts():
    fit = read_fitted(FIXTURE)
    with h5py.File(FIXTURE) as h:
        pt = h["uns/_perturbo"]
        control = read_elem(pt["control_fit"])
        cov = read_elem(pt["cell_covariates"]).to_numpy(float)
        counts = read_elem(h["mod/gene/X"])
    eta = control["beta_0"][None, :] + control["size_factors"].reshape(-1, 1) + cov @ control["covariate_coef"]
    np.testing.assert_allclose(fit.population_mean_umis, np.exp(eta.astype(float)).mean(axis=0), rtol=1e-6)
    observed = np.asarray(counts.mean(axis=0)).ravel()
    expressed = observed > 0.05
    ratio = fit.population_mean_umis[expressed] / observed[expressed]
    assert 0.8 < np.median(ratio) < 1.25                     # the fitted means reproduce the measured means
    assert np.corrcoef(np.log(fit.population_mean_umis[expressed]), np.log(observed[expressed]))[0, 1] > 0.98


def test_app_gene_table_and_observed_results():
    from utils_analysis.observed import standardize_observed_results
    from utils_analysis.reference_data import load_gene_reference
    table = load_gene_reference(FIXTURE)
    assert len(table) == 256 and table["gene_id"].is_unique and np.isfinite(table["beta_0"]).all()
    effects = read_fitted_effects(FIXTURE)
    assert {"element", "gene", "posterior_mean", "p_value", "q_global", "q_element"} <= set(effects.columns)
    obs = standardize_observed_results(effects)
    assert obs["q_source"].iloc[0] == "q_global" and obs["effect_source"].iloc[0] == "posterior_mean"


def _broken(tmp_path, edit):
    path = tmp_path / "fit.h5mu"
    shutil.copy(FIXTURE, path)
    with h5py.File(path, "r+") as h:
        meta = read_elem(h["uns/_perturbo/metadata"])
        edit(meta)
        del h["uns/_perturbo/metadata"]
        write_elem(h["uns/_perturbo"], "metadata", meta)
    return path


@pytest.mark.parametrize("edit, message", [
    (lambda m: m.update(export_schema_version=2), "schema"),
    (lambda m: m.update(bundle_format="compact_v1"), "not a PerTurbo fitted MuData"),
    (lambda m: m.update(perturbo_version=""), "perturbo_version"),
    (lambda m: m.update(size_factor_mode="learned"), "observed"),
])
def test_rejects_bad_metadata(tmp_path, edit, message):
    with pytest.raises(ValueError, match=message):
        read_fitted(_broken(tmp_path, edit))


def test_a_screen_file_without_a_fit_is_explained(tmp_path):
    import mudata as md
    import anndata as ad
    path = tmp_path / "raw.h5mu"
    md.MuData({"gene": ad.AnnData(X=np.ones((2, 2), dtype=np.float32))}).write_h5mu(path)
    assert not is_fitted_file(path) and not is_perturbo_bundle(path)
    with pytest.raises(ValueError, match="no PerTurbo fit"):
        read_fitted(path)


def test_catalog_finds_and_validates_fitted_files(tmp_path):
    from services.baseline_catalog import discover_baselines, validate_baseline
    path = tmp_path / "screen_fitted.h5mu"
    shutil.copy(FIXTURE, path)
    info = validate_baseline(path)
    assert info.kind == "perturbo_bundle" and info.perturbo_version == "2.0.0rc13" and info.n_genes == 256
    assert path in discover_baselines(tmp_path)


def test_data_setup_imports_a_fitted_file(monkeypatch, tmp_path):
    from streamlit.testing.v1 import AppTest
    monkeypatch.setenv("CORTADO_DATA_ROOT", str(tmp_path))
    app = AppTest.from_file(str(ROOT / "pages" / "0_Data_Setup.py"), default_timeout=120).run()
    next(r for r in app.radio if r.label == "Baseline source").set_value("Import a PerTurbo fit").run()
    next(t for t in app.text_input if t.key == "setup_import_folder").set_value(str(FIXTURE)).run()
    assert not app.exception and not app.error
    assert any("PerTurbo 2.0.0rc13" in s.value and "256 genes" in s.value for s in app.success)
    assert not any("pinned" in w.value for w in app.warning)    # the fixture is rc13, the pinned version


def test_reads_symbols_from_a_legacy_categorical_gene_table(tmp_path):
    """Large rc13 screen files keep an old AnnData categorical layout in the RNA var (codes + __categories)."""
    path = tmp_path / "legacy.h5mu"
    shutil.copy(FIXTURE, path)
    with h5py.File(path, "r+") as h:
        var = h["mod/gene/var"]
        symbols = read_elem(var["symbol"]).astype(str).to_numpy() if hasattr(read_elem(var["symbol"]), "to_numpy") else np.asarray(read_elem(var["symbol"])).astype(str)
        labels, codes = np.unique(symbols, return_inverse=True)
        del var["symbol"]
        var.create_dataset("symbol", data=codes.astype(np.int32))
        var["symbol"].attrs["categories"] = h.ref
        cats = var.require_group("__categories")
        cats.create_dataset("symbol", data=labels.astype("S"))
    fit = read_fitted(path)
    assert fit.has_gene_symbols and fit.gene_symbols[0] == "RPL11"
