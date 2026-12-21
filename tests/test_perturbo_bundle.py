"""Reading PerTurbo model bundles (metadata.json + control_fit.npz) as calculator baselines."""
import json

import numpy as np
import pytest

from services.baseline_catalog import discover_baselines, validate_baseline
from utils_analysis.perturbo_bundle import describe_bundle, read_perturbo_bundle
from utils_analysis.reference_data import baseline_arrays, reference_depth_counts

GENES = ["ENSG1", "ENSG2", "ENSG3"]


def _write_bundle(folder, *, version="2.0.0rc13", version_file="crt_metadata.json",
                  size_factor_mode="observed", genes=GENES, theta=(2.0, 3.0, 4.0), extra=None):
    folder.mkdir(parents=True, exist_ok=True)
    metadata = {
        "producer": "perturbo",
        "bundle_format": "light_model_params",
        "bundle_version": 2,
        "size_factor_mode": size_factor_mode,
        "gene_names": list(genes),
        "input_mode": "low_moi",
        "covariate_transform_state": {"batch_covariate": "gem_group"},
        "source": {"path": "/data/screen.h5ad"},
    }
    metadata.update(extra or {})
    (folder / "metadata.json").write_text(json.dumps(metadata))
    np.savez(folder / "control_fit.npz", beta_0=np.log([1.0, 2.0, 5.0]),
             theta=np.asarray(theta, dtype=float), size_factors=np.zeros(7))
    np.savez(folder / "beta_fit.npz", beta=np.zeros((2, 3)))  # other bundle arrays: not baselines
    if version_file:
        (folder / version_file).write_text(json.dumps({"perturbo_version": version}))
    return folder


def test_bundle_reads_baseline_and_provenance(tmp_path):
    bundle = read_perturbo_bundle(_write_bundle(tmp_path / "fit"))
    assert bundle.n_genes == 3
    assert list(bundle.gene_ids) == GENES
    assert list(bundle.gene_symbols) == GENES and not bundle.has_gene_symbols
    assert bundle.perturbo_version == "2.0.0rc13" and bundle.matches_pinned_version
    assert bundle.version_source == "crt_metadata.json"
    assert bundle.n_fit_cells == 7
    assert bundle.batch_covariate == "gem_group"
    assert bundle.source_file == "screen.h5ad"
    assert "PerTurbo 2.0.0rc13" in describe_bundle(bundle)


def test_bundle_is_found_by_any_path_inside_it(tmp_path):
    folder = _write_bundle(tmp_path / "fit")
    for path in (folder, folder / "metadata.json", folder / "control_fit.npz"):
        assert read_perturbo_bundle(path).path == folder.resolve()


def test_gene_symbols_file_supplies_display_names(tmp_path):
    folder = _write_bundle(tmp_path / "fit")
    (folder / "gene_symbols.csv").write_text("gene_id,gene_symbol\nENSG1,GATA1\nENSG2,\n")
    bundle = read_perturbo_bundle(folder)
    assert bundle.has_gene_symbols
    assert list(bundle.gene_symbols) == ["GATA1", "ENSG2", "ENSG3"]


def test_bundle_without_recorded_version_is_refused(tmp_path):
    folder = _write_bundle(tmp_path / "fit", version_file=None)
    with pytest.raises(ValueError, match="PerTurbo version"):
        read_perturbo_bundle(folder)


def test_other_version_is_read_but_flagged(tmp_path):
    bundle = read_perturbo_bundle(_write_bundle(tmp_path / "fit", version="2.0.0rc11",
                                                version_file="provenance.json"))
    assert bundle.perturbo_version == "2.0.0rc11" and not bundle.matches_pinned_version


@pytest.mark.parametrize("change, message", [
    ({"producer": "cortado"}, "not written by PerTurbo"),
    ({"bundle_format": "full"}, "Unsupported bundle format"),
    ({"bundle_version": 1}, "Unsupported bundle version"),
    ({"size_factor_mode": "fitted"}, "observed size factors"),
    ({"gene_names": ["ENSG1", "ENSG1", "ENSG3"]}, "unique"),
    ({"gene_names": ["ENSG1", "ENSG2"]}, "lists 2 genes"),
])
def test_invalid_bundles_give_readable_errors(tmp_path, change, message):
    folder = _write_bundle(tmp_path / "fit", extra=change)
    with pytest.raises(ValueError, match=message):
        read_perturbo_bundle(folder)


def test_nonpositive_theta_is_refused(tmp_path):
    with pytest.raises(ValueError, match="non-positive theta"):
        read_perturbo_bundle(_write_bundle(tmp_path / "fit", theta=(2.0, 0.0, 4.0)))


def test_catalog_and_reference_data_accept_bundles(tmp_path):
    folder = _write_bundle(tmp_path / "jobs" / "fit")
    np.savez(tmp_path / "jobs" / "legacy.npz", beta_0=np.zeros(2), theta=np.ones(2),
             gene_names=np.asarray(["a", "b"], dtype=str))
    found = discover_baselines(tmp_path / "jobs")
    assert folder in found and (tmp_path / "jobs" / "legacy.npz") in found
    assert not any(p.name == "beta_fit.npz" for p in found)
    info = validate_baseline(folder)
    assert info.kind == "perturbo_bundle" and info.perturbo_version == "2.0.0rc13"
    arrays = baseline_arrays(folder)
    assert list(arrays["gene_ids"]) == GENES
    assert reference_depth_counts(folder) == pytest.approx(8.0)
