"""Baseline fits run the released PerTurbo CLI (audit H7, M1, L5); nothing is hand-built."""
import json
from types import SimpleNamespace

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from scripts import fit_baseline


@pytest.fixture(autouse=True)
def _fake_cli(monkeypatch):
    monkeypatch.setattr(fit_baseline, "perturbo_executable", lambda: "perturbo")
    monkeypatch.setattr(fit_baseline, "require_model_package", lambda: None)


def _value(command, flag):
    return command[command.index(flag) + 1]


def test_cli_command_uses_production_settings_and_every_control_cell(tmp_path):
    gas = fit_baseline.build_command("gasperini", tmp_path / "in.h5mu", tmp_path / "bundle", {})
    assert _value(gas, "--max-control-cells") == fit_baseline.EVERY_CELL
    assert _value(gas, "--batch-covariate") == "prep_batch" and "percent_mito" in gas
    assert _value(gas, "--crt-pool") == "all-cells" and "--crt-only" in gas and "--save-model-params" in gas
    assert _value(gas, "--size-factor-mode") == "observed"
    rep = fit_baseline.build_command("replogle", tmp_path / "in.h5ad", tmp_path / "bundle", {"steps": "800"})
    assert _value(rep, "--batch-covariate") == "gem_group" and _value(rep, "--crt-pool") == "control-anchored"
    assert _value(rep, "--num-steps-control") == "800" and _value(rep, "--num-steps-betas") == "300"
    assert not any("winsor" in flag or "clip" in flag for flag in gas + rep)


def test_covariates_missing_from_the_screen_are_left_out(tmp_path):
    columns = {"gene_transcript", "UMI_count"}
    rep = fit_baseline.build_command("replogle", tmp_path / "in.h5ad", tmp_path / "b", {}, columns)
    assert "--batch-covariate" not in rep
    gas = fit_baseline.build_command("gasperini", tmp_path / "in.h5mu", tmp_path / "b", {}, {"total_umis", "prep_batch"})
    assert _value(gas, "--continuous-covariates") == "total_umis" and "percent_mito" not in gas
    assert _value(gas, "--batch-covariate") == "prep_batch" and _value(gas, "--crt-pool") == "all-cells"


def _custom_source(tmp_path):
    source = tmp_path / "custom.h5ad"
    ad.AnnData(
        X=np.array([[1, 2], [4, 5], [2, 3], [0, 7]], dtype=np.float32),
        obs=pd.DataFrame({"guide": ["NTC", "OTHER", "NTC", "non-targeting-like"], "total": [3, 9, 5, 7]},
                         index=["c1", "c2", "c3", "c4"]),
        var=pd.DataFrame({"gene_id": ["ENSG1", "ENSG2"], "symbol": ["A", "B"]}, index=["v1", "v2"]),
    ).write_h5ad(source)
    return source, {"perturbation_column": "guide", "control_value": "NTC", "control_match": "exact",
                    "gene_id_column": "gene_id", "gene_symbol_column": "symbol", "total_counts_column": "total"}


def test_custom_input_keeps_counts_and_relabels_controls(tmp_path):
    source, options = _custom_source(tmp_path)
    out = fit_baseline.write_custom_input(source, options, tmp_path / "custom_input.h5ad")
    written = ad.read_h5ad(out)
    assert np.array_equal(written.X.toarray(), np.array([[1, 2], [4, 5], [2, 3], [0, 7]]))
    assert written.obs["perturbation"].astype(str).tolist() == [
        "non-targeting", "OTHER", "non-targeting", "label_non-targeting-like"]
    assert written.obs["library_size"].tolist() == [3, 9, 5, 7]
    assert list(written.var_names) == ["ENSG1", "ENSG2"] and written.var["gene_name"].tolist() == ["A", "B"]


def test_fit_runs_cli_then_sidecars_and_validates_the_bundle(tmp_path, monkeypatch):
    source, options = _custom_source(tmp_path)
    calls = []

    def runner(command, **kwargs):
        calls.append(command)
        if command[0] == "perturbo":
            bundle = tmp_path / "job" / "bundle"
            (bundle / "metadata.json").write_text(json.dumps({
                "producer": "perturbo", "bundle_format": "light_model_params", "bundle_version": 2,
                "size_factor_mode": "observed", "gene_names": ["ENSG1", "ENSG2"]}))
            np.savez(bundle / "control_fit.npz", beta_0=[0.0, 1.0], theta=[2.0, 3.0], size_factors=np.zeros(4))
            (bundle / "crt_metadata.json").write_text(json.dumps({"perturbo_version": "2.0.0rc13"}))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(fit_baseline, "write_provenance", lambda bundle, **kw: (bundle / "provenance.json").write_text("{}"))
    bundle = fit_baseline.fit("custom", source, tmp_path / "job", options, runner=runner)
    assert bundle == tmp_path / "job" / "bundle"
    assert calls[0][0] == "perturbo" and _value(calls[0], "--input").endswith("custom_input.h5ad")
    assert [c[1].rsplit("/", 1)[-1] for c in calls[1:]] == ["write_expression_reference.py", "write_gene_symbols.py"]


def test_failed_cli_run_is_reported(tmp_path, monkeypatch):
    monkeypatch.setattr(fit_baseline, "write_provenance", lambda bundle, **kw: None)
    with pytest.raises(RuntimeError, match="status 3"):
        fit_baseline.fit("replogle", tmp_path / "screen.h5ad", tmp_path / "job", {},
                         runner=lambda command, **kw: SimpleNamespace(returncode=3))
