from pathlib import Path


def test_retired_cortado_artifact_is_no_longer_shipped():
    """Audit H6: the cortado-era Analysis 3 table (Wald z, not the PerTurbo CRT) is retired."""
    assert not (Path(__file__).resolve().parent.parent / "artifacts" / "analysis3_pair_power.parquet").exists()


def test_rc11_design_grids_are_no_longer_shipped():
    """Luca's Figure 5 checklist ("Verify inputs"): no fallback to rc11; the old design grids are gone."""
    base = Path(__file__).resolve().parent.parent / "artifacts"
    assert not list(base.glob("*rc11*"))


def test_a_missing_training_table_is_an_error_not_a_fallback(tmp_path, monkeypatch):
    import shutil

    import pytest

    from utils_analysis import engines
    monkeypatch.setenv("PERTURBO_CALC_" + engines.ENV_GASPERINI, str(tmp_path / "missing.parquet"))
    with pytest.raises(FileNotFoundError, match="training table is missing"):
        engines.pairs_path("gasperini")
    # a table without its provenance record is used but flagged as unverified
    own = tmp_path / "my_pairs.parquet"
    shutil.copy(engines._ARTIFACTS / engines.ENGINE_TABLES["gasperini"], own)
    monkeypatch.setenv("PERTURBO_CALC_" + engines.ENV_GASPERINI, str(own))
    assert engines.engine_provenance("gasperini")["perturbo"].startswith("unverified")
    monkeypatch.delenv("PERTURBO_CALC_" + engines.ENV_GASPERINI)
    assert "rc12" in engines.pairs_path("gasperini").name
