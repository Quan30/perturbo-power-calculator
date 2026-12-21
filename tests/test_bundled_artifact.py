from pathlib import Path

from utils_analysis.analysis3 import load_analysis3_artifact


def test_retired_cortado_artifact_is_no_longer_shipped():
    """Audit H6: the cortado-era Analysis 3 table (Wald z, not the PerTurbo CRT) is retired."""
    assert not (Path(__file__).resolve().parent.parent / "artifacts" / "analysis3_pair_power.parquet").exists()


def test_rc11_design_grid_artifacts_and_companions_are_bundled():
    import pandas as pd

    base = Path(__file__).resolve().parent.parent / "artifacts"
    for stem, cells in [("analysis3_gasperini_like_rc11", {100, 200, 500, 1000, 2000}),
                        ("analysis3_replogle_like_rc11", {25, 50, 100, 200, 400})]:
        frame = load_analysis3_artifact(base / f"{stem}.parquet")
        assert len(frame) == 90 and set(frame["direction"]) == {"decrease", "increase"}
        assert set(frame["cells_per_guide"]) == cells
        assert (base / f"{stem}_pairs.parquet").is_file()
        assert {"detection_rule", "fpr_p05"} <= set(pd.read_csv(base / f"{stem}_calibration.csv").columns)
