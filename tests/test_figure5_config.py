"""The paper's worked example as one configuration (configs/figure5.json; Luca's checklist point 7): it names the fit it
needs, gives the designs of Figure 5, and the app's defaults come from it."""
from __future__ import annotations

import json

import pytest

from utils_analysis import design as design_model
from utils_analysis import fig6
from utils_analysis import figure5_example as fx

ART = fx.ARTIFACTS
needs_artifacts = pytest.mark.skipif(not fig6.available(ART), reason="screen-design artifacts not present")


def test_config_loads_and_names_the_bundled_fit():
    cfg = fx.load("figure5")
    assert cfg["cis"]["element"] == "chr1.11573_top_two" and cfg["trans"]["tf"] == "GATA1"
    assert cfg["cis"]["effect_percent"] == 35 and cfg["trans"]["effect_percent"] == 20 and cfg["target_power"] == 0.8
    assert fx.verify_baseline(cfg)["perturbo_commit"] == "39462f979dec11e6b4bdfbb63e079ea0e1d7fc80"
    prov = fx.provenance(cfg)
    assert prov["config"] == "figure5" and len(prov["config_sha256"]) == 64


def test_a_different_fit_is_refused():
    cfg = fx.load("figure5")
    cfg["baseline"]["source_fit_sha256"] = "0" * 64
    with pytest.raises(fx.ConfigError, match="source_fit_sha256"):
        fx.verify_baseline(cfg)
    # nothing to compare against is not a pass (Luca's "Verify inputs")
    cfg = fx.load("figure5")
    cfg["baseline"]["perturbo_commit"] = None
    with pytest.raises(fx.ConfigError, match="records no perturbo_commit"):
        fx.verify_baseline(cfg)


def test_load_returns_a_fresh_copy():
    a = fx.load("figure5")
    a["cis"]["element"] = "changed"
    assert fx.load("figure5")["cis"]["element"] == "chr1.11573_top_two"


@needs_artifacts
def test_designs_are_those_of_figure5():
    d = fx.all_designs(fx.load("figure5"))
    rec = d["screen"]["recommended"]
    assert (rec["cells"], rec["depth"], rec["cost"]) == (500, 2.0, pytest.approx(47575.58, abs=0.01))
    assert rec["power"] == pytest.approx(0.8206, abs=1e-4)
    assert d["screen"]["original_grid"] == (500, 1.0) and d["screen"]["original_cells"] == pytest.approx(473.4, abs=0.1)
    assert d["cis"] == {"original": (350, 1.0), "recommended": (370, 2.0)}
    assert d["trans"] == {"original": (664, 1.0), "recommended": (701, 2.0)}


@needs_artifacts
def test_effect_that_was_not_simulated_is_refused():
    cfg = fx.load("figure5")
    cfg["screen_design"]["effect_percent"] = 20
    with pytest.raises(fx.ConfigError, match="not the simulated effect"):
        fx.screen_designs(cfg, fig6.load(ART))


@needs_artifacts
def test_app_defaults_come_from_the_config():
    from utils_analysis import engines
    cfg = fx.load("figure5")
    assert engines.DEFAULT_CIS_EFFECT == cfg["cis"]["effect_percent"] == engines.default_effect_percent("Gasperini")
    assert engines.DEFAULT_TRANS_EFFECT == cfg["trans"]["effect_percent"]
    assert engines.EXAMPLE["cis"]["element"] == cfg["cis"]["element"]
    # the app's computed starting budget (other screens) agrees with the configured one for the example screen
    data = fig6.load(ART)
    screen = cfg["screen_design"]["screen"]
    ref = fig6.reference_screen(data["provenance"], screen)
    from utils_analysis import cost as cost_model
    costed = cost_model.design_costs(design_model.design_grid(data, screen), n_units=int(ref["n_units"]),
                                     units_per_cell=float(round(ref["units_per_cell_mean"], 1)), params=cost_model.CostParameters())
    assert design_model.default_budget(costed) == cfg["screen_design"]["budget_usd"]


def test_config_file_is_plain_json():
    raw = json.loads((fx.CONFIGS / "figure5.json").read_text())
    assert "abs_path" not in raw["baseline"]          # resolved at load time, not stored
