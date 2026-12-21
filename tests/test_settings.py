"""Environment settings: PERTURBO_CALC_<NAME>, with the earlier CORTADO_<NAME> as a fallback."""
import subprocess
from pathlib import Path

from utils_analysis.settings import env

ROOT = Path(__file__).resolve().parents[1]


def test_new_name_wins_then_legacy_then_default(monkeypatch):
    monkeypatch.delenv("PERTURBO_CALC_DATA_ROOT", raising=False)
    monkeypatch.delenv("CORTADO_DATA_ROOT", raising=False)
    assert env("DATA_ROOT", "baselines") == "baselines"
    monkeypatch.setenv("CORTADO_DATA_ROOT", "/old")
    assert env("DATA_ROOT", "baselines") == "/old"
    monkeypatch.setenv("PERTURBO_CALC_DATA_ROOT", "/new")
    assert env("DATA_ROOT", "baselines") == "/new"


def test_run_app_exports_the_new_names_and_honours_the_old_ones():
    script = (ROOT / "run_app.sh").read_text().split("exec python")[0] + 'echo "$PERTURBO_CALC_DATA_ROOT|$PERTURBO_CALC_GASPERINI_BASELINE"\n'
    out = subprocess.run(["bash", "-c", script], capture_output=True, text=True, env={"CORTADO_DATA_ROOT": "/old", "PATH": "/usr/bin:/bin"},
                         cwd=ROOT).stdout.strip().splitlines()[-1]
    data_root, gasperini = out.split("|")
    assert data_root == "/old" and gasperini.endswith("baselines/gasperini_atscale_rc13")
