"""Run records name the code that actually ran, not the version written in the input fit (Luca's checklist, point 3)."""
from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

from utils_analysis import runtime_identity as rid

ROOT = Path(__file__).resolve().parents[1]
TUTORIAL_FIT = ROOT / "tests" / "data" / "rc13_tutorial_gasperini_fitted.h5mu"
RC13_CLI = Path("<conda_env:perturbo-rc13-pr63>/bin/perturbo")
has_perturbo = pytest.mark.skipif(importlib.util.find_spec("perturbo") is None, reason="perturbo not installed")

RC12 = {"version": "2.0.0rc12", "commit": "503a97a75d6569358e6b96f63e4670e44ad81d65"}
RC13 = {"version": "2.0.0rc13", "commit": "39462f979dec11e6b4bdfbb63e079ea0e1d7fc80"}


def test_fit_and_cli_of_different_versions_are_refused():
    with pytest.raises(rid.VersionMismatch) as err:
        rid.check_versions(fit=RC13, simulator=RC13, cli=RC12)
    assert "2.0.0rc13" in str(err.value) and "2.0.0rc12" in str(err.value)


def test_same_version_but_different_commit_is_refused():
    with pytest.raises(rid.VersionMismatch, match="simulator"):
        rid.check_versions(fit={"version": "2.0.0rc13"}, simulator=RC13, cli={**RC13, "commit": "a858d07" + "0" * 33})


def test_unknown_version_is_refused():
    with pytest.raises(rid.VersionMismatch, match="cli: version unknown"):
        rid.check_versions(fit=RC13, simulator=RC13, cli={"version": None, "error": "CLI not found"})


def test_allowed_mismatch_is_recorded_not_hidden():
    check = rid.check_versions(fit=RC13, simulator=RC12, cli=RC12, allow_mismatch="rc12 runtime on an rc13 fit, for comparison")
    assert check["consistent"] is False and check["allowed_because"].startswith("rc12 runtime")
    assert any("fit 2.0.0rc13" in d and "2.0.0rc12" in d for d in check["differences"])
    line = rid.describe(RC13, RC12, RC12)
    assert line == "fit PerTurbo 2.0.0rc13 (39462f9); simulator PerTurbo 2.0.0rc12 (503a97a); CLI PerTurbo 2.0.0rc12 (503a97a)"


def test_wheels_are_told_apart_by_their_checksum():
    wheel = {"version": "2.0.0rc13", "commit": None, "archive_sha256": "3032734b" + "0" * 56}
    other = {**wheel, "archive_sha256": "ffffffff" + "0" * 56}
    with pytest.raises(rid.VersionMismatch, match="wheel 3032734b"):
        rid.check_versions(fit={"version": "2.0.0rc13"}, simulator=wheel, cli=other)
    assert rid.describe(RC13 | {"commit": None, "archive_sha256": wheel["archive_sha256"]}, wheel, wheel).endswith(
        "CLI PerTurbo 2.0.0rc13 (wheel 3032734)")


def test_matching_parts_pass_and_are_verified():
    check = rid.check_versions(fit=RC13, simulator=RC13, cli=RC13)
    assert check["consistent"] is True and check["verified"] is True and check["unverified"] == []
    assert "UNVERIFIED" not in rid.describe(RC13, RC13, RC13)


def test_same_version_with_incomparable_builds_is_flagged_not_passed():
    """Luca's Figure 5 checklist ("Verify inputs"): a fit built at a Git commit and a runtime installed from the PyPI
    wheel share a version but cannot be compared; that is recorded as unverified, not as the same build."""
    wheel = {"version": "2.0.0rc13", "commit": None, "archive_sha256": "3032734b" + "0" * 56}
    check = rid.check_versions(fit=RC13, simulator=wheel, cli=wheel)          # the manuscript fits + the PyPI install
    assert check["consistent"] is True and check["verified"] is False
    assert len(check["unverified"]) == 2 and all("builds not comparable" in u for u in check["unverified"])
    assert rid.compare(wheel, wheel) == "same" and rid.compare(RC13, wheel) == "unverified"
    assert rid.compare({"version": "2.0.0rc13"}, {"version": "2.0.0rc13"}) == "unverified"
    line = rid.describe(RC13, wheel, wheel)
    assert line.endswith("[UNVERIFIED: same version, builds not comparable for fit/simulator, fit/CLI]")
    # a real difference still stops the run, even when another pair is only unverified
    with pytest.raises(rid.VersionMismatch):
        rid.check_versions(fit={"version": "2.0.0rc13"}, simulator=wheel, cli=RC12)


@has_perturbo
def test_python_package_reports_this_environment():
    import importlib.metadata as m
    ident = rid.python_package(sys.executable)
    assert ident["version"] == m.version("perturbo") and Path(ident["location"]).is_dir()


@has_perturbo
def test_cli_identity_follows_the_cli_interpreter(tmp_path):
    cli = tmp_path / "perturbo"
    cli.write_text(f"#!{sys.executable}\nprint('fake')\n")
    cli.chmod(0o755)
    ident = rid.cli_identity(cli)
    assert ident["executable"] == str(cli.resolve()) and ident["version"] == rid.python_package(sys.executable)["version"]
    assert rid.cli_identity(tmp_path / "missing")["version"] is None


@pytest.mark.skipif(not RC13_CLI.exists(), reason="no rc13 environment on this machine")
def test_cli_in_another_environment_is_identified():
    ident = rid.cli_identity(RC13_CLI)
    assert ident["version"] == "2.0.0rc13" and ident["python"] != sys.executable


def test_log_first_line_is_checked(tmp_path):
    cli = {"version": "2.0.0rc12", "location": str(tmp_path)}
    log = tmp_path / "perturbo.log"
    log.write_text(f"[perturbo] perturbo 2.0.0rc12 running from {tmp_path}\n[perturbo] Reading input\n")
    assert rid.log_line_matches(log, cli)
    assert not rid.log_line_matches(log, {**cli, "version": "2.0.0rc13"})
    assert not rid.log_line_matches(log, {**cli, "location": "/elsewhere"})


def test_calculator_commit_is_recorded():
    ident = rid.calculator_identity(ROOT)
    assert ident["commit"] is None or len(ident["commit"]) == 40


@has_perturbo
def test_simulate_screen_stops_when_the_fit_is_another_release(tmp_path):
    """The rc13 tutorial fit in an environment with another PerTurbo: stop before simulating, naming both versions."""
    from utils_analysis.perturbo_fitted import read_fitted
    if read_fitted(TUTORIAL_FIT).perturbo_version == rid.python_package(sys.executable)["version"]:
        pytest.skip("this environment runs the fit's own PerTurbo")
    pairs = tmp_path / "pairs.csv"
    pairs.write_text("element,gene\n")
    result = subprocess.run([sys.executable, str(ROOT / "scripts" / "simulate_screen.py"), "--fitted", str(TUTORIAL_FIT),
                             "--pairs", str(pairs), "--out", str(tmp_path / "out"), "--perturbo", str(Path(sys.executable).parent / "perturbo")],
                            capture_output=True, text=True, timeout=600)
    assert result.returncode != 0
    assert "PerTurbo versions differ" in result.stderr and "2.0.0rc13" in result.stderr
    assert not (tmp_path / "out" / "run" / "spec.json").exists()          # nothing was simulated
