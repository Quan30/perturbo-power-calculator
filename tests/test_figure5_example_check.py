"""The vignette-vs-figure table check fails on empty tables, missing columns and key-only comparisons (Luca, 16 Dec)."""
import importlib.util
import subprocess
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("check_figure5_example", ROOT / "scripts/figure5/check_figure5_example.py")
check = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(check)


def _t(**cols):
    return pd.DataFrame(cols)


def test_equal_tables_pass_and_a_changed_value_fails():
    v = _t(k=[1, 2], x=[0.5, 0.25], s=["a", "b"])
    ok, msg = check.compare(v.copy(), v.copy(), ["k"], None)
    assert ok and "2 rows, 2 columns" in msg
    ok, msg = check.compare(v.copy(), v.assign(x=[0.5, 0.3]), ["k"], None)
    assert not ok and "differ: ['x']" in msg


def test_key_only_empty_and_missing_columns_fail():
    keys_only = _t(k=list(range(42)))
    ok, msg = check.compare(keys_only.copy(), keys_only.copy(), ["k"], None)
    assert not ok and "no result column" in msg
    ok, msg = check.compare(_t(k=[1], x=[0.1]), _t(k=[1], y=[0.1]), ["k"], None)   # no shared result column
    assert not ok and "no result column" in msg
    ok, msg = check.compare(_t(k=[], x=[]), _t(k=[], x=[]), ["k"], None)
    assert not ok and "empty table" in msg
    ok, msg = check.compare(_t(k=[1], x=[0.1]), _t(k=[1], x=[0.1]), ["k"], ["x", "cost"])
    assert not ok and "listed columns missing: ['cost']" in msg


def test_run_figure5_refuses_a_used_folder(tmp_path):
    (tmp_path / "old.csv").write_text("stale")
    run = subprocess.run(["bash", str(ROOT / "scripts/vignettes/run_figure5.sh"), str(tmp_path)],
                         capture_output=True, text=True, env={"PYTHON": "false", "PATH": "/usr/bin:/bin"})
    assert run.returncode == 2 and "is not empty" in run.stderr
