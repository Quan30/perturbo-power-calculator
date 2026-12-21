"""Load the slow parts once, in the background, when the app starts (1 Dec feedback: first page opens took ~1 min).

On the cluster's shared disk, the first import of scikit-learn, SciPy and Plotly and the first read of the large
artifacts take most of a minute. A daemon thread, started once per server process, imports them, builds both
power models and reads the bundled data files, so pages are ready by the time a user opens them. Nothing here
changes a result; failures are ignored (the pages then load as before).
"""
from __future__ import annotations

import os
import threading
from pathlib import Path

_APP_ROOT = Path(__file__).resolve().parents[1]
_started = False
_lock = threading.Lock()


def start() -> None:
    global _started
    if os.environ.get("PYTEST_CURRENT_TEST"):     # tests load what they need themselves
        return
    with _lock:
        if _started:
            return
        _started = True
    threading.Thread(target=_warm, name="calculator-warmup", daemon=True).start()


def _warm() -> None:
    try:
        import plotly.graph_objects as go
        import scipy.stats  # noqa: F401
        import sklearn.ensemble  # noqa: F401
        go.Figure(go.Scatter(x=[0], y=[0])).to_dict()           # builds Plotly's templates once
        from utils_analysis.engines import default_engine
        for family in ("gasperini", "replogle"):
            model = default_engine(family)
            for lfc in (-0.288, 0.223):                           # builds both directions' smoothed tables
                model.power(1.0, 200, lfc, 1.0)
        for folder in (_APP_ROOT / "artifacts", _APP_ROOT / "baselines"):
            for path in folder.rglob("*"):
                if path.is_file() and path.stat().st_size < 500e6:
                    with path.open("rb") as handle:               # pulls the file into the OS cache
                        while handle.read(1 << 24):
                            pass
    except Exception:  # noqa: BLE001 - warm-up only; pages load normally without it
        pass
