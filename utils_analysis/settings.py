"""Environment settings of the calculator.

Each setting is read from ``PERTURBO_CALC_<NAME>``; the earlier name ``CORTADO_<NAME>`` (from before the calculator
used PerTurbo's released package) still works as a fallback, so existing launch scripts keep running.
"""
from __future__ import annotations

import os

PREFIX, LEGACY_PREFIX = "PERTURBO_CALC_", "CORTADO_"


def env(name: str, default: str | None = None) -> str | None:
    """The value of PERTURBO_CALC_<name>, else of the legacy CORTADO_<name>, else ``default``."""
    for key in (PREFIX + name, LEGACY_PREFIX + name):
        if key in os.environ:
            return os.environ[key]
    return default
