from __future__ import annotations

import numpy as np


def percent_decrease_to_lfc(percent):
    values = np.asarray(percent, dtype=float)
    if np.any(~np.isfinite(values)) or np.any(values < 0) or np.any(values >= 100):
        raise ValueError("Percent decrease must be finite and in [0, 100).")
    return np.log1p(-values / 100.0)


def percent_change_to_lfc(percent: float, direction: str) -> float:
    if not np.isfinite(percent) or not 0 < percent < 100 or direction not in {"increase", "decrease"}:
        raise ValueError("effect must be in (0,100) and direction increase/decrease")
    return float(np.log1p(percent / 100 if direction == "increase" else -percent / 100))
