"""Expected value in R (section 7 of the brief)."""
from __future__ import annotations

import numpy as np


def expected_value(P: np.ndarray, avg_timeout_r: float, cost_r) -> np.ndarray:
    """EV_R = 2*p_target - 1*p_stop + p_timeout * avg_timeout_R - cost_r.

    ``avg_timeout_r`` is the mean ``r_realized`` of the timeout trades in the training window;
    ``cost_r`` is the per-trade round-trip cost in R (a scalar or one value per row).
    """
    P = np.asarray(P, dtype=float)
    return 2.0 * P[:, 0] - 1.0 * P[:, 1] + P[:, 2] * float(avg_timeout_r) - np.asarray(cost_r, dtype=float)
