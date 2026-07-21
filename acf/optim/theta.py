"""The learnable parameter vector theta and its geometry (Assumption 4.1).

Per the Issue-14 correction, the utility mixture weights lambda are NOT part of
theta. theta = (w1..w5, tau_cit, tau_nov, theta_delta, tau_eth, tau_safe).

The domain is a product Theta = Delta^4_w x [box], with the scoring weights on
the probability simplex and the thresholds in a box; the projection is
block-wise (simplex projection on w, clip on thresholds). See projection.py.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

# Coordinate layout. Order is fixed at design time.
WEIGHT_KEYS = ["w_cit", "w_rec", "w_kw", "w_jour", "w_agent"]  # sum to 1 (simplex)
THRESH_KEYS = ["tau_cit", "tau_nov", "theta_delta", "tau_eth", "tau_safe"]  # box
ALL_KEYS = WEIGHT_KEYS + THRESH_KEYS

# Box bounds for the threshold block (theta_min, theta_max) per coordinate.
# theta_delta has a strictly positive floor delta_min > 0 (Assumption 4.4).
BOX_BOUNDS: Dict[str, Tuple[float, float]] = {
    "tau_cit": (0.0, 1.0),
    "tau_nov": (0.0, 1.0),
    "theta_delta": (0.05, 0.80),   # delta_min = 0.05 > 0 by default
    "tau_eth": (0.0, 1.0),
    "tau_safe": (0.0, 1.0),
}


@dataclass
class ThetaVec:
    """A point in Theta, addressable by name or as a flat numpy vector."""

    values: np.ndarray  # shape (10,), order == ALL_KEYS

    @classmethod
    def default(cls) -> "ThetaVec":
        w = np.full(len(WEIGHT_KEYS), 1.0 / len(WEIGHT_KEYS))
        thr = np.array([0.5, 0.5, 0.2, 0.5, 0.5])  # sensible starting thresholds
        return cls(np.concatenate([w, thr]))

    def __getitem__(self, key: str) -> float:
        return float(self.values[ALL_KEYS.index(key)])

    def weights(self) -> np.ndarray:
        return self.values[: len(WEIGHT_KEYS)]

    def thresholds(self) -> np.ndarray:
        return self.values[len(WEIGHT_KEYS):]

    def copy(self) -> "ThetaVec":
        return ThetaVec(self.values.copy())

    def perturbed(self, coord: int, h: float) -> "ThetaVec":
        v = self.values.copy()
        v[coord] += h
        return ThetaVec(v)

    def as_list(self) -> List[float]:
        return [float(x) for x in self.values]

    @property
    def dim(self) -> int:
        return len(ALL_KEYS)
