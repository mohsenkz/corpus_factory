"""MAPE-K parameter optimizer (Section 4.4, corrected).

Monitor:  read held-out utilities on a random task minibatch (Def. 4.4).
Analyze:  finite-difference gradient with CRN replay (eq. 18).
Plan/Exec: constant-step projected SGD, theta_{t+1} = Pi_Theta(theta_t + eta g_t),
           eta <= 1/(2L)  (eq. 25).

Convergence is measured in the gradient-mapping metric (Def. 4.6):
    G_eta(theta) = (1/eta) ( Pi_Theta(theta + eta grad U-tilde(theta)) - theta ),
whose squared norm is the stationarity certificate of Theorem 4.10.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional

import numpy as np

from ..core.provenance import ProvenanceLog
from .finite_diff import UtilityOracle, finite_difference_gradient, optimal_step
from .projection import project
from .theta import ThetaVec


@dataclass
class MapekConfig:
    L: float                 # Lipschitz constant (measured or analytic bound)
    delta: float             # LLM-oracle error Delta (for h*)
    minibatch_size: int = 8
    step_size: Optional[float] = None   # eta; default 1/(2L)
    fd_step: Optional[float] = None     # h; default h* = sqrt(2 Delta / L)

    def eta(self) -> float:
        return self.step_size if self.step_size is not None else 1.0 / (2.0 * self.L)

    def h(self) -> float:
        return self.fd_step if self.fd_step is not None else optimal_step(self.delta, self.L)


class MapekOptimizer:
    def __init__(self, cfg: MapekConfig, oracle: UtilityOracle,
                 sample_minibatch: Callable[[int], List[int]]):
        self.cfg = cfg
        self.oracle = oracle
        self.sample_minibatch = sample_minibatch  # draws m task ids (random task sampling)

    def step(self, theta: ThetaVec, iteration: int, prov: ProvenanceLog) -> ThetaVec:
        eta, h = self.cfg.eta(), self.cfg.h()
        batch = self.sample_minibatch(self.cfg.minibatch_size)
        utils = self.oracle(theta, batch)
        g = finite_difference_gradient(theta, batch, self.oracle, h)
        theta_next = project(ThetaVec(theta.values + eta * g))
        prov.emit_gradient_step(iteration, theta.as_list(), list(g),
                                list(batch), [float(x) for x in utils], eta)
        return theta_next

    def gradient_mapping(self, theta: ThetaVec, grad: np.ndarray) -> np.ndarray:
        """G_eta(theta) for a supplied (exact or estimated) gradient (Def. 4.6)."""
        eta = self.cfg.eta()
        moved = project(ThetaVec(theta.values + eta * grad))
        return (moved.values - theta.values) / eta
