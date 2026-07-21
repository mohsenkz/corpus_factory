"""Finite-difference gradient estimator with CRN replay (Section 4.3.1).

The MAPE-K Agent estimates grad U-tilde(theta) by finite differences over a
minibatch of held-out tasks (Definition 4.4). Per Issue-15, a perturbed corpus
C(theta + h e_l) is obtained by REPLAYING the logged candidate stream and cached
scores under perturbed theta, reusing the logged gate uniforms u_j (common
random numbers) -- no new pipeline run, no new T5 calls.

Provided here:
  * finite_difference_gradient: eq. (18), given a utility oracle U-hat(theta).
  * optimal_step: h* = sqrt(2 Delta / L)  (eq. 20).
  * bias_bound / variance_bound: eps_b and sigma_g^2 in terms of (L, Delta, h, k, m).
  * lipschitz_bound: the analytic L bound of eq. (16).
"""

from __future__ import annotations

import math
from typing import Callable, List

import numpy as np

from ..gates.base_gate import Gate
from .theta import ThetaVec


# U-hat oracle signature: given a theta, return a per-task utility vector on the
# provided minibatch (values in [0,1]). Implementations replay the corpus under
# theta with CRN gate draws.
UtilityOracle = Callable[[ThetaVec, List[int]], np.ndarray]


def finite_difference_gradient(
    theta: ThetaVec,
    minibatch_task_ids: List[int],
    oracle: UtilityOracle,
    h: float,
) -> np.ndarray:
    """Coordinate-wise forward finite differences, eq. (18).

    g_hat^(l) = (1/m) sum_i [ U-hat(C(theta + h e_l), tau_i) - U-hat(C(theta), tau_i) ] / h
    """
    base = oracle(theta, minibatch_task_ids)  # shape (m,)
    g = np.zeros(theta.dim)
    for l in range(theta.dim):
        pert = oracle(theta.perturbed(l, h), minibatch_task_ids)
        g[l] = float(np.mean(pert - base) / h)
    return g


def optimal_step(delta: float, L: float) -> float:
    """h* = sqrt(2 Delta / L) (eq. 20)."""
    if L <= 0:
        return 1e-3
    return math.sqrt(2.0 * max(delta, 1e-12) / L)


def bias_bound(L: float, h: float, delta: float, k: int) -> float:
    """eps_b <= L h sqrt(k) / 2 + Delta sqrt(k) / h (eq. 20)."""
    return L * h * math.sqrt(k) / 2.0 + delta * math.sqrt(k) / h


def variance_bound(k: int, m: int, h: float) -> float:
    """sigma_g^2 <= k / (m h^2)  (Corollary 4.11)."""
    return k / (m * h * h)


def lipschitz_bound(gates: List[Gate], n_max: int, j_theta: List[int]) -> float:
    """Analytic L bound, eq. (16): L <= (n_max/4) sum_{j in J_theta} F_j^2 / T_j^2."""
    total = 0.0
    for g in gates:
        if g.index in j_theta:
            total += (g.feature_norm_bound() ** 2) / (g.temperature ** 2)
    return (n_max / 4.0) * total
