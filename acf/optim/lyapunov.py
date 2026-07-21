"""Lyapunov function and predicted equilibrium (Section 4.6, corrected).

V(x_t) = alpha * E(C_t, theta_t)
       + beta  * ( R(C_t) - R*_eff )_+        <-- hinge form (Issue-19)
       + gamma * D(theta_t)

with the reviewer-error-adjusted diversity equilibrium (Issues 5, 6):
    R*_eff = [ 1 - (1 - eps_r) * theta_delta^2 / 4 ] * (1 - 1/n_max).

The predicted equilibrium size is 2b/kappa, with b and kappa from the corrected
Theorem 4.19:
    kappa = min(alpha c_E, beta c_R, gamma mu eta) / max(alpha, beta, gamma)
    b     = alpha * eps_r / q_min
          + beta  * nu_bar
          + gamma * eta^2 * G^2
          + 2 gamma * eta * eps_b * D_Theta
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np

from ..core.paper_info import PaperInfo
from .theta import ThetaVec


# ---- Lyapunov terms ----

def gate_violation_fraction(
    corpus: List[PaperInfo], violates: List[bool]
) -> float:
    """E(C_t, theta_t): fraction of corpus docs violating gates at theta_t (eq. 36)."""
    if not corpus:
        return 0.0
    return float(np.mean(violates))


def redundancy(embeddings: np.ndarray) -> float:
    """R(C_t): mean normalized pairwise cosine similarity (eq. 37), in [0,1]."""
    n = embeddings.shape[0]
    if n < 2:
        return 0.0
    X = embeddings / (np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-12)
    S = X @ X.T
    iu = np.triu_indices(n, k=1)
    sims = S[iu]
    return float(np.mean((1.0 + sims) / 2.0))


def r_star_eff(theta_delta: float, eps_r: float, n_max: int) -> float:
    """R*_eff (Lemma 4.21, corrected)."""
    return (1.0 - (1.0 - eps_r) * (theta_delta ** 2) / 4.0) * (1.0 - 1.0 / n_max)


def param_drift(theta: ThetaVec, theta_star: ThetaVec) -> float:
    """D(theta_t) = ||theta_t - Pi_{Theta*}(theta_t)||^2 (eq. 38).

    theta_star is a (measured or assumed) projected-stationary point.
    """
    return float(np.sum((theta.values - theta_star.values) ** 2))


@dataclass
class LyapunovWeights:
    alpha: float = 1.0
    beta: float = 1.0
    gamma: float = 1.0


def lyapunov_value(
    E: float, R: float, D: float, theta_delta: float, eps_r: float, n_max: int,
    w: LyapunovWeights = LyapunovWeights(),
) -> float:
    hinge = max(0.0, R - r_star_eff(theta_delta, eps_r, n_max))
    return w.alpha * E + w.beta * hinge + w.gamma * D


# ---- Predicted equilibrium from measured constants ----

@dataclass
class DriftConstants:
    c_E: float
    c_R: float
    mu: float
    eta: float
    eps_r: float
    q_min: float
    nu_bar: float
    G: float
    eps_b: float
    D_Theta: float


def predicted_equilibrium(
    k: DriftConstants, w: LyapunovWeights = LyapunovWeights()
) -> float:
    """2b/kappa (Theorem 4.19, corrected)."""
    kappa = min(w.alpha * k.c_E, w.beta * k.c_R, w.gamma * k.mu * k.eta) / max(
        w.alpha, w.beta, w.gamma
    )
    b = (
        w.alpha * k.eps_r / k.q_min
        + w.beta * k.nu_bar
        + w.gamma * (k.eta ** 2) * (k.G ** 2)
        + 2.0 * w.gamma * k.eta * k.eps_b * k.D_Theta
    )
    return 2.0 * b / kappa
