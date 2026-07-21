"""Tier 3 -- empirical verification of the formal analysis (Section 5.4).

Every function here measures a constant that appears in the assumptions/theorems,
computed by REPLAYING the provenance log or by controlled re-evaluation, exactly
as Table 9 requires. Nothing re-runs the full pipeline.

Measured:
  L          (5.4.1) 95th-pct finite-difference slope of grad U-tilde.
  eps_r,q_min(5.4.2) via calibration.py.
  delta_obs  (5.4.3) min pairwise distance among accepted docs.
  sigma_g^2  (5.4.4) sample variance of g_t across repeated minibatches.
  eps_b, Delta, Delta_scorer, Delta_MAPEK (5.4.5) two-step-size + BM25 isolation.
  c_E, c_R   (5.4.6) regression of per-iteration decrements on current levels.

The predicted 2b/kappa is assembled in optim/lyapunov.predicted_equilibrium from
these, under the corrected (hinge V, R*_eff) theory.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Tuple

import numpy as np

from ..core.provenance import ReplayReader
from ..optim.finite_diff import UtilityOracle, finite_difference_gradient
from ..optim.theta import ThetaVec


# ---- 5.4.1  Lipschitz constant L ----
def measure_L(
    grad_fn: Callable[[ThetaVec], np.ndarray],
    theta_samples: List[ThetaVec],
    percentile: float = 95.0,
) -> float:
    ratios = []
    for i in range(len(theta_samples)):
        for j in range(i + 1, len(theta_samples)):
            a, b = theta_samples[i], theta_samples[j]
            dn = np.linalg.norm(a.values - b.values)
            if dn < 1e-9:
                continue
            gn = np.linalg.norm(grad_fn(a) - grad_fn(b))
            ratios.append(gn / dn)
    if not ratios:
        return 0.0
    return float(np.percentile(ratios, percentile))


# ---- 5.4.3  observed diversity floor ----
def measure_delta_obs(pairwise_min_distances: List[float]) -> float:
    return float(min(pairwise_min_distances)) if pairwise_min_distances else 0.0


# ---- 5.4.4  gradient variance sigma_g^2 ----
def measure_sigma_g2(
    theta: ThetaVec,
    oracle: UtilityOracle,
    sample_minibatch: Callable[[int], List[int]],
    h: float,
    m: int,
    n_repeats: int = 30,
) -> float:
    grads = []
    for _ in range(n_repeats):
        batch = sample_minibatch(m)
        grads.append(finite_difference_gradient(theta, batch, oracle, h))
    G = np.stack(grads, axis=0)               # (n_repeats, k)
    # trace of empirical covariance == sum of per-coordinate variances
    return float(np.sum(G.var(axis=0, ddof=1)))


# ---- 5.4.5  gradient bias eps_b and its components ----
@dataclass
class BiasEstimate:
    eps_b: float
    delta_total: float
    delta_scorer: float
    delta_mapek: float


def measure_eps_b(
    theta: ThetaVec,
    oracle: UtilityOracle,
    oracle_bm25_scorer: UtilityOracle,     # T5 replaced by BM25 (isolates Delta_scorer)
    reference_utilities: np.ndarray,        # BM25 + manual on a subset (LLM-oracle ref)
    llm_utilities: np.ndarray,
    sample_minibatch: Callable[[int], List[int]],
    h1: float,
    h2: float,
    m: int,
) -> BiasEstimate:
    # finite-difference component: difference of gradient norms at two step sizes
    b = sample_minibatch(m)
    g1 = finite_difference_gradient(theta, b, oracle, h1)
    g2 = finite_difference_gradient(theta, b, oracle, h2)
    fd_component = float(abs(np.linalg.norm(g1) - np.linalg.norm(g2)))

    # LLM-oracle component Delta: mean |U_llm - U_ref| on the paired subset
    delta_total = float(np.mean(np.abs(llm_utilities - reference_utilities)))

    # isolate Delta_scorer by swapping T5 -> BM25 and re-measuring the gradient shift
    g_full = finite_difference_gradient(theta, b, oracle, h1)
    g_bm25 = finite_difference_gradient(theta, b, oracle_bm25_scorer, h1)
    delta_scorer = float(np.linalg.norm(g_full - g_bm25))
    delta_mapek = max(0.0, delta_total - delta_scorer)

    eps_b = fd_component + delta_total
    return BiasEstimate(eps_b, delta_total, delta_scorer, delta_mapek)


# ---- 5.4.6  contraction rates c_E, c_R (regression protocol) ----
def _regress_decrement(levels: np.ndarray, decrements: np.ndarray) -> float:
    """Slope of decrement on level through the origin: c = <lvl,dec>/<lvl,lvl>."""
    mask = levels > 1e-9
    if mask.sum() < 2:
        return 0.0
    lv, de = levels[mask], decrements[mask]
    denom = float(np.dot(lv, lv))
    return float(np.dot(lv, de) / denom) if denom > 0 else 0.0


def measure_c_E(reader: ReplayReader) -> float:
    series = reader.lyapunov_series()
    if len(series) < 3:
        return 0.0
    E = np.array([s["E"] for s in series])
    lv, de = E[:-1], E[:-1] - E[1:]
    return _regress_decrement(lv, de)


def measure_c_R(reader: ReplayReader, r_star_eff: float) -> float:
    series = reader.lyapunov_series()
    if len(series) < 3:
        return 0.0
    R = np.array([s["R"] for s in series])
    hinge = np.maximum(0.0, R - r_star_eff)
    lv, de = hinge[:-1], hinge[:-1] - hinge[1:]
    return _regress_decrement(lv, de)


# ---- failure-mode summary (B0-B3) ----
@dataclass
class FailureModeResult:
    variant: str
    v_infinity: float
    bounded_fraction: float
