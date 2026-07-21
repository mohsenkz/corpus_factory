"""Reviewer calibration (Section 3.6.5, 5.4.2) and throughput floor (Assumption 4.6).

Measures, on a labeled set:
  * eps_r  = Pr[Reviewer accepts | doc is gate-violating]  on the violating half;
  * q_min  = Pr[Reviewer accepts | doc is gate-compliant]  on the compliant half.

Both with bootstrap 95% CIs. The calibration gate rejects a reviewer config if
eps_r_hat > eps_max (default 0.45) or q_min_hat < q_tol (default 0.5); this is
what makes Assumptions 4.6/4.7 engineered rather than merely observed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np

from ..agents.reviewer_agent import ReviewerAgent
from ..core.paper_info import PaperInfo


@dataclass
class CalibrationResult:
    eps_r: float
    eps_r_ci: Tuple[float, float]
    q_min: float
    q_min_ci: Tuple[float, float]
    passes_gate: bool
    n_violating: int
    n_compliant: int


def _bootstrap_ci(flags: np.ndarray, reps: int = 10_000, seed: int = 0) -> Tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(flags)
    if n == 0:
        return (0.0, 0.0)
    means = flags[rng.integers(0, n, size=(reps, n))].mean(axis=1)
    return (float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)))


def calibrate_reviewer(
    reviewer: ReviewerAgent,
    violating: List[PaperInfo],
    compliant: List[PaperInfo],
    eps_max: float = 0.45,
    q_tol: float = 0.5,
    seed: int = 0,
) -> CalibrationResult:
    va = np.array([1.0 if reviewer.accept(p, None) else 0.0 for p in violating])
    ca = np.array([1.0 if reviewer.accept(p, None) else 0.0 for p in compliant])
    eps_r = float(va.mean()) if len(va) else 0.0
    q_min = float(ca.mean()) if len(ca) else 0.0
    return CalibrationResult(
        eps_r=eps_r,
        eps_r_ci=_bootstrap_ci(va, seed=seed),
        q_min=q_min,
        q_min_ci=_bootstrap_ci(ca, seed=seed + 1),
        passes_gate=(eps_r <= eps_max and q_min >= q_tol),
        n_violating=len(violating),
        n_compliant=len(compliant),
    )
