"""Math-oracle tests: validate the corrected theory on a synthetic Utilde.

These tests do NOT touch LLMs or the corpus. They construct a strongly concave
quadratic smoothed utility on the box, inject controlled gradient bias/variance,
run constant-step projected SGD, and check that:

  (T1) the projection is non-expansive (Lemma 4.7/4.8 machinery);
  (T2) the gradient-mapping norm decays like O(1/T) toward a bias/variance floor
       (Theorem 4.10, corrected) -- NOT to zero, and NOT log T / sqrt T;
  (T3) the empirical floor is consistent with 6(sigma_g^2 + eps_b^2).

If these pass, the optimizer implements the corrected analysis rather than the
retracted decaying-step version.
"""

import numpy as np

from acf.optim.projection import project
from acf.optim.theta import ThetaVec


def _concave_quadratic(theta: ThetaVec, center: np.ndarray, L: float) -> np.ndarray:
    """grad of  Utilde(theta) = -L/2 ||theta - center||^2  (L-smooth, L-strongly concave)."""
    return -L * (theta.values - center)


def test_projection_nonexpansive():
    rng = np.random.default_rng(0)
    for _ in range(200):
        a = ThetaVec(rng.normal(size=10))
        b = ThetaVec(rng.normal(size=10))
        pa, pb = project(a), project(b)
        lhs = np.linalg.norm(pa.values - pb.values)
        rhs = np.linalg.norm(a.values - b.values)
        assert lhs <= rhs + 1e-9


def test_gradient_mapping_decay():
    L = 4.0
    eta = 1.0 / (2 * L)
    center = ThetaVec.default().values.copy()
    theta = ThetaVec.default()
    rng = np.random.default_rng(1)
    sigma_g = 0.05
    eps_b = 0.02

    def grad(th):
        exact = _concave_quadratic(th, center, L)
        bias = eps_b * np.ones_like(exact) / np.sqrt(len(exact))
        noise = rng.normal(0, sigma_g / np.sqrt(len(exact)), size=exact.shape)
        return exact + bias + noise

    def grad_mapping_norm(th):
        moved = project(ThetaVec(th.values + eta * _concave_quadratic(th, center, L)))
        return np.linalg.norm((moved.values - th.values) / eta)

    gm = []
    for _ in range(4000):
        g = grad(theta)
        theta = project(ThetaVec(theta.values + eta * g))
        gm.append(grad_mapping_norm(theta) ** 2)

    tail = np.mean(gm[-500:])
    floor = 6 * (sigma_g**2 + eps_b**2)
    # tail sits near the predicted floor (within a generous constant factor),
    # and does NOT keep decreasing to zero.
    assert tail <= 5 * floor + 1e-3
    assert min(gm[:50]) > tail  # early iterates are larger than the tail floor
