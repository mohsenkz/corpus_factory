"""Block-wise Euclidean projection onto Theta (Assumption 4.1, Issue-13 fix).

Theta = Delta^4_w x [box]. Projection is:
  * simplex projection (Duchi, Shalev-Shwartz, Singer, Chandra, ICML 2008) on
    the scoring-weight block, preserving sum(w)=1, w>=0;
  * coordinate-wise clipping on the threshold block, with theta_delta clipped to
    [delta_min, delta_max], delta_min > 0.
Both are non-expansive; their product is non-expansive, so Lemma 4.23 applies.
"""

from __future__ import annotations

import numpy as np

from .theta import ALL_KEYS, BOX_BOUNDS, THRESH_KEYS, WEIGHT_KEYS, ThetaVec


def project_simplex(v: np.ndarray, z: float = 1.0) -> np.ndarray:
    """Euclidean projection of v onto {w : w>=0, sum w = z}. O(n log n)."""
    n = v.shape[0]
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - z
    ind = np.arange(1, n + 1)
    cond = u - cssv / ind > 0
    rho = ind[cond][-1]
    theta = cssv[cond][-1] / float(rho)
    return np.maximum(v - theta, 0.0)


def project_box(v: np.ndarray) -> np.ndarray:
    out = v.copy()
    for i, key in enumerate(THRESH_KEYS):
        lo, hi = BOX_BOUNDS[key]
        out[i] = min(max(out[i], lo), hi)
    return out


def project(theta: ThetaVec) -> ThetaVec:
    nw = len(WEIGHT_KEYS)
    w = project_simplex(theta.values[:nw])
    thr = project_box(theta.values[nw:])
    return ThetaVec(np.concatenate([w, thr]))
