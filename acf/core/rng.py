"""Seeded RNG registry.

Every stochastic decision in the pipeline draws from a *named* stream derived
deterministically from a single master seed. This gives three properties the
paper's analysis requires:

  1. Reproducibility (Section 5.1.3): a run is fully determined by its seed.
  2. Common Random Numbers (Section 3.6.3): the finite-difference replay of a
     perturbed theta reuses the *same* gate draws u_j as the unperturbed pass,
     so the difference quotient reflects only the parameter perturbation.
  3. Independence: the Scorer's LLM noise, the Reviewer's acceptance noise, and
     the MAPE-K sampling noise come from disjoint streams, so their variances
     are attributable per agent (Section 3.6.6).

Streams are keyed by a tuple, e.g. ("gate", iteration, gate_index) or
("reviewer", iteration). Deriving each stream by hashing (master_seed, key)
means adding a new stream never perturbs existing ones.
"""

from __future__ import annotations

import hashlib
from typing import Any, Tuple

import numpy as np


def _derive_seed(master_seed: int, key: Tuple[Any, ...]) -> int:
    """Deterministically derive a 63-bit sub-seed from (master_seed, key)."""
    h = hashlib.sha256()
    h.update(int(master_seed).to_bytes(8, "little", signed=False))
    h.update(repr(key).encode("utf-8"))
    return int.from_bytes(h.digest()[:8], "little") & ((1 << 63) - 1)


class RNGRegistry:
    """Factory of named, reproducible numpy Generators."""

    def __init__(self, master_seed: int):
        self.master_seed = int(master_seed)
        self._cache: dict[Tuple[Any, ...], np.random.Generator] = {}

    def stream(self, *key: Any) -> np.random.Generator:
        """Return the Generator for the given key, creating it on first use."""
        if key not in self._cache:
            self._cache[key] = np.random.default_rng(_derive_seed(self.master_seed, key))
        return self._cache[key]

    def gate_uniforms(self, iteration: int, n_gates: int) -> np.ndarray:
        """The per-gate uniform draws u_j for one corpus-update iteration.

        These are the CRN draws: a perturbed-theta replay of the SAME iteration
        MUST reuse this exact vector (see finite_diff.py).
        """
        return self.stream("gate", iteration).uniform(0.0, 1.0, size=n_gates)

    def reviewer_uniform(self, iteration: int) -> float:
        """The single uniform used by the Reviewer acceptance draw at iteration t."""
        return float(self.stream("reviewer", iteration).uniform(0.0, 1.0))

    def fork(self, *key: Any) -> "RNGRegistry":
        """A child registry with an independent master seed (e.g. per run)."""
        return RNGRegistry(_derive_seed(self.master_seed, ("fork",) + key))
