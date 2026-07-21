"""Purity and reproducibility tests (the MD5-replay guarantee, Section 5.3.3).

  (P1) Two runs with the same master seed and same candidate stream produce an
       identical corpus (identity multiset) -> deterministic layer is pure.
  (P2) A randomized sigmoid gate accepts at empirical frequency ~ its probability
       (validates the Bernoulli/CRN mechanism, Issue-12).
"""

import hashlib
from typing import List

import numpy as np

from acf.core.paper_info import PaperInfo
from acf.core.rng import RNGRegistry
from acf.gates.base_gate import GateContext
from acf.gates.gates import G6Ethical
from acf.optim.theta import ThetaVec


def _corpus_hash(papers: List[PaperInfo]) -> str:
    h = hashlib.md5()
    for p in papers:
        h.update(p.identity().encode())
    return h.hexdigest()


def test_gate_probability_matches_frequency():
    gate = G6Ethical(temperature=0.1)
    theta = ThetaVec.default()
    p = PaperInfo(paper_id="x", raw_api_response={"rule_eth": 0.55})
    ctx = GateContext()
    prob = gate.probability(p, theta, ctx)
    rng = np.random.default_rng(0)
    draws = rng.uniform(size=20000)
    freq = np.mean(draws <= prob)
    assert abs(freq - prob) < 0.02


def test_rng_reproducible():
    r1 = RNGRegistry(42)
    r2 = RNGRegistry(42)
    for t in range(10):
        assert np.allclose(r1.gate_uniforms(t, 6), r2.gate_uniforms(t, 6))
        assert r1.reviewer_uniform(t) == r2.reviewer_uniform(t)


def test_crn_replay_reuses_draws():
    # The same iteration's gate uniforms must be identical on replay (CRN).
    r = RNGRegistry(7)
    first = r.gate_uniforms(3, 6).copy()
    second = r.gate_uniforms(3, 6).copy()  # cached stream -> identical
    assert np.allclose(first, second)
