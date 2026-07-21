"""Quality gate base class (Definition 3.2).

A gate is a differentiable decision function
    G_j(d; theta) = sigmoid( (f_j(d;theta) - tau_j) / T_j )  in [0,1],
and acceptance is a *randomized* Bernoulli draw: the candidate passes gate j iff
u_j <= G_j(d; theta), where u_j is a logged uniform (the CRN draw). This is the
Issue-12 correction: the deployed acceptance process is genuinely distributed as
pi_theta, so the smoothed utility U-tilde(theta) = E_{C~pi_theta}[U(C)] is the
true law of the system and the finite-difference replay is well-defined.

Gates carry which theta coordinates they depend on so the finite-difference
estimator can perturb only the relevant block and so J_theta = {1,2,6,7} is
explicit. Gate G4 (duplication) is NOT a subclass of this: it is an exact-ID
filter implemented in the corpus factory (theta-independent, non-differentiable).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from ..core.paper_info import PaperInfo


def sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


@dataclass
class GateContext:
    """Read-only corpus state a gate may consult (from C4 / C1)."""

    corpus_centroid: Optional[List[float]] = None      # phi-bar(C_t) for G1
    nearest_distance: Optional[float] = None           # min-dist to C_t for G3
    corpus_size: int = 0
    tfidf_index: Optional[dict] = None


@dataclass
class Gate:
    """One sigmoid quality gate."""

    index: int                       # j in 1..7
    name: str
    temperature: float = 0.1         # T_j = tau_temp
    theta_keys: List[str] = field(default_factory=list)  # which theta coords it reads
    theta_dependent: bool = True     # False for G5 (article type) here; G4 handled elsewhere
    llm_judged: bool = False         # True for G5,G6,G7 (Reviewer channel supplies judgment)

    # --- to be overridden ---
    def score(self, paper: PaperInfo, theta: "ThetaVec", ctx: GateContext) -> float:
        """Return f_j(d; theta) (the pre-sigmoid gate score)."""
        raise NotImplementedError

    def threshold(self, theta: "ThetaVec") -> float:
        """Return tau_j (may be a theta coordinate for G6/G7)."""
        return 0.0

    # --- common machinery ---
    def probability(self, paper: PaperInfo, theta: "ThetaVec", ctx: GateContext) -> float:
        f = self.score(paper, theta, ctx)
        tau = self.threshold(theta)
        return sigmoid((f - tau) / self.temperature)

    def accepts(
        self, paper: PaperInfo, theta: "ThetaVec", ctx: GateContext, u: float
    ) -> tuple[bool, float, float]:
        """Randomized decision using the CRN draw u.

        Returns (passed, probability, f_value).
        """
        f = self.score(paper, theta, ctx)
        tau = self.threshold(theta)
        p = sigmoid((f - tau) / self.temperature)
        return (u <= p, p, f)

    # Feature vector grad_theta f_j is constant (f_j linear in theta); used by the
    # analytic Lipschitz bound (eq. 16) and the score-function gradient (eq. 15).
    def feature_norm_bound(self) -> float:
        """F_j: an upper bound on ||grad_theta f_j||_2 for the L bound."""
        return 1.0
