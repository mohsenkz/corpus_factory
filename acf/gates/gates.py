"""Concrete gates G1-G7 (Table 2).

Score functions f_j(d; theta). Component signals S_i(d) are precomputed by the
Scorer Agent and stored on paper.component_scores, so gates are pure and cheap.

theta-dependence (J_theta = {1, 2, 6, 7}) and LLM judgment (G5, G6, G7) follow
Table 2 exactly. G3 (diversity) is theta-dependent via theta_delta but is
excluded from J_theta for the product-form gradient (corpus-coupled; Remark 4.1
/ 4.2) -- it is treated quasi-static. G4 (duplication) is not here; it is the
exact-ID filter in the corpus factory.

Per the Issue-A8 fix, G6/G7 put their threshold in tau_j (not inside f_j): the
base class subtracts tau_j inside the sigmoid, so f_j returns the raw soft score
and threshold() returns the theta coordinate.
"""

from __future__ import annotations

import math
from typing import List, Optional

import numpy as np

from ..core.paper_info import PaperInfo
from ..optim.theta import ThetaVec
from .base_gate import Gate, GateContext


def _cos(a: Optional[List[float]], b: Optional[List[float]]) -> float:
    if a is None or b is None:
        return 0.0
    va, vb = np.asarray(a, float), np.asarray(b, float)
    na, nb = np.linalg.norm(va), np.linalg.norm(vb)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(va, vb) / (na * nb))


class G1Relevance(Gate):
    """f_1 = w_rel * cos(phi(d), phi(C_t)) + w_kw * S_kw(d).  theta-dependent."""

    def __init__(self, temperature: float = 0.1):
        super().__init__(1, "relevance_novelty", temperature,
                         theta_keys=["w_agent", "w_kw"], theta_dependent=True, llm_judged=False)

    def score(self, paper: PaperInfo, theta: ThetaVec, ctx: GateContext) -> float:
        # cos uses the agent semantic signal as the relevance proxy at gate level,
        # combined with keyword score; weights drawn from theta.
        rel = paper.component_scores.agent or 0.0
        kw = paper.component_scores.keyword or 0.0
        return theta["w_agent"] * rel + theta["w_kw"] * kw

    def threshold(self, theta: ThetaVec) -> float:
        return theta["tau_nov"]


class G2Impact(Gate):
    """f_2 = w_cit * S_cit(d) + w_rec * S_rec(d).  theta-dependent."""

    def __init__(self, temperature: float = 0.1):
        super().__init__(2, "impact_recency", temperature,
                         theta_keys=["w_cit", "w_rec"], theta_dependent=True, llm_judged=False)

    def score(self, paper: PaperInfo, theta: ThetaVec, ctx: GateContext) -> float:
        cit = paper.component_scores.citation or 0.0
        rec = paper.component_scores.recency or 0.0
        return theta["w_cit"] * cit + theta["w_rec"] * rec

    def threshold(self, theta: ThetaVec) -> float:
        return theta["tau_cit"]


class G3Diversity(Gate):
    """f_3 = min_{d' in C_t} ||phi(d)-phi(d')|| - theta_delta.  Corpus-coupled.

    theta-dependent via theta_delta but excluded from J_theta (quasi-static).
    """

    def __init__(self, temperature: float = 0.1):
        super().__init__(3, "diversity_mmr", temperature,
                         theta_keys=["theta_delta"], theta_dependent=True, llm_judged=False)

    def score(self, paper: PaperInfo, theta: ThetaVec, ctx: GateContext) -> float:
        d = ctx.nearest_distance if ctx.nearest_distance is not None else 2.0
        return d - theta["theta_delta"]

    def threshold(self, theta: ThetaVec) -> float:
        return 0.0


class G5ArticleType(Gate):
    """f_5 = 1 - 1[LLM_type(d) is review].  theta-INDEPENDENT, LLM-judged.

    The judgment is supplied by the Reviewer channel (Section 3.6.6); the value
    is cached on paper.raw_api_response['is_review'] by the reviewer.
    """

    def __init__(self, temperature: float = 0.1):
        super().__init__(5, "article_type", temperature,
                         theta_keys=[], theta_dependent=False, llm_judged=True)

    def score(self, paper: PaperInfo, theta: ThetaVec, ctx: GateContext) -> float:
        is_review = bool(paper.raw_api_response.get("is_review", False))
        return 0.0 if is_review else 1.0

    def threshold(self, theta: ThetaVec) -> float:
        return 0.5


class G6Ethical(Gate):
    """f_6 = rule_eth(d) in [0,1]; threshold tau_6 = tau_eth in theta. LLM-judged."""

    def __init__(self, temperature: float = 0.1):
        super().__init__(6, "ethical_compliance", temperature,
                         theta_keys=["tau_eth"], theta_dependent=True, llm_judged=True)

    def score(self, paper: PaperInfo, theta: ThetaVec, ctx: GateContext) -> float:
        return float(paper.raw_api_response.get("rule_eth", 1.0))

    def threshold(self, theta: ThetaVec) -> float:
        return theta["tau_eth"]


class G7Safety(Gate):
    """f_7 = rule_safe(d) in [0,1]; threshold tau_7 = tau_safe in theta. LLM-judged."""

    def __init__(self, temperature: float = 0.1):
        super().__init__(7, "training_safety", temperature,
                         theta_keys=["tau_safe"], theta_dependent=True, llm_judged=True)

    def score(self, paper: PaperInfo, theta: ThetaVec, ctx: GateContext) -> float:
        return float(paper.raw_api_response.get("rule_safe", 1.0))

    def threshold(self, theta: ThetaVec) -> float:
        return theta["tau_safe"]


# The theta-dependent gates whose product forms pi_theta (J_theta = {1,2,6,7}).
J_THETA = [1, 2, 6, 7]


def default_gate_chain(temperature: float = 0.1) -> List[Gate]:
    """G1,G2,G3,G5,G6,G7 in Chain-of-Responsibility order (G4 handled separately)."""
    return [
        G1Relevance(temperature),
        G2Impact(temperature),
        G3Diversity(temperature),
        G5ArticleType(temperature),
        G6Ethical(temperature),
        G7Safety(temperature),
    ]
