"""Scorer Agent (Section 3.3).

Computes the composite score S(d) = sum_i w_i S_i(d) via metacognitive tool use.
T1-T4 are pure deterministic signals (citation, recency, keyword, journal); T5 is
the sole LLM call (semantic score), the sole Scorer-attributable noise source
(Delta_scorer). Component scores are written to paper.component_scores so gates
and the provenance log retain them immutably.

The deterministic signal formulas mirror the repo's ScoreCalculatorTool
(citation impact by age, exponential recency decay, keyword overlap, SJR/max).
"""

from __future__ import annotations

import datetime
from typing import Dict, Optional

from ..backends.llm_backends import LLMBackend
from ..core.paper_info import ComponentScores, PaperInfo
from ..deterministic.c4_vector_db import VectorDB
from ..optim.theta import ThetaVec


def _clamp(x: float) -> float:
    return max(0.0, min(1.0, x))


class ScorerAgent:
    def __init__(self, backend: LLMBackend, journal_scores: Optional[Dict[str, float]] = None,
                 wanted_keywords: Optional[set] = None, query: str = "",
                 citation_cap_per_year: int = 100, min_year: int = 1980,
                 recency_lambda: float = 0.15):
        self.backend = backend
        self.journal_scores = journal_scores or {}
        self.max_sjr = max(self.journal_scores.values(), default=1.0)
        self.wanted = wanted_keywords or set()
        self.query = query
        self.citation_cap = citation_cap_per_year
        self.min_year = min_year
        self.lam = recency_lambda
        self.year = datetime.datetime.now().year

    # ---- deterministic signals T1-T4 (pure) ----
    def _citation(self, p: PaperInfo) -> float:
        if not p.citation_count or p.citation_count <= 0:
            return 0.0
        y = p.year or self.min_year
        age = max(1, self.year - y + 1)
        return _clamp((p.citation_count / age) / self.citation_cap)

    def _recency(self, p: PaperInfo) -> float:
        if not p.year:
            return 0.0
        import math
        return _clamp(math.exp(-self.lam * (self.year - p.year)))

    def _keyword(self, p: PaperInfo) -> float:
        if not p.keywords or not self.wanted:
            return 0.0
        matches = {k.lower() for k in p.keywords} & self.wanted
        return _clamp(len(matches) / len(self.wanted))

    def _journal(self, p: PaperInfo) -> float:
        if not p.journal_conference:
            return 0.0
        sjr = self.journal_scores.get(p.journal_conference.lower())
        if sjr is None or self.max_sjr <= 0:
            return 0.0
        return _clamp(sjr / self.max_sjr)

    # ---- T5 (the sole LLM call) ----
    def _semantic(self, p: PaperInfo, vdb: VectorDB) -> float:
        centroid = vdb.centroid()
        ctx = {
            "paper_id": p.paper_id,
            "gap": "" if centroid is None else "corpus centroid available",
        }
        return _clamp(self.backend.semantic_score(p.abstract or p.title or "", self.query, ctx))

    def score(self, p: PaperInfo, theta: ThetaVec, vdb: VectorDB) -> PaperInfo:
        cs = ComponentScores(
            citation=self._citation(p),
            recency=self._recency(p),
            keyword=self._keyword(p),
            journal=self._journal(p),
            agent=self._semantic(p, vdb),
        )
        p.component_scores = cs
        w = theta.weights()
        p.priority_score = float(
            w[0] * cs.citation + w[1] * cs.recency + w[2] * cs.keyword
            + w[3] * cs.journal + w[4] * cs.agent
        )
        return p
