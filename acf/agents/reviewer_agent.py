"""Reviewer Agent (Section 3.2.4, 3.6.5, 3.6.6).

The single calibrated decision channel that carries ALL corpus-update noise
(Issue-16): it performs the final full-text acceptance AND supplies the LLM
judgments for gates G5 (article type), G6 (ethical), G7 (safety). Those
judgments are cached on paper.raw_api_response so the pure gate score functions
can read them without additional LLM calls.

Its false-acceptance rate eps_r and its throughput floor q_min are measured by
the calibration protocol (calibration.py) on a labeled set.
"""

from __future__ import annotations

from ..backends.llm_backends import LLMBackend
from ..core.paper_info import PaperInfo
from ..deterministic.c4_vector_db import VectorDB
from ..optim.theta import ThetaVec


class ReviewerAgent:
    def __init__(self, backend: LLMBackend):
        self.backend = backend

    def judge_gates(self, p: PaperInfo, gate_violating_hint: bool = False) -> None:
        """Populate G5/G6/G7 LLM judgments onto the paper (cached for gate scores)."""
        decision = self.backend.review(
            p.abstract or p.title or "",
            {"paper_id": p.paper_id, "gate_violating": gate_violating_hint},
        )
        p.raw_api_response["is_review"] = decision.is_review
        p.raw_api_response["rule_eth"] = decision.rule_eth
        p.raw_api_response["rule_safe"] = decision.rule_safe
        # stash the acceptance too, so accept() need not call the LLM twice
        p.raw_api_response["_review_accept"] = decision.accept

    def accept(self, p: PaperInfo, theta: ThetaVec) -> bool:
        """Final acceptance. Uses cached decision if judge_gates already ran."""
        if "_review_accept" in p.raw_api_response:
            return bool(p.raw_api_response["_review_accept"])
        decision = self.backend.review(
            p.abstract or p.title or "", {"paper_id": p.paper_id}
        )
        return decision.accept

    def accept_full_text(self, p: PaperInfo, theta: ThetaVec, text: str) -> bool:
        """Full-text final acceptance (Section 3.2.4, two-stage ingestion).

        Used by the real-data pipeline after C2 download + C3 parse; the
        abstract-stage cached decision from judge_gates() is superseded and
        the full-text decision is re-cached so replay stays deterministic.
        """
        decision = self.backend.review(
            (text or p.abstract or p.title or "")[:20_000],
            {"paper_id": p.paper_id, "stage": "full_text"},
        )
        p.raw_api_response["_review_accept"] = decision.accept
        p.raw_api_response["is_review"] = decision.is_review
        p.raw_api_response["rule_eth"] = decision.rule_eth
        p.raw_api_response["rule_safe"] = decision.rule_safe
        return decision.accept
