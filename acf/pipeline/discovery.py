"""Discovery orchestration: wires C5 -> (C2 -> C3) -> C1 around the Controller.

Responsibilities (Sections 3.2.1, 3.2.4, 3.2.5):
  * seed the queue from SME queries, scoring each candidate with the Scorer
    Agent before insertion (so Q_t is ranked by S(d; theta_t));
  * reference expansion up to depth d_max for accepted papers;
  * the T_R schedule: rebalance the queue under theta_t and surface new
    publications every T_R iterations;
  * lazy full-text materialization: C2 download + C3 parse are invoked only
    for candidates that pass the gate chain, immediately before the Reviewer
    (the paper's two-stage ingestion), keeping API traffic proportional to
    survivors rather than to the whole pool;
  * exposes `next_candidate()` and `widen()` callables matching the
    Controller / Interfaces contracts.

Everything here is deterministic given the ApiCache contents; the only LLM
call in this file's *reach* is Scorer T5, which is invoked exactly once per
candidate at insertion and cached on PaperInfo.component_scores.agent.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

from acf.agents.scorer_agent import ScorerAgent
from acf.core.paper_info import PaperInfo
from acf.deterministic.c1_priority_queue import PriorityQueue
from acf.deterministic.c2_downloader import Downloader
from acf.deterministic.c3_pdf_parser import parse_pdf
from acf.deterministic.c4_vector_db import VectorDB
from acf.deterministic.c5_article_collection import ArticleCollection
from acf.optim.theta import ThetaVec


@dataclass
class DiscoveryConfig:
    topic: str = ""
    seed_queries: List[str] = field(default_factory=list)
    widen_keywords: List[str] = field(default_factory=list)
    d_max: int = 5                 # reference-expansion depth limit (§3.4)
    T_R: int = 25                  # Rebalancer / new-publication schedule
    text_dir: str = "data/text"
    full_text_for_review: bool = True  # set False in mock/offline smoke runs


class Discovery:
    def __init__(
        self,
        cfg: DiscoveryConfig,
        collection: ArticleCollection,
        queue: PriorityQueue,
        scorer: ScorerAgent,
        vdb: VectorDB,
        downloader: Optional[Downloader] = None,
        prov=None,
    ):
        self.cfg = cfg
        self.c5 = collection
        self.c1 = queue
        self.scorer = scorer
        self.vdb = vdb
        self.c2 = downloader
        self.prov = prov
        self.theta: Optional[ThetaVec] = None       # kept current by set_theta
        self._depth: Dict[str, int] = {}            # identity -> expansion depth
        self._iteration = 0

    # -- theta coupling -------------------------------------------------------

    def set_theta(self, theta: ThetaVec) -> None:
        """Controller calls this after every MAPE-K step so scoring/rebalance
        use the current parameters (fast/slow timescale coupling)."""
        self.theta = theta

    # -- insertion path -------------------------------------------------------

    def _score_and_push(self, p: PaperInfo, depth: int) -> bool:
        if self.theta is None:
            raise RuntimeError("Discovery.set_theta must be called before use")
        p = self.scorer.score(p, self.theta, self.vdb)  # fills S1..S5 + priority
        ok = self.c1.push(p, priority=p.priority_score)
        if ok:
            self._depth[p.identity()] = depth
        return ok

    def seed(self) -> int:
        n = 0
        for p in self.c5.seed(self.cfg.seed_queries):
            n += int(self._score_and_push(p, depth=0))
        if self.prov is not None:
            self.prov.log("discovery_seed", {"inserted": n, "queue": self.c1.size()})
        return n

    def on_accept(self, paper: PaperInfo) -> int:
        """Reference expansion for an accepted paper, respecting d_max."""
        depth = self._depth.get(paper.identity(), 0)
        if depth >= self.cfg.d_max:
            return 0
        n = 0
        for p in self.c5.expand_references(paper, self.cfg.d_max - depth):
            n += int(self._score_and_push(p, depth=depth + 1))
        return n

    # -- Controller-facing callables ------------------------------------------

    def next_candidate(self) -> Optional[PaperInfo]:
        """Pop the top-scored candidate; run the T_R schedule beforehand."""
        self._iteration += 1
        if self.cfg.T_R and self._iteration % self.cfg.T_R == 0:
            self._run_TR_schedule()
        return self.c1.pop()

    def widen(self) -> None:
        """Starvation response (Algorithm 1 step 4) — Interfaces.widen_discovery."""
        for p in self.c5.widen(self.cfg.topic, self.cfg.widen_keywords):
            self._score_and_push(p, depth=0)

    def _rescore(self, p: PaperInfo) -> float:
        """Pure rescoring under current theta from CACHED component scores.

        S(d;theta_t) = sum_i w_i S_i(d); the logged S_agent is reused so the
        Rebalancer issues no LLM calls (§3.6.3 CRN discipline).
        """
        cs = p.component_scores
        w = self.theta.weights()
        parts = [cs.citation, cs.recency, cs.keyword, cs.journal, cs.agent]
        return float(sum(wi * (s or 0.0) for wi, s in zip(w, parts)))

    @staticmethod
    def _is_retracted(p: PaperInfo) -> bool:
        raw = p.raw_api_response or {}
        title = (p.title or "").lower()
        return bool(raw.get("isRetracted")) or title.startswith("retracted")

    def _run_TR_schedule(self) -> None:
        # (i) rebalance queue under theta_t, dropping retracted entries
        self.c1.rebalance(self._rescore, self._is_retracted, iteration=self._iteration)
        # (ii) surface new publications on the same schedule
        if self.cfg.topic:
            for p in self.c5.search(self.cfg.topic):
                self._score_and_push(p, depth=0)

    # -- Reviewer-facing full text ---------------------------------------------

    def materialize_full_text(self, paper: PaperInfo) -> Optional[str]:
        """C2 + C3 for a gate-surviving candidate (two-stage ingestion §3.2.4).

        Returns parsed text, or None on retrieval/parse failure (the paper's
        record and reference list are retained either way).
        """
        if not self.cfg.full_text_for_review or self.c2 is None:
            return None
        dl = self.c2.fetch(paper)
        if dl.get("status") != "success":
            return None
        parsed = parse_pdf(dl["pdf_path"], text_dir=self.cfg.text_dir,
                           prov=self.prov, paper_identity=paper.identity())
        if parsed.get("status") != "success":
            return None
        if parsed.get("reference_text") and not paper.raw_reference_text:
            paper.raw_reference_text = parsed["reference_text"][:100_000]
        return parsed.get("text")
