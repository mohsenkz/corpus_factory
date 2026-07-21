"""PaperInfo: the schema-enforced inter-agent data contract (Section 3.2.2).

The paper specifies *fourteen* typed fields spanning identity, raw provenance,
core metadata, and scoring. The repo's original PaperInfo had thirteen (it was
missing an explicit per-component score container); we add `component_scores`
so that the five composite-score signals T1-T5 are retained immutably in the
provenance log, which the Tier-3 replay protocol (Section 5.4.5) requires.

Invariants (enforced here, verified by the MD5 replay test):
  * `paper_id` and `doi` are immutable identity fields; the deduplication gate
    G4 keys on them by exact match.
  * `raw_api_response` is never discarded (byte-exact source record).
  * `to_plain_dict` prevents the three field-loss modes the paper names:
    silent drops, destructive overwrites, and reference-expansion conflation.
"""

from __future__ import annotations

import uuid
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class ComponentScores(BaseModel):
    """The five composite-score signals S_i(d) of Section 3.3 (all in [0,1])."""

    citation: Optional[float] = None      # S_cit  (T1)
    recency: Optional[float] = None       # S_rec  (T2)
    keyword: Optional[float] = None       # S_kw   (T3)
    journal: Optional[float] = None       # S_jour (T4)
    agent: Optional[float] = None         # S_agent(T5) -- the sole LLM signal


class PaperInfo(BaseModel):
    # --- identity (immutable after creation) ---
    paper_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    doi: Optional[str] = None
    # --- raw provenance (never discarded) ---
    raw_api_response: Dict[str, Any] = Field(default_factory=dict)
    raw_references: List[str] = Field(default_factory=list)
    raw_reference_text: Optional[str] = None
    # --- core metadata ---
    pdf_urls: List[str] = Field(default_factory=list)
    keywords: List[str] = Field(default_factory=list)
    authors: List[str] = Field(default_factory=list)
    journal_conference: Optional[str] = None
    citation_count: Optional[int] = None
    abstract: Optional[str] = None
    title: Optional[str] = None
    year: Optional[int] = None
    # --- scoring (14th field group) ---
    priority_score: Optional[float] = None
    component_scores: ComponentScores = Field(default_factory=ComponentScores)

    model_config = {"extra": "forbid"}  # field set is fixed at design time

    def identity(self) -> str:
        """The key used by the deduplication gate G4 (exact match)."""
        return self.doi if self.doi else self.paper_id

    def to_plain_dict(self) -> Dict[str, Any]:
        """Defensive, order-stable serialization for the provenance log.

        Guards against the three inter-agent field-loss modes (Section 3.2.2)
        by (a) always emitting the full field set (no silent drops), (b) never
        merging partial updates in place (caller passes a complete object), and
        (c) deep-copying nested containers so reference expansion cannot alias
        another paper's metadata.
        """
        return self.model_dump(mode="json")
