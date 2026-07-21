"""C4 -- Vector Database Component (Definition 3.1). Pure/deterministic.

Serves the three downstream functions the paper lists:
  (i)  nearest-neighbour distance min_{d' in C_t} ||phi(d)-phi(d')|| for the MMR
       diversity gate G3;
  (ii) corpus centroid phi-bar(C_t) = mean phi(d') for the relevance gate G1 (eq. 1);
  (iii) the embedding matrix for the redundancy term R(C_t).

Uses an in-memory numpy store (FAISS-swappable) so it is bit-exact reproducible
given fixed embedder weights. No LLM calls -> injects no stochastic noise.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

from ..backends.embeddings import Embedder
from ..core.paper_info import PaperInfo


class VectorDB:
    def __init__(self, embedder: Embedder):
        self.embedder = embedder
        self._vecs: Dict[str, np.ndarray] = {}   # keyed by paper identity
        self._order: List[str] = []

    def _text(self, paper: PaperInfo) -> str:
        return f"{paper.title or ''}\n{paper.abstract or ''}"

    def add(self, paper: PaperInfo) -> None:
        key = paper.identity()
        if key in self._vecs:
            return
        self._vecs[key] = self.embedder.embed(self._text(paper))
        self._order.append(key)

    def embedding(self, paper: PaperInfo) -> np.ndarray:
        return self.embedder.embed(self._text(paper))

    def centroid(self) -> Optional[np.ndarray]:
        """phi-bar(C_t), eq. (1). Not renormalized (paper's convention)."""
        if not self._order:
            return None
        M = np.stack([self._vecs[k] for k in self._order], axis=0)
        return M.mean(axis=0)

    def nearest_distance(self, paper: PaperInfo) -> Optional[float]:
        """min_{d' in C_t} ||phi(d) - phi(d')||_2 for the MMR gate G3."""
        if not self._order:
            return None
        q = self.embedding(paper)
        M = np.stack([self._vecs[k] for k in self._order], axis=0)
        d = np.linalg.norm(M - q[None, :], axis=1)
        return float(d.min())

    def matrix(self) -> np.ndarray:
        """Corpus embedding matrix for R(C_t)."""
        if not self._order:
            return np.zeros((0, self.embedder.dim))
        return np.stack([self._vecs[k] for k in self._order], axis=0)

    def remove(self, paper: PaperInfo) -> None:
        key = paper.identity()
        if key in self._vecs:
            del self._vecs[key]
            self._order.remove(key)

    def __len__(self) -> int:
        return len(self._order)
