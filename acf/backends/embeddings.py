"""Embedding backends (deterministic given fixed weights; C4 introduces no noise).

  * HashEmbedder  -- deterministic, offline, dependency-free; maps text to a
    fixed-dim unit vector via feature hashing. Used for tests and dry runs so the
    whole pipeline (including redundancy R and the MMR gate) is reproducible.
  * SentenceTransformerEmbedder -- BGE-M3 / PubMedBERT / zembed-1 for real runs.

All embeddings are L2-normalized so ||phi(d)||_2 <= 1 (System Model, Section 4.1).
"""

from __future__ import annotations

import hashlib
from typing import List

import numpy as np


class Embedder:
    dim: int

    def embed(self, text: str) -> np.ndarray:
        raise NotImplementedError


class HashEmbedder(Embedder):
    def __init__(self, dim: int = 256):
        self.dim = dim

    def embed(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float64)
        for tok in (text or "").lower().split():
            h = int.from_bytes(hashlib.md5(tok.encode()).digest()[:8], "little")
            v[h % self.dim] += 1.0
            sign = 1.0 if (h >> 63) & 1 else -1.0
            v[(h // self.dim) % self.dim] += sign
        n = np.linalg.norm(v)
        return v / n if n > 0 else v


class SentenceTransformerEmbedder(Embedder):
    def __init__(self, model_name: str = "BAAI/bge-m3"):
        from sentence_transformers import SentenceTransformer
        self._model = SentenceTransformer(model_name)
        self.dim = self._model.get_sentence_embedding_dimension()

    def embed(self, text: str) -> np.ndarray:
        v = self._model.encode(text or "", normalize_embeddings=True)
        return np.asarray(v, dtype=np.float64)
