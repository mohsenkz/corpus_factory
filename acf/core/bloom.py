"""Persistent bloom-filtered deduplication registry B_t (Section 4.3.2).

Backs the deterministic deduplication gate G4. It is a monotone, growing part
of the augmented state x-tilde_t = (C_t, theta_t, B_t). Because it is a pure
deterministic function of the processed-ID history, it injects no stochastic
noise and is theta-independent, so it affects neither L nor the gradient.

A standard bloom filter admits false positives (never false negatives). For
bit-exact reproducibility the geometry (m, k) is fixed by config, and the hash
family is seeded deterministically.
"""

from __future__ import annotations

import hashlib
import math
from typing import Iterable


class BloomFilter:
    def __init__(self, capacity: int = 100_000, error_rate: float = 1e-4, seed: int = 0):
        self.capacity = capacity
        self.error_rate = error_rate
        self.seed = seed
        # Optimal m and k for target capacity/error (Bloom's formulas).
        self.m = max(1, int(-(capacity * math.log(error_rate)) / (math.log(2) ** 2)))
        self.k = max(1, int((self.m / capacity) * math.log(2)))
        self._bits = bytearray((self.m + 7) // 8)
        self._n = 0

    def _hashes(self, item: str) -> Iterable[int]:
        # Double hashing (Kirsch-Mitzenmacher): h_i = h1 + i*h2 mod m.
        data = f"{self.seed}:{item}".encode("utf-8")
        d = hashlib.sha256(data).digest()
        h1 = int.from_bytes(d[:8], "little")
        h2 = int.from_bytes(d[8:16], "little") | 1
        for i in range(self.k):
            yield (h1 + i * h2) % self.m

    def add(self, item: str) -> None:
        for bit in self._hashes(item):
            self._bits[bit >> 3] |= 1 << (bit & 7)
        self._n += 1

    def __contains__(self, item: str) -> bool:
        return all((self._bits[bit >> 3] >> (bit & 7)) & 1 for bit in self._hashes(item))

    def __len__(self) -> int:
        return self._n
