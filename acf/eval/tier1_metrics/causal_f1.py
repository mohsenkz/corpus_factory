"""Causal F1 -- edge-level precision/recall/F1 over directed causal graphs.

Implements eqs. (54)-(55). An edge (u,v) is a true positive iff both entities and
the directed dependency are correct. Edge sets are (source, target) tuples.
"""

from __future__ import annotations

from typing import Iterable, Set, Tuple

Edge = Tuple[str, str]


def causal_prf(e_sys: Set[Edge], e_gt: Set[Edge]) -> Tuple[float, float, float]:
    tp = len(e_sys & e_gt)
    precision = tp / len(e_sys) if e_sys else 0.0
    recall = tp / len(e_gt) if e_gt else 0.0
    if precision + recall == 0:
        return (precision, recall, 0.0)
    f1 = 2 * precision * recall / (precision + recall)
    return (precision, recall, f1)


def causal_f1(e_sys: Iterable[Edge], e_gt: Iterable[Edge]) -> float:
    return causal_prf(set(e_sys), set(e_gt))[2]
