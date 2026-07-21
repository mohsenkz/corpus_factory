"""End-to-end offline smoke experiment (mock backend).

Wires every real component together and runs the two-timescale loop on synthetic
candidates so the whole Section-5 machinery can be exercised deterministically
before any tokens are spent. Produces a provenance log under results/ that the
Tier-3 measurement functions can replay.

This is NOT a Section-5 result; it validates plumbing. The real experiment
configs (backbone swaps, N=10 seeds, delta_min sweep, B0-B3) build on this
wiring and live in experiments/configs/ (added in the evaluation phase).
"""

from __future__ import annotations

import os
from typing import List, Optional

import numpy as np

from ..agents.reviewer_agent import ReviewerAgent
from ..agents.scorer_agent import ScorerAgent
from ..backends.embeddings import HashEmbedder
from ..backends.llm_backends import MockBackend
from ..core.paper_info import PaperInfo
from ..core.provenance import ProvenanceLog
from ..core.rng import RNGRegistry
from ..deterministic.c4_vector_db import VectorDB
from ..gates.base_gate import GateContext
from ..gates.gates import default_gate_chain
from ..optim.mapek import MapekConfig, MapekOptimizer
from ..optim.theta import ThetaVec
from ..pipeline.controller import Controller, ControllerConfig, StopConfig
from ..pipeline.corpus_factory import CorpusState, Interfaces


def _synthetic_candidates(n: int, seed: int = 0) -> List[PaperInfo]:
    rng = np.random.default_rng(seed)
    papers = []
    for i in range(n):
        papers.append(PaperInfo(
            paper_id=f"p{i:05d}",
            doi=f"10.0000/{i:05d}",
            title=f"Synthetic paper {i}",
            abstract=f"topic {i % 20} " * 20,
            year=int(rng.integers(2010, 2025)),
            citation_count=int(rng.integers(0, 500)),
            keywords=[f"kw{i % 20}", f"kw{(i+1) % 20}"],
            journal_conference=f"journal {i % 10}",
        ))
    return papers


def run(out_dir: str = "results", n_candidates: int = 800, master_seed: int = 0,
        n_max: int = 100) -> str:
    os.makedirs(out_dir, exist_ok=True)
    log_path = os.path.join(out_dir, f"smoke_seed{master_seed}.jsonl")
    rng = RNGRegistry(master_seed)
    backend = MockBackend(seed=master_seed, eps_r_true=0.2)
    embedder = HashEmbedder(dim=128)
    vdb = VectorDB(embedder)

    scorer = ScorerAgent(backend, query="synthetic domain", wanted_keywords={f"kw{i}" for i in range(20)})
    reviewer = ReviewerAgent(backend)
    gates = default_gate_chain(temperature=0.1)
    theta0 = ThetaVec.default()

    pool = _synthetic_candidates(n_candidates, seed=master_seed)
    cursor = {"i": 0}

    def next_candidate() -> Optional[PaperInfo]:
        i = cursor["i"]
        cursor["i"] += 1
        if i >= len(pool):
            return None
        p = pool[i]
        scorer.score(p, theta0, vdb)          # Scorer: T1-T5, writes component_scores
        reviewer.judge_gates(p)               # Reviewer: G5/G6/G7 judgments + cached accept
        return p

    def gate_context_for(p: PaperInfo, state: CorpusState) -> GateContext:
        return GateContext(
            corpus_centroid=None if vdb.centroid() is None else list(vdb.centroid()),
            nearest_distance=vdb.nearest_distance(p),
            corpus_size=len(state.corpus),
        )

    ifaces = Interfaces(
        gate_chain=gates,
        reviewer_accept=lambda p, th: reviewer.accept(p, th),
        gate_context_for=gate_context_for,
        embed_and_index=vdb.add,
        widen_discovery=lambda: None,
    )

    # A cheap utility oracle over "tasks": mean corpus quality proxy + mock noise.
    def oracle(theta: ThetaVec, task_ids: List[int]) -> np.ndarray:
        # replay-lite: utility depends weakly on theta via mean priority score
        base = 0.5 + 0.1 * float(np.tanh(theta["theta_delta"]))
        return np.array([backend.utility_score("", {"difficulty": base}) for _ in task_ids])

    def sample_minibatch(m: int) -> List[int]:
        return list(rng.stream("mapek_batch").integers(0, 50, size=m))

    optimizer = MapekOptimizer(
        MapekConfig(L=4.0, delta=0.02, minibatch_size=8), oracle, sample_minibatch
    )

    with ProvenanceLog(log_path, run_id=f"smoke{master_seed}", master_seed=master_seed) as prov:
        ctrl = Controller(
            theta0, gates, vdb, ifaces, optimizer, rng, prov,
            ControllerConfig(stop=StopConfig(n_max=n_max, max_iterations=n_candidates)),
            next_candidate,
        )
        ctrl.run()
    return log_path


if __name__ == "__main__":
    path = run()
    print("provenance written to", path)
