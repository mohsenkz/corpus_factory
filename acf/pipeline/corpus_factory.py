"""One iteration of the corpus update F_C -- Algorithm 1.

Steps (exactly as the paper's Algorithm 1, with the Issue-12 randomized gates
and the Issue-4 corpus audit):
  1. Pop top-scored candidate; deduplication gate G4 (exact-ID bloom check).
  2. Randomized gate chain G1,G2,G3,G5,G6,G7 with CRN draws u_j logged.
  3. Reviewer Agent final acceptance (the sole corpus-update noise channel;
     also supplies G5/G6/G7 LLM judgments upstream).
  4. Periodic corpus audit: re-evaluate accepted docs, quarantine violators.
  5. Starvation detection -> widen discovery query.

This function is a *pure* transition given (state, theta, rng, provenance); all
LLM nondeterminism is confined to the injected Reviewer/Scorer callables.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List, Optional

from ..core.bloom import BloomFilter
from ..core.paper_info import PaperInfo
from ..core.provenance import ProvenanceLog
from ..core.rng import RNGRegistry
from ..gates.base_gate import Gate, GateContext
from ..optim.theta import ThetaVec


@dataclass
class CorpusState:
    corpus: List[PaperInfo] = field(default_factory=list)
    bloom: BloomFilter = field(default_factory=BloomFilter)
    stagnation: int = 0

    def ids(self) -> set:
        return {p.identity() for p in self.corpus}


@dataclass
class Interfaces:
    """Injected dependencies (pure or agentic) the update needs."""

    gate_chain: List[Gate]
    reviewer_accept: Callable[[PaperInfo, ThetaVec], bool]  # Reviewer Agent
    gate_context_for: Callable[[PaperInfo, CorpusState], GateContext]  # from C4
    embed_and_index: Callable[[PaperInfo], None]  # C4 write on accept
    widen_discovery: Callable[[], None]  # C5 query widening on starvation


def corpus_update(
    state: CorpusState,
    theta: ThetaVec,
    candidate: Optional[PaperInfo],
    ifaces: Interfaces,
    rng: RNGRegistry,
    prov: ProvenanceLog,
    iteration: int,
    stagnation_max: int = 25,
    audit_every: int = 0,      # 0 disables; else run audit when iteration % audit_every == 0
) -> CorpusState:
    if candidate is None:
        # nothing to pop; possible starvation
        state.stagnation += 1
        _maybe_widen(state, ifaces, prov, iteration, stagnation_max)
        return state

    # --- Step 1: deduplication gate G4 (exact-ID) ---
    ident = candidate.identity()
    if ident in state.bloom:
        prov.emit("dedup_reject", t=iteration, paper_id=candidate.paper_id)
        state.stagnation += 1
        _maybe_widen(state, ifaces, prov, iteration, stagnation_max)
        return state

    # --- Step 2: randomized gate chain (CRN draws) ---
    ctx = ifaces.gate_context_for(candidate, state)
    u = rng.gate_uniforms(iteration, n_gates=len(ifaces.gate_chain))
    passed = True
    for slot, gate in enumerate(ifaces.gate_chain):
        ok, prob, fval = gate.accepts(candidate, theta, ctx, float(u[slot]))
        prov.emit_gate_decision(iteration, candidate.paper_id, gate.index, prob, float(u[slot]), ok, fval)
        if not ok:
            passed = False
            break

    if not passed:
        state.bloom.add(ident)
        state.stagnation += 1
        _maybe_widen(state, ifaces, prov, iteration, stagnation_max)
        return state

    # --- Step 3: Reviewer Agent final acceptance ---
    ru = rng.reviewer_uniform(iteration)
    accepted = ifaces.reviewer_accept(candidate, theta)
    prov.emit_reviewer(iteration, candidate.paper_id, accepted, ru)
    state.bloom.add(ident)
    if accepted:
        ifaces.embed_and_index(candidate)  # C4 write
        state.corpus.append(candidate)
        state.stagnation = 0
    else:
        state.stagnation += 1

    # --- Step 4: periodic corpus audit (Issue-4 quarantine) ---
    if audit_every and iteration % audit_every == 0:
        _audit(state, theta, ifaces, prov, iteration)

    # --- Step 5: starvation response ---
    _maybe_widen(state, ifaces, prov, iteration, stagnation_max)

    prov.emit_corpus_size(iteration, len(state.corpus))
    return state


def _maybe_widen(state, ifaces, prov, iteration, stagnation_max):
    if state.stagnation >= stagnation_max:
        ifaces.widen_discovery()
        prov.emit("widen_discovery", t=iteration, stagnation=state.stagnation)
        state.stagnation = 0


def _audit(state: CorpusState, theta: ThetaVec, ifaces: Interfaces, prov: ProvenanceLog, iteration: int):
    """Re-evaluate accepted docs against the deterministic gate criterion; quarantine failures.

    A document violates iff min_j G_j(d; theta) < 0.5 (the deterministic
    violation indicator used by E(C_t, theta_t) in eq. 36).
    """
    survivors: List[PaperInfo] = []
    removed = 0
    for p in state.corpus:
        ctx = ifaces.gate_context_for(p, state)
        min_prob = min(g.probability(p, theta, ctx) for g in ifaces.gate_chain)
        if min_prob < 0.5:
            removed += 1  # quarantined (provenance retained; embedding dropped)
            prov.emit("quarantine", t=iteration, paper_id=p.paper_id, min_prob=min_prob)
        else:
            survivors.append(p)
    if removed:
        state.corpus = survivors
        prov.emit("audit", t=iteration, removed=removed, size=len(state.corpus))
