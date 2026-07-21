"""Outer controller: the two-timescale loop the formal analysis models.

Fast timescale: corpus updates F_C (Algorithm 1), one candidate per iteration.
Slow timescale: every `mapek_period` iterations, the MAPE-K optimizer takes one
projected-SGD step on theta (Section 3.2.5 rebalancer cadence).

Stopping criteria (Section 3.4): diminishing returns, novelty saturation,
reference-depth limit, and the absolute size cap n_max = 500.

At every iteration the Lyapunov terms E, R, D and V are computed and logged, so
Tier-3 can replay them (Figures 3-4).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List, Optional

import numpy as np

from ..core.paper_info import PaperInfo
from ..core.provenance import ProvenanceLog
from ..core.rng import RNGRegistry
from ..deterministic.c4_vector_db import VectorDB
from ..gates.base_gate import Gate, GateContext
from ..gates.gates import J_THETA
from ..optim.lyapunov import (
    LyapunovWeights, gate_violation_fraction, lyapunov_value, param_drift,
    redundancy,
)
from ..optim.mapek import MapekOptimizer
from ..optim.theta import ThetaVec
from .corpus_factory import CorpusState, Interfaces, corpus_update


@dataclass
class StopConfig:
    n_max: int = 500
    max_iterations: int = 2000
    theta_new: float = 0.02       # diminishing-returns threshold |N_new|/|C_t|
    depth_max: int = 5


@dataclass
class ControllerConfig:
    stop: StopConfig = field(default_factory=StopConfig)
    mapek_period: int = 10        # slow-timescale cadence
    audit_every: int = 50
    eps_r: float = 0.227          # for R*_eff in the logged Lyapunov value
    lyap_weights: LyapunovWeights = field(default_factory=LyapunovWeights)


class Controller:
    def __init__(
        self,
        theta0: ThetaVec,
        gate_chain: List[Gate],
        vdb: VectorDB,
        ifaces: Interfaces,
        optimizer: Optional[MapekOptimizer],
        rng: RNGRegistry,
        prov: ProvenanceLog,
        cfg: ControllerConfig,
        next_candidate: Callable[[], Optional[PaperInfo]],
        theta_star: Optional[ThetaVec] = None,
    ):
        self.theta = theta0
        self.gate_chain = gate_chain
        self.vdb = vdb
        self.ifaces = ifaces
        self.optimizer = optimizer
        self.rng = rng
        self.prov = prov
        self.cfg = cfg
        self.next_candidate = next_candidate
        self.theta_star = theta_star or theta0.copy()
        self.state = CorpusState()

    def _violates(self, p: PaperInfo) -> bool:
        ctx = self.ifaces.gate_context_for(p, self.state)
        return min(g.probability(p, self.theta, ctx) for g in self.gate_chain) < 0.5

    def _log_lyapunov(self, t: int) -> None:
        corpus = self.state.corpus
        if corpus:
            violates = [self._violates(p) for p in corpus]
            E = gate_violation_fraction(corpus, violates)
            R = redundancy(self.vdb.matrix())
        else:
            E = R = 0.0
        D = param_drift(self.theta, self.theta_star)
        V = lyapunov_value(E, R, D, self.theta["theta_delta"], self.cfg.eps_r,
                           self.cfg.stop.n_max, self.cfg.lyap_weights)
        self.prov.emit_lyapunov(t, E, R, D, V)

    def _should_stop(self, t: int, new_since: int) -> bool:
        if len(self.state.corpus) >= self.cfg.stop.n_max:
            return True
        if t >= self.cfg.stop.max_iterations:
            return True
        # diminishing returns: few new relevant papers relative to corpus size
        if self.state.corpus and (new_since / max(1, len(self.state.corpus))) < self.cfg.stop.theta_new and t > 50:
            return True
        return False

    def run(self) -> CorpusState:
        new_since = 0
        for t in range(1, self.cfg.stop.max_iterations + 1):
            cand = self.next_candidate()
            before = len(self.state.corpus)
            self.state = corpus_update(
                self.state, self.theta, cand, self.ifaces, self.rng, self.prov, t,
                audit_every=self.cfg.audit_every,
            )
            new_since += (len(self.state.corpus) - before)

            # slow timescale: MAPE-K theta update
            if self.optimizer is not None and t % self.cfg.mapek_period == 0:
                self.theta = self.optimizer.step(self.theta, t, self.prov)

            self._log_lyapunov(t)

            if self._should_stop(t, new_since):
                self.prov.emit("stop", t=t, corpus_size=len(self.state.corpus))
                break
            if t % self.cfg.mapek_period == 0:
                new_since = 0
        return self.state
