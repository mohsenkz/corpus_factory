"""Append-only provenance store (Observer + Memento, Section 3.2.6).

Every quantity used in the stability analysis -- gate scores and the logged
uniform draws u_j, reviewer decisions, the parameter vector theta_t, sampled
minibatches, per-task utility evaluations U-hat, and the Lyapunov terms -- is
written here, and every Tier-3 measurement (Section 5.4) is computed by REPLAYING
this log rather than re-running the pipeline.

Format: JSON Lines. One record per event, each a flat dict with a `kind` tag.
The store is append-only; there is no update or delete.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Optional


class ProvenanceLog:
    """Append-only JSONL writer/reader."""

    def __init__(self, path: str, run_id: str, master_seed: int):
        self.path = path
        self.run_id = run_id
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        # Truncate at construction: one log == one run.
        self._fh = open(path, "w", encoding="utf-8")
        self.emit("run_start", run_id=run_id, master_seed=master_seed)

    # ---- writing ----
    def emit(self, kind: str, **fields: Any) -> None:
        rec = {"kind": kind, **fields}
        self._fh.write(json.dumps(rec, ensure_ascii=False, sort_keys=True) + "\n")

    def emit_gate_decision(
        self,
        iteration: int,
        paper_id: str,
        gate_index: int,
        prob: float,
        u: float,
        passed: bool,
        f_value: float,
    ) -> None:
        self.emit(
            "gate",
            t=iteration,
            paper_id=paper_id,
            j=gate_index,
            prob=prob,
            u=u,          # the CRN draw -- essential for perturbed replay
            passed=passed,
            f=f_value,
        )

    def emit_reviewer(
        self, iteration: int, paper_id: str, accepted: bool, u: float, rationale: str = ""
    ) -> None:
        self.emit(
            "reviewer", t=iteration, paper_id=paper_id, accepted=accepted, u=u,
            rationale=rationale,
        )

    def emit_gradient_step(
        self,
        iteration: int,
        theta: List[float],
        g_hat: List[float],
        minibatch_task_ids: List[int],
        utilities: List[float],
        step_size: float,
    ) -> None:
        # Memento: the complete estimation state for one gradient step.
        self.emit(
            "grad",
            t=iteration,
            theta=list(theta),
            g_hat=list(g_hat),
            batch=list(minibatch_task_ids),
            utils=list(utilities),
            eta=step_size,
        )

    def emit_lyapunov(self, iteration: int, E: float, R: float, D: float, V: float) -> None:
        self.emit("lyapunov", t=iteration, E=E, R=R, D=D, V=V)

    def emit_corpus_size(self, iteration: int, size: int) -> None:
        self.emit("corpus", t=iteration, size=size)

    def close(self) -> None:
        if not self._fh.closed:
            self.emit("run_end", run_id=self.run_id)
            self._fh.close()

    def __enter__(self) -> "ProvenanceLog":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


@dataclass
class ReplayReader:
    """Reads a provenance JSONL back for Tier-3 measurement."""

    path: str

    def records(self, kind: Optional[str] = None) -> Iterator[Dict[str, Any]]:
        with open(self.path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if kind is None or rec.get("kind") == kind:
                    yield rec

    def gate_draws(self, iteration: int) -> Dict[int, float]:
        """The logged CRN uniforms u_j for a given iteration (for replay)."""
        out: Dict[int, float] = {}
        for rec in self.records("gate"):
            if rec["t"] == iteration:
                out[rec["j"]] = rec["u"]
        return out

    def lyapunov_series(self) -> List[Dict[str, float]]:
        return [
            {"t": r["t"], "E": r["E"], "R": r["R"], "D": r["D"], "V": r["V"]}
            for r in self.records("lyapunov")
        ]

    def theta_series(self) -> List[Dict[str, Any]]:
        return [{"t": r["t"], "theta": r["theta"], "g_hat": r["g_hat"]} for r in self.records("grad")]


# Convenience alias used by the discovery-layer components (C1/C2/C3/C5):
# identical to emit(kind, **fields) but takes a plain dict, which reads more
# naturally at call sites that assemble payloads programmatically.
def _log(self, kind, fields=None):
    self.emit(kind, **(fields or {}))


ProvenanceLog.log = _log
