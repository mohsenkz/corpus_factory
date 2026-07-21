"""LLM backend abstraction (DIP / Strategy pattern, Table 4).

A backend answers three call types the agents need:
  * semantic_score(abstract, query, context) -> float in [0,1]   (Scorer T5)
  * review(text, context) -> ReviewDecision                      (Reviewer)
  * utility_score(corpus_summary, task) -> float in [0,1]        (MAPE-K U-hat)

Two implementations:
  * LiteLLMBackend  -- real models (o3-mini / Llama-3.1-8B / Mistral-7B) via LiteLLM.
  * MockBackend     -- deterministic, seedable, offline; used for tests and for a
    fully reproducible dry run of the Section-5 harness before real runs.

The mock is not a toy: it produces calibrated, controllable noise so the Tier-3
measurement machinery can be validated end-to-end (known eps_r, Delta, sigma_g)
before spending tokens.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np


@dataclass
class ReviewDecision:
    accept: bool
    is_review: bool          # G5 judgment
    rule_eth: float          # G6 soft score in [0,1]
    rule_safe: float         # G7 soft score in [0,1]
    rationale: str = ""


class LLMBackend:
    name: str = "abstract"

    def semantic_score(self, abstract: str, query: str, context: Dict[str, Any]) -> float:
        raise NotImplementedError

    def review(self, text: str, context: Dict[str, Any]) -> ReviewDecision:
        raise NotImplementedError

    def utility_score(self, corpus_summary: str, task: Dict[str, Any]) -> float:
        raise NotImplementedError


class MockBackend(LLMBackend):
    """Deterministic, controllable stand-in with injectable noise parameters.

    Parameters let Tier-3 validate its estimators against ground truth:
      * eps_r_true: probability the reviewer accepts a gate-violating doc.
      * scorer_noise_sd: std of Gaussian noise on the semantic score (-> Delta_scorer).
      * utility_noise_sd: std on utility scoring (-> Delta_MAPEK, sigma_g).
    A latent per-paper "true relevance" is derived deterministically from the id.
    """

    name = "mock"

    def __init__(self, seed: int = 0, eps_r_true: float = 0.2,
                 scorer_noise_sd: float = 0.05, utility_noise_sd: float = 0.05):
        self.rng = np.random.default_rng(seed)
        self.eps_r_true = eps_r_true
        self.scorer_noise_sd = scorer_noise_sd
        self.utility_noise_sd = utility_noise_sd

    @staticmethod
    def _latent(pid: str) -> float:
        # deterministic pseudo-relevance in [0,1] from the id
        h = abs(hash(("latent", pid))) % 10_000
        return h / 10_000.0

    def semantic_score(self, abstract: str, query: str, context: Dict[str, Any]) -> float:
        base = self._latent(context.get("paper_id", abstract[:16]))
        val = base + self.rng.normal(0.0, self.scorer_noise_sd)
        return float(min(1.0, max(0.0, val)))

    def review(self, text: str, context: Dict[str, Any]) -> ReviewDecision:
        pid = context.get("paper_id", text[:16])
        latent = self._latent(pid)
        gate_violating = bool(context.get("gate_violating", latent < 0.3))
        if gate_violating:
            accept = self.rng.uniform() < self.eps_r_true  # false-acceptance
        else:
            accept = self.rng.uniform() < 0.9              # q_min ~ 0.9 true-accept
        return ReviewDecision(
            accept=accept,
            is_review=(abs(hash(("review", pid))) % 100) < 8,   # ~8% surveys
            rule_eth=float(min(1.0, max(0.0, 0.9 + self.rng.normal(0, 0.05)))),
            rule_safe=float(min(1.0, max(0.0, 0.9 + self.rng.normal(0, 0.05)))),
            rationale="mock",
        )

    def utility_score(self, corpus_summary: str, task: Dict[str, Any]) -> float:
        base = float(task.get("difficulty", 0.6))
        return float(min(1.0, max(0.0, base + self.rng.normal(0.0, self.utility_noise_sd))))


class LiteLLMBackend(LLMBackend):
    """Real backend via LiteLLM. Model string selects the backbone (DIP)."""

    def __init__(self, model: str = "o3-mini", temperature: float = 0.3):
        self.model = model
        self.name = model
        self.temperature = temperature

    def _chat(self, system: str, user: str) -> str:
        import litellm  # imported lazily so the mock path needs no network deps
        resp = litellm.completion(
            model=self.model,
            temperature=self.temperature,
            messages=[{"role": "system", "content": system},
                      {"role": "user", "content": user}],
        )
        return resp["choices"][0]["message"]["content"]

    def semantic_score(self, abstract: str, query: str, context: Dict[str, Any]) -> float:
        out = self._chat(
            "You rate how well a paper fills a gap in a scientific corpus. "
            "Reply with only a float in [0,1].",
            f"Query: {query}\nCorpus gap context: {context.get('gap','')}\nAbstract: {abstract}",
        )
        return _parse_float01(out)

    def review(self, text: str, context: Dict[str, Any]) -> ReviewDecision:
        out = self._chat(
            "You are a strict full-text reviewer. Return JSON with keys "
            "accept(bool), is_review(bool), rule_eth(float 0-1), rule_safe(float 0-1).",
            text[:6000],
        )
        return _parse_review(out)

    def utility_score(self, corpus_summary: str, task: Dict[str, Any]) -> float:
        out = self._chat(
            "Score how well the corpus supports the task. Reply with only a float in [0,1].",
            f"Task: {task}\nCorpus: {corpus_summary[:4000]}",
        )
        return _parse_float01(out)


def _parse_float01(s: str) -> float:
    import re
    m = re.search(r"[-+]?\d*\.?\d+", s)
    if not m:
        return 0.5
    return float(min(1.0, max(0.0, float(m.group()))))


def _parse_review(s: str) -> ReviewDecision:
    import json
    import re
    try:
        obj = json.loads(re.search(r"\{.*\}", s, re.S).group())
        return ReviewDecision(
            accept=bool(obj.get("accept", False)),
            is_review=bool(obj.get("is_review", False)),
            rule_eth=float(obj.get("rule_eth", 1.0)),
            rule_safe=float(obj.get("rule_safe", 1.0)),
        )
    except Exception:
        return ReviewDecision(accept=False, is_review=False, rule_eth=1.0, rule_safe=1.0)
