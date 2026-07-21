"""Agentic Corpus Factory (ACF).

Reference implementation of the pipeline analysed in
"From Design Choice to Stability Proof: Engineering Agentic Pipelines for
Scientific Discovery", built to produce the Section 5 results.

Design invariants enforced by this package (see paper Sections 3-4):
  * Deterministic components C1-C5 are pure functions (bit-exact replayable).
  * The three agents (Scorer, Reviewer, MAPE-K) are the ONLY stochastic sources.
  * Gates are randomized sigmoids (Bernoulli draw logged for CRN replay).
  * theta is updated by constant-step projected SGD; convergence is measured in
    the gradient-mapping metric; the Lyapunov function uses the hinge redundancy
    term with the reviewer-error-adjusted equilibrium R*_eff.
"""

__version__ = "0.1.0"
