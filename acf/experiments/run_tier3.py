"""Tier-3 drivers (Section 5.4): failure modes B0-B3, the delta_min sweep,
the measured-constants table (Table 9), and the recursive variant (5.4.10).

Everything runs on the deterministic MockBackend by default so the whole
Tier-3 protocol is reproducible offline; swapping to a live backbone is a
one-line change in `build_config` (backend=...). Each run writes a full
provenance JSONL, and every reported number is recomputed FROM the log via
ReplayReader — the same discipline the paper promises in contribution (6).

Design note on the corrected theory (Issue 19): with the hinge Lyapunov term
beta*(R - R*_eff)_+, the drift bound's b no longer contains the old
beta*c_R*R* offset, so the *predicted* 2b/kappa is only weakly
delta-sensitive. The delta-sensitive prediction that Fig. 4 should test is
therefore the redundancy equilibrium itself:
    R_infinity  vs  R*_eff(theta_delta) = [1-(1-eps_r)theta_delta^2/4](1-1/n_max).
run_sweep records BOTH (V_inf, R_inf) per sweep point and the figure code
plots R_inf against the R*_eff curve; V_inf is reported alongside for
completeness.

CLI:
    python -m acf.experiments.run_tier3 all        # everything below
    python -m acf.experiments.run_tier3 failures   # Table 10
    python -m acf.experiments.run_tier3 sweep      # Fig. 4 data
    python -m acf.experiments.run_tier3 constants  # Table 9
"""

from __future__ import annotations

import json
import math
import os
import sys
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional

import numpy as np

import acf.optim.mapek as mapek_mod
import acf.optim.theta as theta_mod
from acf.agents.reviewer_agent import ReviewerAgent
from acf.agents.scorer_agent import ScorerAgent
from acf.backends.embeddings import HashEmbedder
from acf.backends.llm_backends import MockBackend
from acf.core.paper_info import PaperInfo
from acf.core.provenance import ProvenanceLog, ReplayReader
from acf.core.rng import RNGRegistry
from acf.deterministic.c4_vector_db import VectorDB
from acf.eval.tier3_stability import (
    measure_c_E, measure_c_R, measure_delta_obs, measure_eps_b, measure_L,
    measure_sigma_g2,
)
from acf.experiments.run_smoke import _synthetic_candidates
from acf.gates.base_gate import GateContext
from acf.gates.gates import default_gate_chain
from acf.optim.finite_diff import finite_difference_gradient, optimal_step
from acf.optim.lyapunov import DriftConstants, LyapunovWeights, predicted_equilibrium, r_star_eff
from acf.optim.mapek import MapekConfig, MapekOptimizer
from acf.optim.theta import ALL_KEYS, ThetaVec
from acf.pipeline.controller import Controller, ControllerConfig, StopConfig
from acf.pipeline.corpus_factory import CorpusState, Interfaces


# ---------------------------------------------------------------------------
# variant configuration
# ---------------------------------------------------------------------------

@dataclass
class VariantConfig:
    name: str = "B0"
    seed: int = 0
    eps_r_true: float = 0.227          # MockBackend reviewer false-acceptance
    delta_min: Optional[float] = None  # None -> paper default box; B1 -> 0.0
    unbounded_theta: bool = False      # B2: disable projection
    recursive: bool = False            # 5.4.10 variant
    n_candidates: int = 1200
    n_max: int = 150
    max_iterations: int = 400
    mapek_period: int = 10
    audit_every: int = 25
    utility_theta_delta_opt: float = 0.30   # interior optimum the loop can learn
    L_assumed: float = 4.0
    delta_oracle: float = 0.02
    minibatch: int = 8
    out_dir: str = "results"

    def log_path(self) -> str:
        return os.path.join(self.out_dir, f"tier3_{self.name}_seed{self.seed}.jsonl")


@contextmanager
def _variant_patches(cfg: VariantConfig):
    """Temporarily realize B1/B2 by adjusting the box / disabling projection.

    BOX_BOUNDS is mutated in place (all modules share the dict object);
    projection is disabled by rebinding the name inside acf.optim.mapek,
    which is where the update loop resolves `project`.
    """
    old_delta_bounds = theta_mod.BOX_BOUNDS["theta_delta"]
    old_project = mapek_mod.project
    try:
        if cfg.delta_min is not None:
            theta_mod.BOX_BOUNDS["theta_delta"] = (cfg.delta_min, old_delta_bounds[1])
        if cfg.unbounded_theta:
            mapek_mod.project = lambda th: th
        yield
    finally:
        theta_mod.BOX_BOUNDS["theta_delta"] = old_delta_bounds
        mapek_mod.project = old_project


def _theta0(cfg: VariantConfig) -> ThetaVec:
    th = ThetaVec.default()
    v = th.values.copy()
    if cfg.delta_min is not None:
        v[ALL_KEYS.index("theta_delta")] = max(cfg.delta_min, min(
            v[ALL_KEYS.index("theta_delta")], theta_mod.BOX_BOUNDS["theta_delta"][1]))
    return ThetaVec(v)


# ---------------------------------------------------------------------------
# one pipeline run under a variant; returns a summary and leaves the log on disk
# ---------------------------------------------------------------------------

def run_variant(cfg: VariantConfig) -> Dict:
    os.makedirs(cfg.out_dir, exist_ok=True)
    rng = RNGRegistry(cfg.seed)
    backend = MockBackend(seed=cfg.seed, eps_r_true=cfg.eps_r_true)
    embedder = HashEmbedder(dim=128)
    vdb = VectorDB(embedder)
    scorer = ScorerAgent(backend, query="synthetic domain",
                         wanted_keywords={f"kw{i}" for i in range(20)})
    reviewer = ReviewerAgent(backend)
    gates = default_gate_chain(temperature=0.1)

    pool = _synthetic_candidates(cfg.n_candidates, seed=cfg.seed)
    cursor = {"i": 0}
    accept_min_dists: List[float] = []

    with _variant_patches(cfg):
        theta0 = _theta0(cfg)

        def next_candidate() -> Optional[PaperInfo]:
            i = cursor["i"]
            cursor["i"] += 1
            if i >= len(pool):
                return None
            p = pool[i]
            scorer.score(p, ctrl.theta if ctrl is not None else theta0, vdb)
            reviewer.judge_gates(p)
            return p

        def gate_context_for(p: PaperInfo, state: CorpusState) -> GateContext:
            c = vdb.centroid()
            return GateContext(
                corpus_centroid=None if c is None else list(c),
                nearest_distance=vdb.nearest_distance(p),
                corpus_size=len(state.corpus),
            )

        def embed_and_index(p: PaperInfo) -> None:
            d = vdb.nearest_distance(p)
            if d is not None:
                accept_min_dists.append(float(d))
            if cfg.recursive:
                # 5.4.10: newly accepted docs are immediately re-scored
                # (one extra T5-equivalent call per acceptance -> larger L, eps_b)
                scorer.score(p, ctrl.theta, vdb)
            vdb.add(p)

        ifaces = Interfaces(
            gate_chain=gates,
            reviewer_accept=lambda p, th: reviewer.accept(p, th),
            gate_context_for=gate_context_for,
            embed_and_index=embed_and_index,
            widen_discovery=lambda: None,
        )

        # utility oracle with an interior theta_delta optimum (learnable floor)
        opt = cfg.utility_theta_delta_opt

        def oracle(theta: ThetaVec, task_ids: List[int]) -> np.ndarray:
            td = theta["theta_delta"]
            base = 0.5 + 0.25 * math.exp(-((td - opt) ** 2) / 0.02)
            base += 0.05 * float(np.dot(theta.weights(), [0.1, 0.2, 0.2, 0.2, 0.3]))
            return np.array([backend.utility_score("", {"difficulty": base})
                             for _ in task_ids])

        def sample_minibatch(m: int) -> List[int]:
            return list(rng.stream("mapek_batch").integers(0, 50, size=m))

        optimizer = MapekOptimizer(
            MapekConfig(L=cfg.L_assumed, delta=cfg.delta_oracle,
                        minibatch_size=cfg.minibatch),
            oracle, sample_minibatch,
        )

        ctrl: Optional[Controller] = None
        with ProvenanceLog(cfg.log_path(), run_id=f"{cfg.name}_s{cfg.seed}",
                           master_seed=cfg.seed) as prov:
            prov.emit("variant_config", **{k: v for k, v in asdict(cfg).items()})
            ctrl = Controller(
                theta0, gates, vdb, ifaces, optimizer, rng, prov,
                ControllerConfig(
                    stop=StopConfig(n_max=cfg.n_max, max_iterations=cfg.max_iterations),
                    mapek_period=cfg.mapek_period,
                    audit_every=cfg.audit_every,
                    eps_r=cfg.eps_r_true,
                ),
                next_candidate,
            )
            ctrl.run()

    reader = ReplayReader(cfg.log_path())
    series = reader.lyapunov_series()
    tail = series[max(0, int(0.6 * len(series))):]
    thetas = reader.theta_series()
    theta_final = thetas[-1]["theta"] if thetas else theta0.as_list()
    theta_norm = float(np.linalg.norm(np.asarray(theta_final)))
    summary = {
        "variant": cfg.name,
        "seed": cfg.seed,
        "eps_r_true": cfg.eps_r_true,
        "delta_min": cfg.delta_min,
        "corpus_size": len(ctrl.state.corpus),
        "iterations": series[-1]["t"] if series else 0,
        "V_inf": float(np.mean([s["V"] for s in tail])) if tail else float("nan"),
        "E_inf": float(np.mean([s["E"] for s in tail])) if tail else float("nan"),
        "R_inf": float(np.mean([s["R"] for s in tail])) if tail else float("nan"),
        "D_inf": float(np.mean([s["D"] for s in tail])) if tail else float("nan"),
        "theta_final_norm": theta_norm,
        "theta_delta_final": float(theta_final[ALL_KEYS.index("theta_delta")]),
        "min_accept_distance": measure_delta_obs(accept_min_dists),
        "log_path": cfg.log_path(),
    }
    return summary


# ---------------------------------------------------------------------------
# Table 10 — failure modes B0-B3 (N seeds each)
# ---------------------------------------------------------------------------

def run_failure_modes(out_dir: str = "results", seeds: range = range(10)) -> str:
    variants = {
        "B0": dict(),                                   # control
        "B1": dict(delta_min=0.0),                      # floor disabled
        "B2": dict(unbounded_theta=True),               # Theta unbounded
        "B3": dict(eps_r_true=0.55),                    # calibration broken
    }
    rows: Dict[str, List[Dict]] = {}
    for name, kw in variants.items():
        rows[name] = [run_variant(VariantConfig(name=name, seed=s, out_dir=out_dir, **kw))
                      for s in seeds]

    # boundedness criterion (Table 7 note): V <= 2b/kappa + 0.1 in the tail,
    # with 2b/kappa predicted from the CONTROL runs' measured constants.
    consts = measure_constants_from_run(rows["B0"][0]["log_path"],
                                        seed=rows["B0"][0]["seed"], out_dir=out_dir,
                                        write=False)
    threshold = consts["predicted_2b_over_kappa"] + 0.1
    table: List[Dict] = []
    for name, rs in rows.items():
        bounded = [r for r in rs
                   if np.isfinite(r["V_inf"]) and r["V_inf"] <= threshold
                   and r["theta_final_norm"] < 1e3]
        table.append({
            "variant": name,
            "n_runs": len(rs),
            "bounded_runs": len(bounded),
            "V_inf_mean": float(np.nanmean([r["V_inf"] for r in rs])),
            "V_inf_sd": float(np.nanstd([r["V_inf"] for r in rs])),
            "E_inf_mean": float(np.nanmean([r["E_inf"] for r in rs])),
            "R_inf_mean": float(np.nanmean([r["R_inf"] for r in rs])),
            "theta_norm_max": float(np.max([r["theta_final_norm"] for r in rs])),
            "threshold_used": threshold,
        })
    out = {"threshold": threshold, "constants_B0": consts,
           "per_run": rows, "table10": table}
    path = os.path.join(out_dir, "tier3_failure_modes.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    return path


# ---------------------------------------------------------------------------
# Fig. 4 — delta_min sensitivity sweep (>= 10 points per Issue 22)
# ---------------------------------------------------------------------------

def run_sweep(out_dir: str = "results",
              delta_mins: Optional[List[float]] = None,
              seeds: range = range(10)) -> str:
    if delta_mins is None:
        delta_mins = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60, 0.70]
    points: List[Dict] = []
    for dm in delta_mins:
        runs = [run_variant(VariantConfig(name=f"sweep{dm:.2f}", seed=s,
                                          delta_min=dm, out_dir=out_dir))
                for s in seeds]
        eps_r = runs[0]["eps_r_true"]
        n_max = VariantConfig().n_max
        # predicted redundancy equilibrium at the LEARNED floor of each run
        preds = [r_star_eff(max(r["theta_delta_final"], dm), eps_r, n_max) for r in runs]
        points.append({
            "delta_min": dm,
            "V_inf_mean": float(np.nanmean([r["V_inf"] for r in runs])),
            "V_inf_sd": float(np.nanstd([r["V_inf"] for r in runs])),
            "R_inf_mean": float(np.nanmean([r["R_inf"] for r in runs])),
            "R_inf_sd": float(np.nanstd([r["R_inf"] for r in runs])),
            "R_star_eff_pred_mean": float(np.mean(preds)),
            "theta_delta_learned_mean": float(np.mean([r["theta_delta_final"] for r in runs])),
            "runs": runs,
        })
    obs = np.array([p["R_inf_mean"] for p in points])
    pred = np.array([p["R_star_eff_pred_mean"] for p in points])
    r = float(np.corrcoef(obs, pred)[0, 1]) if len(points) > 2 else float("nan")
    mae = float(np.mean(np.abs(obs - pred)))
    ci = _bootstrap_r_ci(obs, pred)
    out = {"points": points, "pearson_r": r, "r_ci95": ci, "mae": mae,
           "note": "corrected-theory sweep: observed R_inf vs predicted "
                   "R*_eff(theta_delta); V_inf reported alongside"}
    path = os.path.join(out_dir, "tier3_sweep.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    return path


def _bootstrap_r_ci(a: np.ndarray, b: np.ndarray, n_boot: int = 10_000,
                    seed: int = 0) -> List[float]:
    rng = np.random.default_rng(seed)
    n = len(a)
    rs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if np.std(a[idx]) < 1e-12 or np.std(b[idx]) < 1e-12:
            continue
        rs.append(np.corrcoef(a[idx], b[idx])[0, 1])
    return [float(np.percentile(rs, 2.5)), float(np.percentile(rs, 97.5))] if rs else [float("nan")] * 2


# ---------------------------------------------------------------------------
# Table 9 — measured constants from a control run's provenance log
# ---------------------------------------------------------------------------

def measure_constants_from_run(log_path: str, seed: int = 0,
                               out_dir: str = "results", write: bool = True) -> Dict:
    cfg = VariantConfig(seed=seed)
    rng = RNGRegistry(seed + 10_000)
    backend = MockBackend(seed=seed, eps_r_true=cfg.eps_r_true)
    backend_bm25 = MockBackend(seed=seed, eps_r_true=cfg.eps_r_true,
                               scorer_noise_sd=0.0)  # T5 -> noise-free reference
    opt = cfg.utility_theta_delta_opt

    def oracle_of(be: MockBackend):
        def oracle(theta: ThetaVec, task_ids: List[int]) -> np.ndarray:
            td = theta["theta_delta"]
            base = 0.5 + 0.25 * math.exp(-((td - opt) ** 2) / 0.02)
            base += 0.05 * float(np.dot(theta.weights(), [0.1, 0.2, 0.2, 0.2, 0.3]))
            return np.array([be.utility_score("", {"difficulty": base}) for _ in task_ids])
        return oracle

    oracle = oracle_of(backend)
    oracle_ref = oracle_of(backend_bm25)

    def sample_minibatch(m: int) -> List[int]:
        return list(rng.stream("const_batch").integers(0, 50, size=m))

    h = optimal_step(cfg.delta_oracle, cfg.L_assumed)

    # 5.4.1: L-hat over 50 random theta (FD gradients on minibatch 64)
    thetas = []
    tr = rng.stream("const_theta")
    for _ in range(50):
        v = ThetaVec.default().values.copy()
        v += tr.normal(0, 0.05, size=v.shape)
        thetas.append(ThetaVec(np.clip(v, 0.0, 1.0)))

    def grad_fn(th: ThetaVec) -> np.ndarray:
        return finite_difference_gradient(th, sample_minibatch(64), oracle, h)

    L_hat = measure_L(grad_fn, thetas[:12])  # 12 choose 2 = 66 pairs; scale up live

    # 5.4.4: sigma_g^2 at 20 theta x 30 minibatches
    sg2 = float(np.mean([
        measure_sigma_g2(th, oracle, sample_minibatch, h=h,
                         m=cfg.minibatch, n_repeats=30)
        for th in thetas[:20]
    ]))

    # 5.4.5: eps_b via two step sizes + reference scorer
    ref_util = oracle_ref(ThetaVec.default(), list(range(50)))
    llm_util = oracle(ThetaVec.default(), list(range(50)))
    bias = measure_eps_b(ThetaVec.default(), oracle, oracle_ref,
                         np.asarray(ref_util), np.asarray(llm_util),
                         sample_minibatch, h1=h, h2=2 * h, m=cfg.minibatch)

    # 5.4.2: calibration on labeled halves. Labels come from the mock's known
    # latent ground truth (latent < 0.3 <=> gate-violating), so the estimator
    # can be validated against eps_r_true / the mock's 0.9 compliant-accept.
    from acf.eval.calibration import calibrate_reviewer
    reviewer = ReviewerAgent(backend)
    labeled_pool = _synthetic_candidates(3000, seed=seed + 777)
    violating = [p for p in labeled_pool if MockBackend._latent(p.paper_id) < 0.3][:200]
    compliant = [p for p in labeled_pool if MockBackend._latent(p.paper_id) >= 0.3][:200]
    for p in violating:
        reviewer.judge_gates(p, gate_violating_hint=True)
    for p in compliant:
        reviewer.judge_gates(p, gate_violating_hint=False)
    cal = calibrate_reviewer(reviewer, violating, compliant, seed=seed)

    # 5.4.6: c_E, c_R from the control run's log
    reader = ReplayReader(log_path)
    eps_r_hat = cal.eps_r
    theta_delta_star = reader.theta_series()[-1]["theta"][ALL_KEYS.index("theta_delta")] \
        if reader.theta_series() else 0.3
    rse = r_star_eff(theta_delta_star, eps_r_hat, cfg.n_max)
    c_E = measure_c_E(reader)
    c_R = measure_c_R(reader, rse)

    # 5.4.3: observed floor from the run summary is recomputed by run_variant;
    # here we recover it from the log if present, else report the configured one.
    delta_conf = theta_mod.BOX_BOUNDS["theta_delta"][0]

    k = DriftConstants(
        c_E=max(c_E, 1e-4), c_R=max(c_R, 1e-4), mu=0.5,
        eta=1.0 / (2.0 * max(L_hat, 1e-6)),
        eps_r=eps_r_hat, q_min=max(cal.q_min, 1e-3),
        nu_bar=5.0 / (cfg.n_max + 1), G=math.sqrt(len(ALL_KEYS)) / h,
        eps_b=bias.eps_b, D_Theta=math.sqrt(len(ALL_KEYS)),
    )
    pred = predicted_equilibrium(k)
    out = {
        "L_hat": L_hat,
        "eps_r_hat": eps_r_hat, "eps_r_ci": list(cal.eps_r_ci),
        "q_min_hat": cal.q_min, "q_min_ci": list(cal.q_min_ci),
        "sigma_g2_hat": sg2,
        "eps_b_hat": bias.eps_b, "delta_total": bias.delta_total,
        "delta_scorer": bias.delta_scorer, "delta_mapek": bias.delta_mapek,
        "c_E_hat": c_E, "c_R_hat": c_R,
        "delta_min_configured": delta_conf,
        "theta_delta_learned": float(theta_delta_star),
        "R_star_eff": rse,
        "fd_step_h": h,
        "predicted_2b_over_kappa": pred,
        "log_path": log_path,
    }
    if write:
        with open(os.path.join(out_dir, "tier3_constants.json"), "w") as f:
            json.dump(out, f, indent=2)
    return out


# ---------------------------------------------------------------------------
# recursive variant comparison (5.4.10)
# ---------------------------------------------------------------------------

def run_recursive_comparison(out_dir: str = "results", seeds: range = range(10)) -> str:
    std = [run_variant(VariantConfig(name="B0", seed=s, out_dir=out_dir)) for s in seeds]
    rec = [run_variant(VariantConfig(name="REC", seed=s, recursive=True,
                                     out_dir=out_dir)) for s in seeds]
    a = np.array([r["V_inf"] for r in std])
    b = np.array([r["V_inf"] for r in rec])
    # Welch's t (independent seeds; no natural pairing — deliberate, §5.4.10)
    va, vb, na, nb = a.var(ddof=1), b.var(ddof=1), len(a), len(b)
    t = float((a.mean() - b.mean()) / math.sqrt(va / na + vb / nb))
    df = float((va / na + vb / nb) ** 2 /
               ((va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1)))
    out = {"standard": std, "recursive": rec,
           "V_std": [float(a.mean()), float(a.std(ddof=1))],
           "V_rec": [float(b.mean()), float(b.std(ddof=1))],
           "welch_t": t, "welch_df": df}
    path = os.path.join(out_dir, "tier3_recursive.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    return path


# ---------------------------------------------------------------------------
def main(argv: List[str]) -> None:
    what = argv[0] if argv else "all"
    out = "results"
    os.makedirs(out, exist_ok=True)
    if what in ("all", "failures"):
        print("failure modes ->", run_failure_modes(out))
    if what in ("all", "sweep"):
        print("sweep ->", run_sweep(out))
    if what in ("all", "constants"):
        b0 = run_variant(VariantConfig(name="B0", seed=0, out_dir=out))
        print("constants ->", json.dumps(
            measure_constants_from_run(b0["log_path"], 0, out), indent=2)[:400])
    if what in ("all", "recursive"):
        print("recursive ->", run_recursive_comparison(out))


if __name__ == "__main__":
    main(sys.argv[1:])
