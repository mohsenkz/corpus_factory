"""Paper figures (Section 5.4). Everything is read from provenance logs and
the Tier-3 driver JSON — figures never re-run the pipeline.

Fig. 3: mean Lyapunov trajectory V(x_t) with a 95% band across runs and the
        predicted equilibrium 2b/kappa (from tier3_constants.json) as a
        dashed line.
Fig. 4: sensitivity sweep. Corrected-theory version (Issue 19): observed
        redundancy equilibrium R_inf vs the predicted curve
        R*_eff(theta_delta); the legacy V_inf panel is emitted alongside.
"""

from __future__ import annotations

import glob
import json
import os
from typing import Dict, List, Optional

import numpy as np

from acf.core.provenance import ReplayReader


def _series_matrix(log_paths: List[str]) -> Dict[str, np.ndarray]:
    """Stack V(x_t) across runs on the common iteration prefix."""
    series = [ReplayReader(p).lyapunov_series() for p in log_paths]
    series = [s for s in series if s]
    if not series:
        raise ValueError("no lyapunov records found in the given logs")
    T = min(len(s) for s in series)
    V = np.stack([[rec["V"] for rec in s[:T]] for s in series])
    t = np.array([rec["t"] for rec in series[0][:T]])
    return {"t": t, "V": V}


def fig3_lyapunov(
    out_path: str = "results/fig3_lyapunov.png",
    log_glob: str = "results/tier3_B0_seed*.jsonl",
    constants_path: str = "results/tier3_constants.json",
) -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    paths = sorted(glob.glob(log_glob))
    if not paths:
        raise FileNotFoundError(f"no logs match {log_glob} — run run_tier3 first")
    m = _series_matrix(paths)
    t, V = m["t"], m["V"]
    mean = V.mean(axis=0)
    lo, hi = np.percentile(V, 2.5, axis=0), np.percentile(V, 97.5, axis=0)

    pred: Optional[float] = None
    if os.path.exists(constants_path):
        pred = json.load(open(constants_path)).get("predicted_2b_over_kappa")

    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    ax.plot(t, mean, lw=2, label=r"mean $V(x_t)$ across %d runs" % V.shape[0])
    ax.fill_between(t, lo, hi, alpha=0.25, label="95% band")
    if pred is not None and np.isfinite(pred):
        ax.axhline(pred, ls="--", color="k",
                   label=r"predicted $2b/\kappa$ = %.3f" % pred)
    ax.set_xlabel("iteration $t$")
    ax.set_ylabel(r"$V(x_t)$")
    ax.legend(frameon=False)
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def fig4_sensitivity(
    out_path: str = "results/fig4_sensitivity.png",
    sweep_path: str = "results/tier3_sweep.json",
) -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = json.load(open(sweep_path))
    pts = data["points"]
    dm = np.array([p["delta_min"] for p in pts])
    R_obs = np.array([p["R_inf_mean"] for p in pts])
    R_sd = np.array([p["R_inf_sd"] for p in pts])
    R_pred = np.array([p["R_star_eff_pred_mean"] for p in pts])
    V_obs = np.array([p["V_inf_mean"] for p in pts])
    V_sd = np.array([p["V_inf_sd"] for p in pts])

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 4.0))
    a1.errorbar(dm, R_obs, yerr=R_sd, fmt="o-", capsize=3,
                label=r"observed $\mathcal{R}_\infty$")
    a1.plot(dm, R_pred, "k--", label=r"predicted $R^*_{\mathrm{eff}}(\theta_\delta)$")
    a1.set_xlabel(r"$\delta_{\min}$")
    a1.set_ylabel("redundancy equilibrium")
    a1.set_title(r"$r=%.2f$ (95%% CI [%.2f, %.2f]), MAE $=%.3f$"
                 % (data["pearson_r"], data["r_ci95"][0], data["r_ci95"][1],
                    data["mae"]), fontsize=10)
    a1.legend(frameon=False, fontsize=9)

    a2.errorbar(dm, V_obs, yerr=V_sd, fmt="s-", color="tab:orange", capsize=3,
                label=r"observed $V_\infty$ (hinge form)")
    a2.set_xlabel(r"$\delta_{\min}$")
    a2.set_ylabel(r"$V_\infty$")
    a2.legend(frameon=False, fontsize=9)

    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


if __name__ == "__main__":
    print(fig3_lyapunov())
    print(fig4_sensitivity())
