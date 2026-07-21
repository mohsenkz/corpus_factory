"""LaTeX table emitters. Each function reads the Tier-3 driver JSON and
returns/writes a LaTeX fragment that drops into the paper — the mechanism by
which the [fill] placeholders get replaced by computed values.

Currently covers the formal-analysis tables (Table 9 constants, Table 10
failure modes, the recursive-variant sentence of 5.4.10). Tier-1/Tier-2 table
emitters land with their harnesses in the next round.
"""

from __future__ import annotations

import json
import os
from typing import Dict


def _f(x, nd=3) -> str:
    try:
        return f"{float(x):.{nd}f}"
    except (TypeError, ValueError):
        return r"\textbf{[fill]}"


def _ci(pair, nd=3) -> str:
    try:
        lo, hi = pair
        return f"[{float(lo):.{nd}f}, {float(hi):.{nd}f}]"
    except Exception:
        return "---"


def table9_constants(constants_path: str = "results/tier3_constants.json",
                     out_path: str = "results/table9_constants.tex") -> str:
    c: Dict = json.load(open(constants_path))
    rows = [
        (r"$\hat L$ (95th pct.\ finite diff.)", _f(c.get("L_hat")), "---", r"\S5.4.1"),
        (r"$\hat\epsilon_r$", _f(c.get("eps_r_hat")), _ci(c.get("eps_r_ci")), r"\S5.4.2"),
        (r"$\hat q_{\min}$", _f(c.get("q_min_hat")), _ci(c.get("q_min_ci")), r"\S5.4.2"),
        (r"$\hat\delta^{\mathrm{obs}}_{\min}$ vs.\ configured $\delta_{\min}$",
         _f(c.get("theta_delta_learned")) + " / " + _f(c.get("delta_min_configured")),
         "---", r"\S5.4.3"),
        (r"$\hat\sigma_g^{2}$", _f(c.get("sigma_g2_hat"), 4), "---", r"\S5.4.4"),
        (r"$\hat\varepsilon_b$", _f(c.get("eps_b_hat"), 4), "---", r"\S5.4.5"),
        (r"$\hat\Delta_{\mathrm{scorer}}$ / $\hat\Delta_{\mathrm{MAPEK}}$",
         _f(c.get("delta_scorer"), 4) + " / " + _f(c.get("delta_mapek"), 4),
         "---", r"\S5.4.5"),
        (r"$\hat c_E$ / $\hat c_R$",
         _f(c.get("c_E_hat"), 4) + " / " + _f(c.get("c_R_hat"), 4), "---", r"\S5.4.6"),
    ]
    body = "\n".join(f"{a} & {b} & {ci} & {proto} \\\\" for a, b, ci, proto in rows)
    tex = (
        "\\begin{table}[t]\n"
        "\\caption{Measured analytical constants (Tier 3). Each estimate is\n"
        "obtained by the protocol of the indicated subsection from the released\n"
        "provenance logs.}\n\\label{tab:constants}\n"
        "\\begin{tabular}{lccl}\n\\toprule\n"
        "Constant & Estimate & 95\\% CI & Protocol \\\\\n\\midrule\n"
        f"{body}\n\\midrule\n"
        f"Predicted $2b/\\kappa$ (Thm.~4.19) & \\multicolumn{{3}}{{l}}"
        f"{{{_f(c.get('predicted_2b_over_kappa'))}}} \\\\\n"
        "\\bottomrule\n\\end{tabular}\n\\end{table}\n"
    )
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    open(out_path, "w").write(tex)
    return out_path


def table10_failure_modes(fm_path: str = "results/tier3_failure_modes.json",
                          out_path: str = "results/table10_failure_modes.tex") -> str:
    data = json.load(open(fm_path))
    by = {r["variant"]: r for r in data["table10"]}
    rse = data["constants_B0"].get("R_star_eff")

    def row(v, violation, predicted, observed):
        return f"{v} & {violation} & {predicted} & {observed} \\\\"

    b0, b1, b2, b3 = by["B0"], by["B1"], by["B2"], by["B3"]
    rows = [
        row("B0 (control)", "none",
            f"$V_\\infty \\approx {_f(data['constants_B0'].get('predicted_2b_over_kappa'), 2)}$",
            f"${_f(b0['V_inf_mean'], 2)} \\pm {_f(b0['V_inf_sd'], 2)}$"),
        row("B1", r"$\delta_{\min}=0$ (floor disabled)",
            r"$\mathcal R \to R^*_{\mathrm{eff}} \approx 1$",
            f"$\\mathcal R_\\infty = {_f(b1['R_inf_mean'], 2)}$"),
        row("B2", r"unbounded $\Theta$", r"$\|\theta_t\| \to \infty$ possible",
            f"diverged in {b2['n_runs'] - b2['bounded_runs']}/{b2['n_runs']} runs "
            f"(max $\\|\\theta\\| = {_f(b2['theta_norm_max'], 1)}$)"),
        row("B3", r"$\epsilon_r \approx 0.55$",
            r"$E \to \epsilon_r/(q_{\min} c_E)$",
            f"$E_\\infty = {_f(b3['E_inf_mean'], 2)}$; "
            f"{b3['n_runs'] - b3['bounded_runs']}/{b3['n_runs']} unbounded"),
    ]
    tex = (
        "\\begin{table}[t]\n"
        "\\caption{Tier 3: Predicted vs.\\ observed failure modes when\n"
        "assumptions are violated. $N=%d$ runs per variant; boundedness\n"
        "criterion $V(x_t) \\le 2b/\\kappa + 0.1$ in the trajectory tail, with\n"
        "$2b/\\kappa$ computed from the control-run constants (Table~9);\n"
        "$R^*_{\\mathrm{eff}} = %s$ at the learned floor.}\n"
        "\\label{tab:failure}\n"
        "\\begin{tabular}{llll}\n\\toprule\n"
        "Variant & Violation & Predicted & Observed \\\\\n\\midrule\n"
        "%s\n\\bottomrule\n\\end{tabular}\n\\end{table}\n"
    ) % (by["B0"]["n_runs"], _f(rse, 3), "\n".join(rows))
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    open(out_path, "w").write(tex)
    return out_path


def recursive_sentence(rec_path: str = "results/tier3_recursive.json") -> str:
    d = json.load(open(rec_path))
    (ms, ss), (mr, sr) = d["V_std"], d["V_rec"]
    return (
        f"$V_\\infty = {mr:.2f} \\pm {sr:.2f}$ vs.\\ ${ms:.2f} \\pm {ss:.2f}$ "
        f"(two-sample Welch $t$-test, $t({d['welch_df']:.1f}) = {d['welch_t']:.2f}$)"
    )


if __name__ == "__main__":
    print(table9_constants())
    print(table10_failure_modes())
