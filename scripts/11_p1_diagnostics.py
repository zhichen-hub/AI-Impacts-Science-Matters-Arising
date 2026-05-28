"""Pillar 1 diagnostics: stratified comparison and linear-in-n alternatives.

Purpose : two diagnostics that complement the GLM headline (12_p1_glm_headline.py).
Inputs  : data/processed/eg_per_focal.pkl
Outputs : results/p1/p1_stratified.csv
          results/p1/p1_incident_degree.csv
          results/status/11_p1_diagnostics_status.json

Two diagnostics that complement the GLM headline (12_p1_glm_headline.py):

1. log10(n) x era stratified comparison of AI vs non-AI EG. Trims bins
   with min(n_AI, n_nonAI) < 30. If the AI-minus-nonAI gap is large in
   raw aggregates but collapses within bins, the original ~22% gap is a
   normalization artifact.

2. Linear-in-n alternative engagement metrics derived from the per-citing
   in-family INCIDENT degree d_i = |refs(i) ∩ (C(f) \\ {i})|, which satisfies
   sum(d_i) = 2k (each engaged tie contributes to both endpoints):
       mean_d_f       = 2k / n              (linear in n)
       median_d_f
       frac_engaged_f = mean over i of 1[d_i > 0]
       p_f            = mean_d_f / (n - 1)  ~ EG when k small
   If the AI vs non-AI gap is much smaller on these metrics than on EG,
   the dominant share of the published EG gap is attributable to the
   C(n,2) denominator under a constant per-citing-paper incident-burden
   baseline (k ~ m*n => EG ~ 2m/n).

   NB: this is incident degree, not out-degree. The true out-degree (only the
   later paper of each tie gets +1) would satisfy k = sum(d_out_i); we
   report incident degree because it is the linear-in-n quantity that
   directly anchors the EG denominator argument.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

_HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("_paths", _HERE / "00_paths.py")
_paths = importlib.util.module_from_spec(spec)
sys.modules["_paths"] = _paths
spec.loader.exec_module(_paths)


def stratified_compare(per_focal: pd.DataFrame) -> pd.DataFrame:
    """log10(n) x era binned AI vs non-AI EG comparison."""
    rows: list[dict] = []
    # Raw aggregate by role
    for role, g in per_focal.groupby("focal_role"):
        rows.append({
            "scope": "RAW_ALL",
            "era": "all",
            "log_n_bin": "all",
            "role": role,
            "n_focals": int(len(g)),
            "mean_eg": float(g["eg"].mean()),
            "median_eg": float(g["eg"].median()),
            "mean_n_citing": float(g["n_citing"].mean()),
        })

    # Bin x era x role
    for (era, bin_label), cell in per_focal.groupby(["focal_era", "log_n_bin"]):
        ai = cell[cell["focal_role"].eq("AI")]
        non = cell[cell["focal_role"].eq("nonAI")]
        if min(len(ai), len(non)) < 30:
            rows.append({
                "scope": "BIN",
                "era": str(era),
                "log_n_bin": str(bin_label),
                "role": "trimmed_low_support",
                "n_ai": int(len(ai)),
                "n_nonai": int(len(non)),
            })
            continue
        try:
            mw = stats.mannwhitneyu(ai["eg"], non["eg"], alternative="two-sided")
            u_stat = float(mw.statistic)
            p_val = float(mw.pvalue)
        except Exception:
            u_stat = np.nan
            p_val = np.nan
        rows.append({
            "scope": "BIN",
            "era": str(era),
            "log_n_bin": str(bin_label),
            "role": "compare",
            "n_ai": int(len(ai)),
            "n_nonai": int(len(non)),
            "mean_eg_ai": float(ai["eg"].mean()),
            "mean_eg_nonai": float(non["eg"].mean()),
            "median_eg_ai": float(ai["eg"].median()),
            "median_eg_nonai": float(non["eg"].median()),
            "ai_minus_nonai_mean": float(ai["eg"].mean() - non["eg"].mean()),
            "pct_diff_vs_nonai": float(100 * (ai["eg"].mean() - non["eg"].mean()) / non["eg"].mean()) if non["eg"].mean() else np.nan,
            "mannwhitney_u": u_stat,
            "mannwhitney_p": p_val,
            "mean_n_citing_ai": float(ai["n_citing"].mean()),
            "mean_n_citing_nonai": float(non["n_citing"].mean()),
        })
    return pd.DataFrame(rows)


def incident_degree_compare(per_focal: pd.DataFrame) -> pd.DataFrame:
    """AI vs non-AI comparison on linear-in-n incident-degree metrics."""
    df = per_focal.copy()
    df["p_alt"] = df["mean_incident_deg"] / (df["n_citing"] - 1).replace(0, np.nan)
    metrics = ["eg", "mean_incident_deg", "median_incident_deg", "frac_engaged_citing", "p_alt"]

    rows: list[dict] = []

    # Raw aggregate
    for metric in metrics:
        ai_v = df[df["focal_role"].eq("AI")][metric].dropna()
        non_v = df[df["focal_role"].eq("nonAI")][metric].dropna()
        if len(ai_v) == 0 or len(non_v) == 0:
            continue
        try:
            mw = stats.mannwhitneyu(ai_v, non_v, alternative="two-sided")
            p = float(mw.pvalue)
        except Exception:
            p = np.nan
        rows.append({
            "scope": "RAW_ALL",
            "log_n_bin": "all",
            "metric": metric,
            "n_ai": int(len(ai_v)),
            "n_nonai": int(len(non_v)),
            "mean_ai": float(ai_v.mean()),
            "mean_nonai": float(non_v.mean()),
            "median_ai": float(ai_v.median()),
            "median_nonai": float(non_v.median()),
            "ai_minus_nonai_mean": float(ai_v.mean() - non_v.mean()),
            "pct_diff_vs_nonai": float(100 * (ai_v.mean() - non_v.mean()) / non_v.mean()) if non_v.mean() else np.nan,
            "mannwhitney_p": p,
        })

    # Within bin
    for bin_label, cell in df.groupby("log_n_bin"):
        ai = cell[cell["focal_role"].eq("AI")]
        non = cell[cell["focal_role"].eq("nonAI")]
        if min(len(ai), len(non)) < 30:
            continue
        for metric in metrics:
            ai_v = ai[metric].dropna()
            non_v = non[metric].dropna()
            if len(ai_v) == 0 or len(non_v) == 0:
                continue
            try:
                mw = stats.mannwhitneyu(ai_v, non_v, alternative="two-sided")
                p = float(mw.pvalue)
            except Exception:
                p = np.nan
            rows.append({
                "scope": "BIN",
                "log_n_bin": str(bin_label),
                "metric": metric,
                "n_ai": int(len(ai_v)),
                "n_nonai": int(len(non_v)),
                "mean_ai": float(ai_v.mean()),
                "mean_nonai": float(non_v.mean()),
                "median_ai": float(ai_v.median()),
                "median_nonai": float(non_v.median()),
                "ai_minus_nonai_mean": float(ai_v.mean() - non_v.mean()),
                "pct_diff_vs_nonai": float(100 * (ai_v.mean() - non_v.mean()) / non_v.mean()) if non_v.mean() else np.nan,
                "mannwhitney_p": p,
            })
    return pd.DataFrame(rows)


def main() -> None:
    _paths.ensure_dirs()

    per_focal = pd.read_pickle(_paths.EG_PER_FOCAL)
    if per_focal.empty:
        raise RuntimeError("Empty eg_per_focal.pkl; run 07_compute_eg_per_focal.py first")

    per_focal = per_focal[per_focal["n_citing"] >= _paths.EG_MIN_CITATION].copy()
    edges = _paths.EG_LOG_N_BIN_EDGES
    labels = _paths.EG_LOG_N_BIN_LABELS
    per_focal["log_n_bin"] = pd.cut(per_focal["log10_n"], bins=edges, labels=labels, include_lowest=True)

    strat = stratified_compare(per_focal)
    strat.to_csv(_paths.REPORTS_P1 / "p1_stratified.csv", index=False, encoding="utf-8-sig")

    incdeg = incident_degree_compare(per_focal)
    incdeg.to_csv(_paths.REPORTS_P1 / "p1_incident_degree.csv", index=False, encoding="utf-8-sig")

    status = {
        "status": "completed",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "stratified_rows": int(len(strat)),
        "stratified_bins_compared": int((strat["role"] == "compare").sum()) if "role" in strat.columns else 0,
        "stratified_bins_trimmed": int((strat["role"] == "trimmed_low_support").sum()) if "role" in strat.columns else 0,
        "incident_degree_rows": int(len(incdeg)),
    }
    (_paths.REPORTS_STATUS / "11_p1_diagnostics_status.json").write_text(
        json.dumps(status, indent=2), encoding="utf-8"
    )
    print(json.dumps(status, indent=2))


if __name__ == "__main__":
    main()
