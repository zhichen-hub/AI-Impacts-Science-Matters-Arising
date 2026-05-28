"""Pillar 1 IPTW / NN-match balance diagnostics.

Purpose : provide standard causal-inference balance diagnostics that document
          how well the matched / IPTW samples used in the Pillar 1 ladder
          remove confounding on log10_n, year, and venue stratum. Reviewers in
          round 3 asked for explicit SMD-before/after, propensity overlap, and
          effective sample size (ESS).

Inputs  : data/processed/eg_per_focal.pkl
Outputs : results/p1/p1_iptw_balance.csv     - SMD before & after IPTW
          results/p1/p1_iptw_propensity.csv  - propensity-overlap quantiles
                                                + ESS (raw vs trimmed)
          results/p1/p1_nnmatch_balance.csv  - SMD before & after NN-matching
                                                (paired neighbours on the 3 covariates)
          results/status/12d_p1_iptw_balance_status.json

Definitions:
  - Standardised mean difference (SMD) for a continuous covariate:
      SMD = (mean_AI - mean_non) / sqrt((var_AI + var_non) / 2)
    For a categorical covariate, computed per level on indicator variables.
    Conventional balance threshold: |SMD| < 0.1.
  - IPTW weight: w = 1 / e(x) if AI, 1 / (1 - e(x)) if non-AI, with
    e(x) ∈ [0.1, 0.9] trimming (matching the ladder in 12_p1_glm_headline).
  - ESS = (Σ w)^2 / Σ w^2. ESS / n captures weight concentration.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder
from sklearn.neighbors import NearestNeighbors

_HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("_paths", _HERE / "00_paths.py")
_paths = importlib.util.module_from_spec(spec)
sys.modules["_paths"] = _paths
spec.loader.exec_module(_paths)


PS_TRIM_LO = 0.10
PS_TRIM_HI = 0.90


def _smd_continuous(x: np.ndarray, t: np.ndarray, w: np.ndarray | None = None) -> float:
    if w is None:
        w = np.ones_like(x, dtype=float)
    mask_t = t == 1
    mask_c = t == 0
    if mask_t.sum() == 0 or mask_c.sum() == 0:
        return float("nan")
    wt = w[mask_t]
    wc = w[mask_c]
    xt = x[mask_t]
    xc = x[mask_c]
    mean_t = float(np.average(xt, weights=wt))
    mean_c = float(np.average(xc, weights=wc))
    var_t = float(np.average((xt - mean_t) ** 2, weights=wt))
    var_c = float(np.average((xc - mean_c) ** 2, weights=wc))
    denom = float(np.sqrt(max((var_t + var_c) / 2.0, 1e-12)))
    return (mean_t - mean_c) / denom if denom > 0 else float("nan")


def _smd_binary(x: np.ndarray, t: np.ndarray, w: np.ndarray | None = None) -> float:
    if w is None:
        w = np.ones_like(x, dtype=float)
    mask_t = t == 1
    mask_c = t == 0
    if mask_t.sum() == 0 or mask_c.sum() == 0:
        return float("nan")
    p_t = float(np.average(x[mask_t], weights=w[mask_t]))
    p_c = float(np.average(x[mask_c], weights=w[mask_c]))
    denom = float(np.sqrt(max((p_t * (1 - p_t) + p_c * (1 - p_c)) / 2.0, 1e-12)))
    return (p_t - p_c) / denom if denom > 0 else float("nan")


def _ess(w: np.ndarray) -> float:
    if len(w) == 0:
        return 0.0
    s = float(np.sum(w))
    s2 = float(np.sum(w * w))
    return (s * s) / s2 if s2 > 0 else 0.0


def build_design(df: pd.DataFrame) -> tuple[np.ndarray, list[str], pd.DataFrame]:
    """Return X (one-hot), feature names, and a tidy long-form covariate frame."""
    df = df.copy()
    df["log10_n"] = np.log10(df["n_citing"].astype(float))
    df["year_str"] = df["focal_publication_year"].astype(int).astype(str)
    df["venue_str"] = df["focal_venue_size_stratum"].astype(str)

    cont = df[["log10_n"]].to_numpy(dtype=float)
    ohe = OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore")
    cat = ohe.fit_transform(df[["year_str", "venue_str"]])
    cat_names = list(ohe.get_feature_names_out(["year_str", "venue_str"]))
    feat_names = ["log10_n"] + cat_names
    X = np.hstack([cont, cat])

    # Tidy frame for SMD: log10_n (cont), year_* (binary), venue_* (binary)
    parts = [pd.DataFrame({"covariate": ["log10_n"], "kind": ["continuous"]})]
    for name in cat_names:
        parts.append(pd.DataFrame({"covariate": [name], "kind": ["binary"]}))
    cov_meta = pd.concat(parts, ignore_index=True)
    return X, feat_names, cov_meta


def fit_propensity(X: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, LogisticRegression]:
    lr = LogisticRegression(penalty="l2", C=1.0, solver="lbfgs", max_iter=500)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lr.fit(X, t)
    e = lr.predict_proba(X)[:, 1]
    e = np.clip(e, 1e-6, 1 - 1e-6)
    return e, lr


def iptw_weights(e: np.ndarray, t: np.ndarray, lo: float, hi: float) -> tuple[np.ndarray, np.ndarray]:
    """Return (weight, keep_mask) for trimmed IPTW."""
    keep = (e >= lo) & (e <= hi)
    w = np.where(t == 1, 1.0 / e, 1.0 / (1.0 - e))
    w = np.where(keep, w, 0.0)
    return w, keep


def smd_table(X: np.ndarray, t: np.ndarray, feat_names: list[str], cov_meta: pd.DataFrame,
              w_before: np.ndarray | None, w_after: np.ndarray) -> pd.DataFrame:
    rows: list[dict] = []
    for j, name in enumerate(feat_names):
        kind = cov_meta.loc[cov_meta["covariate"] == name, "kind"].iloc[0]
        if kind == "continuous":
            s_b = _smd_continuous(X[:, j], t, w_before)
            s_a = _smd_continuous(X[:, j], t, w_after)
        else:
            s_b = _smd_binary(X[:, j], t, w_before)
            s_a = _smd_binary(X[:, j], t, w_after)
        rows.append({
            "covariate": name,
            "kind": kind,
            "smd_before": s_b,
            "smd_after": s_a,
        })
    return pd.DataFrame(rows)


def nn_match_indices(X: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """1:1 nearest-neighbour matching with replacement on standardised covariates.

    Returns (idx_ai, idx_matched_non) arrays of equal length, one matched non-AI
    per AI focal (non-AI focals may be reused). Used for SMD-after diagnostics.
    """
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd[sd == 0] = 1.0
    Xs = (X - mu) / sd

    idx_ai = np.where(t == 1)[0]
    idx_non = np.where(t == 0)[0]
    if len(idx_ai) == 0 or len(idx_non) == 0:
        return np.array([], dtype=int), np.array([], dtype=int)

    nn = NearestNeighbors(n_neighbors=1)
    nn.fit(Xs[idx_non])
    _, neigh = nn.kneighbors(Xs[idx_ai])
    matched_non = idx_non[neigh[:, 0]]
    return idx_ai, matched_non


def main() -> None:
    _paths.ensure_dirs()
    per_focal = pd.read_pickle(_paths.EG_PER_FOCAL)
    per_focal = per_focal[per_focal["n_citing"] >= _paths.EG_MIN_CITATION].copy()
    per_focal["ai"] = (per_focal["focal_role"] == "AI").astype(int)
    t = per_focal["ai"].to_numpy()

    X, feat_names, cov_meta = build_design(per_focal)
    n = len(t)
    n_ai = int(t.sum())
    n_non = int(n - t.sum())

    # Propensity model
    e, _ = fit_propensity(X, t)
    w_iptw, keep = iptw_weights(e, t, PS_TRIM_LO, PS_TRIM_HI)
    w_raw = np.ones(n, dtype=float)

    # Trimmed IPTW SMDs (compute on the kept rows; weights already zero outside)
    iptw_balance = smd_table(X, t, feat_names, cov_meta, w_before=w_raw, w_after=w_iptw)
    iptw_balance["max_abs_before"] = float(np.abs(iptw_balance["smd_before"]).max())
    iptw_balance["max_abs_after"] = float(np.abs(iptw_balance["smd_after"]).max())
    iptw_balance.to_csv(_paths.REPORTS_P1 / "p1_iptw_balance.csv", index=False, encoding="utf-8-sig")

    # Propensity overlap + ESS
    qs = [0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99]
    ps_rows: list[dict] = []
    for group_label, mask in (("AI", t == 1), ("non-AI", t == 0), ("all", np.ones(n, dtype=bool))):
        eg = e[mask]
        for q in qs:
            ps_rows.append({
                "group": group_label,
                "quantile": q,
                "ps": float(np.quantile(eg, q)),
            })
        ps_rows.append({"group": group_label, "quantile": "min", "ps": float(eg.min())})
        ps_rows.append({"group": group_label, "quantile": "max", "ps": float(eg.max())})
        ps_rows.append({"group": group_label, "quantile": "mean", "ps": float(eg.mean())})
    ps_df = pd.DataFrame(ps_rows)

    ess_raw_ai = _ess(np.ones(n_ai))
    ess_raw_non = _ess(np.ones(n_non))
    ess_iptw_ai = _ess(w_iptw[(t == 1) & keep])
    ess_iptw_non = _ess(w_iptw[(t == 0) & keep])
    summary_rows = [
        {"metric": "n_total", "value": n},
        {"metric": "n_ai", "value": n_ai},
        {"metric": "n_non", "value": n_non},
        {"metric": "n_kept_after_trim", "value": int(keep.sum())},
        {"metric": "n_dropped_after_trim", "value": int((~keep).sum())},
        {"metric": "trim_low", "value": PS_TRIM_LO},
        {"metric": "trim_high", "value": PS_TRIM_HI},
        {"metric": "ess_raw_ai", "value": float(ess_raw_ai)},
        {"metric": "ess_raw_non", "value": float(ess_raw_non)},
        {"metric": "ess_iptw_ai", "value": float(ess_iptw_ai)},
        {"metric": "ess_iptw_non", "value": float(ess_iptw_non)},
        {"metric": "ess_iptw_ai_frac_of_raw", "value": float(ess_iptw_ai / max(ess_raw_ai, 1e-9))},
        {"metric": "ess_iptw_non_frac_of_raw", "value": float(ess_iptw_non / max(ess_raw_non, 1e-9))},
    ]
    summary_df = pd.DataFrame(summary_rows)
    combined = pd.concat([
        ps_df.assign(section="propensity_quantile"),
        summary_df.assign(section="summary").rename(columns={"metric": "group", "value": "ps"}),
    ], ignore_index=True)
    combined.to_csv(_paths.REPORTS_P1 / "p1_iptw_propensity.csv", index=False, encoding="utf-8-sig")

    # NN-matched balance: 1:1 with replacement, paired set is (idx_ai, matched_non)
    idx_ai, matched_non = nn_match_indices(X, t)
    X_paired = np.vstack([X[idx_ai], X[matched_non]])
    t_paired = np.concatenate([np.ones(len(idx_ai), dtype=int), np.zeros(len(matched_non), dtype=int)])
    full_balance = smd_table(X, t, feat_names, cov_meta, w_before=None, w_after=np.ones(n))
    paired_balance = smd_table(X_paired, t_paired, feat_names, cov_meta,
                                w_before=None, w_after=np.ones(len(t_paired)))
    nn_balance = pd.DataFrame({
        "covariate": feat_names,
        "kind": [cov_meta.loc[cov_meta["covariate"] == fn, "kind"].iloc[0] for fn in feat_names],
        "smd_full_sample": full_balance["smd_after"].to_numpy(),
        "smd_nn_matched": paired_balance["smd_after"].to_numpy(),
    })
    nn_balance["max_abs_full"] = float(np.abs(nn_balance["smd_full_sample"]).max())
    nn_balance["max_abs_nn"] = float(np.abs(nn_balance["smd_nn_matched"]).max())
    nn_balance["n_pairs"] = int(len(idx_ai))
    nn_balance["matched_with_replacement"] = True
    nn_balance.to_csv(_paths.REPORTS_P1 / "p1_nnmatch_balance.csv", index=False, encoding="utf-8-sig")

    status = {
        "status": "completed",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "n_total": n,
        "n_ai": n_ai,
        "n_non": n_non,
        "n_kept_after_trim": int(keep.sum()),
        "n_pairs_nn": int(len(idx_ai)),
        "max_abs_smd_iptw_before": float(np.abs(iptw_balance["smd_before"]).max()),
        "max_abs_smd_iptw_after": float(np.abs(iptw_balance["smd_after"]).max()),
        "max_abs_smd_nn_full": float(nn_balance["max_abs_full"].iloc[0]),
        "max_abs_smd_nn_matched": float(nn_balance["max_abs_nn"].iloc[0]),
        "ess_iptw_ai_frac_of_raw": float(ess_iptw_ai / max(ess_raw_ai, 1e-9)),
        "ess_iptw_non_frac_of_raw": float(ess_iptw_non / max(ess_raw_non, 1e-9)),
    }
    (_paths.REPORTS_STATUS / "12d_p1_iptw_balance_status.json").write_text(
        json.dumps(status, indent=2), encoding="utf-8"
    )
    print(json.dumps(status, indent=2))


if __name__ == "__main__":
    main()
