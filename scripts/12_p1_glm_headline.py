"""Pillar 1 HEADLINE: focal-level binomial GLM and the assembled comparison table.

Purpose : test whether the "AI papers have ~22% lower EG" claim survives an
          n-aware focal-level GLM. The headline is the AI coefficient from
          M3 (full venue + year FE, log10 n spline) with cluster-robust SE.
Inputs  : data/processed/eg_per_focal.pkl
Outputs : results/p1/p1_logit_main.csv
          results/p1/p1_logit_era.csv
          results/p1/p1_logit_headline_ai_coef.csv
          results/p1/p1_headline_table.csv
          results/status/12_p1_glm_headline_status.json

Two stages in one script:

Stage A — binomial GLM (focal-level)
    y_f = k_f successes out of N_f = C(n_f, 2) trials,
    logit(p_f) = a + b * AI_f + spline(log10 n_f, df=5) + venue_FE + year_FE.

Cluster-robust SE at focal level. Three nested models are reported (M1 raw,
M2 + bs(log10 n), M3 + venue/year FE); M3 is the headline. Era splits on the
AI coefficient are emitted separately.

Stage B — comparison ladder
The matters-arising headline table combines four estimators on the same
focal sample:
    raw_diff      : mean EG(AI) - mean EG(nonAI), naive
    matched_diff  : same comparison after 1:1 nearest-neighbor matching
                    on (log10 n, focal_publication_year, venue_size_stratum)
    glm_*         : AI coefficient (estimate / OR / CI / p) from M3_full_FE
    iptw_*        : inverse-propensity-weighted AI - nonAI diff, with
                    propensity P(AI=1 | log10 n + year + venue) trimmed to
                    [0.1, 0.9]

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
import statsmodels.api as sm
from patsy import dmatrices
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors

_HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("_paths", _HERE / "00_paths.py")
_paths = importlib.util.module_from_spec(spec)
sys.modules["_paths"] = _paths
spec.loader.exec_module(_paths)


# ---------------------------------------------------------------------------
# Stage A — binomial GLM
# ---------------------------------------------------------------------------
def build_design(df: pd.DataFrame, formula: str):
    """Build endog (k, N-k) and exog from formula."""
    y, X = dmatrices(formula, data=df, return_type="dataframe")
    return y, X


def drop_rank_deficient(X: pd.DataFrame, keep_always: tuple = ("Intercept", "ai")) -> pd.DataFrame:
    """Drop columns until the design matrix has full column rank."""
    X = X.copy()
    for c in list(X.columns):
        if c in keep_always:
            continue
        if X[c].nunique() < 2:
            X = X.drop(columns=c)
    while True:
        if X.shape[1] == 0:
            break
        rank = np.linalg.matrix_rank(X.to_numpy())
        if rank >= X.shape[1]:
            break
        for c in list(X.columns):
            if c in keep_always:
                continue
            sub = X.drop(columns=c)
            if np.linalg.matrix_rank(sub.to_numpy()) == rank:
                X = sub
                break
        else:
            break
    return X


def fit_logit(df: pd.DataFrame, formula: str, cluster_col: str = "focal_openalex_work_id") -> tuple[dict, object]:
    """Fit binomial GLM with cluster-robust SE."""
    df = df.copy()
    df["N_minus_k"] = (df["n_citing"] * (df["n_citing"] - 1) // 2 - df["k_engaged"]).astype(int)
    df = df[df["N_minus_k"] >= 0].copy()
    y, X = build_design(df, formula)
    X = drop_rank_deficient(X)
    endog = y.to_numpy()
    model = sm.GLM(endog, X, family=sm.families.Binomial())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = model.fit(
            cov_type="cluster",
            cov_kwds={"groups": df[cluster_col].astype(str).to_numpy()},
            maxiter=200,
        )
    out = {
        "param": list(X.columns),
        "estimate": list(map(float, res.params)),
        "std_err": list(map(float, res.bse)),
        "z": list(map(float, res.tvalues)),
        "p_value": list(map(float, res.pvalues)),
        "ci_low": list(map(float, res.conf_int()[0])),
        "ci_high": list(map(float, res.conf_int()[1])),
    }
    return out, res


def to_rows(name: str, out: dict) -> list[dict]:
    rows = []
    for i, p in enumerate(out["param"]):
        rows.append({
            "model": name,
            "param": p,
            "estimate": out["estimate"][i],
            "std_err": out["std_err"][i],
            "z": out["z"][i],
            "p_value": out["p_value"][i],
            "ci_low": out["ci_low"][i],
            "ci_high": out["ci_high"][i],
            "or_estimate": float(np.exp(out["estimate"][i])),
            "or_ci_low": float(np.exp(out["ci_low"][i])),
            "or_ci_high": float(np.exp(out["ci_high"][i])),
        })
    return rows


def run_glm(per_focal: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, int]:
    """Run the three nested models + era splits. Returns (main, era, headline_ai, n_used)."""
    per_focal = per_focal.copy()
    per_focal["ai"] = (per_focal["focal_role"] == "AI").astype(int)
    per_focal["log10_n"] = np.log10(per_focal["n_citing"].astype(float))
    per_focal["year_factor"] = per_focal["focal_publication_year"].astype(int).astype(str)
    per_focal["venue_factor"] = per_focal["focal_venue_size_stratum"].astype(str)

    # Drop singleton venues / years to avoid rank-deficient FE matrices
    v_counts = per_focal["venue_factor"].value_counts()
    y_counts = per_focal["year_factor"].value_counts()
    per_focal = per_focal[
        per_focal["venue_factor"].isin(v_counts[v_counts >= 5].index)
        & per_focal["year_factor"].isin(y_counts[y_counts >= 5].index)
    ].copy()

    rows: list[dict] = []

    # M1: AI only
    out1, _ = fit_logit(per_focal, "k_engaged + N_minus_k ~ ai")
    rows += to_rows("M1_raw_ai_only", out1)

    # M2: AI + bs(log10 n, df=5)
    out2, _ = fit_logit(per_focal, "k_engaged + N_minus_k ~ ai + bs(log10_n, df=5)")
    rows += to_rows("M2_ai_plus_logn_spline", out2)

    # M3: venue-stratum FE + year FE
    f3 = "k_engaged + N_minus_k ~ ai + bs(log10_n, df=5) + C(venue_factor) + C(year_factor)"
    out3, _ = fit_logit(per_focal, f3)
    rows += to_rows("M3_full_FE", out3)
    main_df = pd.DataFrame(rows)

    # Era splits — only AI coef from M3
    era_rows: list[dict] = []
    for era, sub in per_focal.groupby("focal_era"):
        if sub["ai"].nunique() < 2 or len(sub) < 100:
            continue
        v_counts = sub["venue_factor"].value_counts()
        y_counts = sub["year_factor"].value_counts()
        sub = sub[
            sub["venue_factor"].isin(v_counts[v_counts >= 5].index)
            & sub["year_factor"].isin(y_counts[y_counts >= 5].index)
        ]
        if len(sub) < 100:
            continue
        try:
            out_e, _ = fit_logit(sub, f3)
            r = [x for x in to_rows(f"M3_era_{era}", out_e) if x["param"] == "ai"]
            for row in r:
                row["era"] = str(era)
                row["n_focals"] = int(len(sub))
            era_rows += r
        except Exception as e:
            era_rows.append({"model": f"M3_era_{era}", "param": "ai", "error": str(e), "n_focals": int(len(sub))})
    era_df = pd.DataFrame(era_rows)

    headline_ai = main_df[main_df["param"] == "ai"][[
        "model", "estimate", "std_err", "p_value", "ci_low", "ci_high",
        "or_estimate", "or_ci_low", "or_ci_high",
    ]]

    return main_df, era_df, headline_ai, int(len(per_focal))


# ---------------------------------------------------------------------------
# Stage B — comparison ladder (raw / NN-matched / GLM / IPTW)
# ---------------------------------------------------------------------------
def design_matrix(df: pd.DataFrame) -> np.ndarray:
    venue = pd.get_dummies(df["focal_venue_size_stratum"].astype(str), prefix="v", drop_first=False).astype(float)
    year = pd.get_dummies(df["focal_publication_year"].astype(int).astype(str), prefix="y", drop_first=False).astype(float)
    log_n = (df["log10_n"] - df["log10_n"].mean()) / (df["log10_n"].std() + 1e-12)
    return np.hstack([log_n.to_numpy().reshape(-1, 1), venue.to_numpy(), year.to_numpy()])


def nn_match(ai: pd.DataFrame, non: pd.DataFrame) -> pd.DataFrame:
    """1:1 nearest-neighbor match from AI to non-AI (with replacement on non-AI)."""
    all_df = pd.concat([ai.assign(_grp="ai"), non.assign(_grp="non")], ignore_index=True)
    X = design_matrix(all_df)
    ai_idx = np.where(all_df["_grp"].eq("ai").to_numpy())[0]
    non_idx = np.where(all_df["_grp"].eq("non").to_numpy())[0]
    if len(non_idx) == 0 or len(ai_idx) == 0:
        return pd.DataFrame()
    nn = NearestNeighbors(n_neighbors=1).fit(X[non_idx])
    _, neigh = nn.kneighbors(X[ai_idx])
    matched_non = non_idx[neigh.ravel()]
    pairs = pd.DataFrame({"ai_row": ai_idx, "non_row": matched_non})
    pairs["eg_ai"] = all_df.iloc[pairs["ai_row"].values]["eg"].to_numpy()
    pairs["eg_non"] = all_df.iloc[pairs["non_row"].values]["eg"].to_numpy()
    return pairs


def iptw_estimate(df: pd.DataFrame) -> dict:
    """IPTW estimator of AI - nonAI mean EG, with propensity trimming."""
    X = design_matrix(df)
    y = (df["focal_role"] == "AI").astype(int).to_numpy()
    lr = LogisticRegression(max_iter=500, C=1.0, solver="lbfgs")
    lr.fit(X, y)
    p = lr.predict_proba(X)[:, 1]
    keep = (p >= 0.1) & (p <= 0.9)
    if keep.sum() < 50:
        return {"iptw_diff": np.nan, "n_kept": int(keep.sum())}
    eg = df["eg"].to_numpy()
    w_ai = y[keep] / p[keep]
    w_non = (1 - y[keep]) / (1 - p[keep])
    mean_ai = (eg[keep] * w_ai).sum() / w_ai.sum() if w_ai.sum() else np.nan
    mean_non = (eg[keep] * w_non).sum() / w_non.sum() if w_non.sum() else np.nan
    return {
        "iptw_mean_ai": float(mean_ai),
        "iptw_mean_non": float(mean_non),
        "iptw_diff": float(mean_ai - mean_non),
        "iptw_pct_diff_vs_non": float(100 * (mean_ai - mean_non) / mean_non) if mean_non else np.nan,
        "n_kept": int(keep.sum()),
        "n_total": int(len(df)),
    }


def assemble_headline(per_focal: pd.DataFrame, headline_ai: pd.DataFrame) -> pd.DataFrame:
    per_focal = per_focal.copy()
    per_focal["log10_n"] = np.log10(per_focal["n_citing"].astype(float))

    ai = per_focal[per_focal["focal_role"].eq("AI")].reset_index(drop=True)
    non = per_focal[per_focal["focal_role"].eq("nonAI")].reset_index(drop=True)

    raw_diff = float(ai["eg"].mean() - non["eg"].mean())
    raw_pct = float(100 * raw_diff / non["eg"].mean()) if non["eg"].mean() else np.nan

    pairs = nn_match(ai, non)
    if not pairs.empty:
        matched_diff = float(pairs["eg_ai"].mean() - pairs["eg_non"].mean())
        matched_pct = float(100 * matched_diff / pairs["eg_non"].mean()) if pairs["eg_non"].mean() else np.nan
        diff_series = pd.Series(pairs["eg_ai"] - pairs["eg_non"]).dropna()
        matched_paired_t_p = float(stats.ttest_1samp(diff_series, 0).pvalue) if len(diff_series) > 1 else np.nan
    else:
        matched_diff = np.nan
        matched_pct = np.nan
        matched_paired_t_p = np.nan

    glm_row: dict = {}
    m3_ai = headline_ai[headline_ai["model"] == "M3_full_FE"]
    if not m3_ai.empty:
        row = m3_ai.iloc[0]
        glm_row = {
            "glm_logit_beta": float(row["estimate"]),
            "glm_logit_se": float(row["std_err"]),
            "glm_logit_p": float(row["p_value"]),
            "glm_ci_low": float(row["ci_low"]),
            "glm_ci_high": float(row["ci_high"]),
            "glm_OR": float(row["or_estimate"]),
            "glm_OR_ci_low": float(row["or_ci_low"]),
            "glm_OR_ci_high": float(row["or_ci_high"]),
        }

    iptw = iptw_estimate(per_focal)

    return pd.DataFrame([{
        "label": "AI minus non-AI mean EG",
        "raw_diff": raw_diff,
        "raw_pct_diff_vs_non": raw_pct,
        "raw_n_ai": int(len(ai)),
        "raw_n_non": int(len(non)),
        "matched_diff": matched_diff,
        "matched_pct_diff_vs_non": matched_pct,
        "matched_paired_t_p": matched_paired_t_p,
        "matched_n_pairs": int(len(pairs)),
        **glm_row,
        **iptw,
    }])


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------
def main() -> None:
    _paths.ensure_dirs()

    per_focal = pd.read_pickle(_paths.EG_PER_FOCAL)
    per_focal = per_focal[per_focal["n_citing"] >= _paths.EG_MIN_CITATION].copy()

    n_ai = int((per_focal["focal_role"] == "AI").sum())
    n_non = int((per_focal["focal_role"] == "nonAI").sum())
    if n_ai < 10 or n_non < 10:
        status_fail = {
            "status": "insufficient_data",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "n_focals_used": int(len(per_focal)),
            "n_ai": n_ai,
            "n_non": n_non,
            "message": (
                "Fewer than 10 focals in one role. Run "
                "06_retrieve_citing_works.py to populate citing-work data "
                "for the full focal sample."
            ),
        }
        (_paths.REPORTS_STATUS / "12_p1_glm_headline_status.json").write_text(
            json.dumps(status_fail, indent=2), encoding="utf-8"
        )
        print(json.dumps(status_fail, indent=2))
        return

    # Stage A — GLM
    main_df, era_df, headline_ai, n_used = run_glm(per_focal)
    main_df.to_csv(_paths.REPORTS_P1 / "p1_logit_main.csv", index=False, encoding="utf-8-sig")
    era_df.to_csv(_paths.REPORTS_P1 / "p1_logit_era.csv", index=False, encoding="utf-8-sig")
    headline_ai.to_csv(_paths.REPORTS_P1 / "p1_logit_headline_ai_coef.csv", index=False, encoding="utf-8-sig")

    # Stage B — headline table
    headline_table = assemble_headline(per_focal, headline_ai)
    headline_table.to_csv(_paths.REPORTS_P1 / "p1_headline_table.csv", index=False, encoding="utf-8-sig")

    status = {
        "status": "completed",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "n_focals_used": n_used,
        "n_models_main": 3,
        "n_era_models": int(era_df["model"].nunique()) if not era_df.empty else 0,
        "raw_pct": float(headline_table["raw_pct_diff_vs_non"].iloc[0]),
        "matched_pct": float(headline_table["matched_pct_diff_vs_non"].iloc[0]) if "matched_pct_diff_vs_non" in headline_table else None,
        "iptw_pct": float(headline_table["iptw_pct_diff_vs_non"].iloc[0]) if "iptw_pct_diff_vs_non" in headline_table else None,
        "glm_OR": float(headline_table["glm_OR"].iloc[0]) if "glm_OR" in headline_table else None,
    }
    (_paths.REPORTS_STATUS / "12_p1_glm_headline_status.json").write_text(
        json.dumps(status, indent=2), encoding="utf-8"
    )
    print(json.dumps(status, indent=2))


if __name__ == "__main__":
    main()
