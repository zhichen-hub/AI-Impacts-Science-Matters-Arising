"""Pillar 1 sensitivity: quasi-binomial + focal-level fractional logit + OLS-on-logit(EG).

Purpose : test whether the M3 binomial-GLM AI coefficient (from
          12_p1_glm_headline.py) is sensitive to two assumptions:
            (i)  binomial independence within a focal's C(n,2) pairs
                 (overdispersion);
            (ii) the implicit C(n,2) weighting of the binomial likelihood
                 (large-n focals dominate the estimate).
Inputs  : data/processed/eg_per_focal.pkl
Outputs : results/p1/p1_glm_sensitivity.csv
          results/status/12b_p1_glm_sensitivity_status.json

Three focal-level sensitivity models, all with the same design
    ai + bs(log10_n, df=5) + C(venue_factor) + C(year_factor)
and cluster-robust SE on focal id:

  S1 quasi_binomial
      Binomial GLM as in 12_p1_glm_headline, but report a Pearson-chi-square
      dispersion scale and an SE inflated by sqrt(scale). Diagnoses the
      overdispersion masked by the standard binomial likelihood. Successes /
      trials = (k_engaged, C(n,2) - k_engaged).

  S2 fractional_logit
      Papke-Wooldridge fractional logit: Binomial GLM with logit link applied
      to EG itself (response in [0, 1)) WITHOUT C(n,2) weighting, so every
      focal contributes equally regardless of its citing-set size. Estimated
      via quasi-MLE (cov_type='cluster'). The AI coefficient here is the
      log-odds change in EG without the large-n weighting that drives the
      headline.

  S3 ols_logit_eg
      OLS on logit(eg'), where eg' = (k + 0.5) / (C(n,2) + 1) (Haldane
      correction) to handle EG = 0. Linear-model robustness check on the
      log-odds scale, again unweighted at the focal level.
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

_HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("_paths", _HERE / "00_paths.py")
_paths = importlib.util.module_from_spec(spec)
sys.modules["_paths"] = _paths
spec.loader.exec_module(_paths)


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------
FORMULA_RHS = "ai + bs(log10_n, df=5) + C(venue_factor) + C(year_factor)"


def prepare(per_focal: pd.DataFrame) -> pd.DataFrame:
    df = per_focal.copy()
    df["ai"] = (df["focal_role"] == "AI").astype(int)
    df["log10_n"] = np.log10(df["n_citing"].astype(float))
    df["year_factor"] = df["focal_publication_year"].astype(int).astype(str)
    df["venue_factor"] = df["focal_venue_size_stratum"].astype(str)
    df["N_pairs"] = (df["n_citing"] * (df["n_citing"] - 1) // 2).astype(int)
    df["N_minus_k"] = (df["N_pairs"] - df["k_engaged"]).astype(int)
    df = df[df["N_minus_k"] >= 0].copy()
    # Drop singleton venues / years
    v_counts = df["venue_factor"].value_counts()
    y_counts = df["year_factor"].value_counts()
    df = df[
        df["venue_factor"].isin(v_counts[v_counts >= 5].index)
        & df["year_factor"].isin(y_counts[y_counts >= 5].index)
    ].copy()
    df = df[df["N_pairs"] > 0].copy()
    df["eg_adj"] = (df["k_engaged"] + 0.5) / (df["N_pairs"] + 1.0)
    df["logit_eg_adj"] = np.log(df["eg_adj"] / (1.0 - df["eg_adj"]))
    return df


def drop_rank_deficient(X: pd.DataFrame, keep_always: tuple = ("Intercept", "ai")) -> pd.DataFrame:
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


def extract_ai_row(model_name: str, params: pd.Series, bse: pd.Series, pvals: pd.Series,
                   ci_low: pd.Series, ci_high: pd.Series, extra: dict | None = None) -> dict:
    if "ai" not in params.index:
        return {"model": model_name, "param": "ai", "error": "ai term dropped"}
    row = {
        "model": model_name,
        "param": "ai",
        "estimate": float(params["ai"]),
        "std_err": float(bse["ai"]),
        "p_value": float(pvals["ai"]),
        "ci_low": float(ci_low["ai"]),
        "ci_high": float(ci_high["ai"]),
        "or_estimate": float(np.exp(params["ai"])),
        "or_ci_low": float(np.exp(ci_low["ai"])),
        "or_ci_high": float(np.exp(ci_high["ai"])),
    }
    if extra:
        row.update(extra)
    return row


# ---------------------------------------------------------------------------
# S1: quasi-binomial
# ---------------------------------------------------------------------------
def fit_quasi_binomial(df: pd.DataFrame) -> dict:
    formula = f"k_engaged + N_minus_k ~ {FORMULA_RHS}"
    y, X = dmatrices(formula, data=df, return_type="dataframe")
    X = drop_rank_deficient(X)
    model = sm.GLM(y.to_numpy(), X, family=sm.families.Binomial())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = model.fit(
            cov_type="cluster",
            cov_kwds={"groups": df["focal_openalex_work_id"].astype(str).to_numpy()},
            maxiter=200,
        )
    # Pearson chi-square dispersion (quasi-binomial scale)
    pearson_resid = res.resid_pearson
    dof = max(int(res.df_resid), 1)
    scale = float(np.sum(pearson_resid ** 2) / dof)
    se_factor = float(np.sqrt(max(scale, 1.0)))
    bse_scaled = res.bse * se_factor
    z_scaled = res.params / bse_scaled
    # Wald p-value with normal approx
    from scipy.stats import norm
    p_scaled = 2 * (1 - norm.cdf(np.abs(z_scaled)))
    ci_low = res.params - 1.96 * bse_scaled
    ci_high = res.params + 1.96 * bse_scaled
    return extract_ai_row(
        "S1_quasi_binomial_M3",
        res.params, bse_scaled, pd.Series(p_scaled, index=res.params.index),
        ci_low, ci_high,
        extra={
            "dispersion_scale": scale,
            "se_inflation_factor": se_factor,
            "n_focals": int(len(df)),
        },
    )


# ---------------------------------------------------------------------------
# S2: focal-level fractional logit (unweighted at focal level)
# ---------------------------------------------------------------------------
def fit_fractional_logit(df: pd.DataFrame) -> dict:
    formula = f"eg ~ {FORMULA_RHS}"
    y, X = dmatrices(formula, data=df, return_type="dataframe")
    X = drop_rank_deficient(X)
    # Clip eg to (eps, 1-eps) is unnecessary for fractional logit — the
    # Binomial quasi-MLE accepts boundary values; statsmodels handles eg=0.
    endog = np.clip(y.to_numpy().ravel(), 0.0, 1.0 - 1e-12)
    model = sm.GLM(endog, X, family=sm.families.Binomial())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = model.fit(
            cov_type="cluster",
            cov_kwds={"groups": df["focal_openalex_work_id"].astype(str).to_numpy()},
            maxiter=500,
        )
    return extract_ai_row(
        "S2_fractional_logit",
        res.params, res.bse, res.pvalues,
        res.conf_int()[0], res.conf_int()[1],
        extra={"n_focals": int(len(df))},
    )


# ---------------------------------------------------------------------------
# S3: OLS on logit(eg')
# ---------------------------------------------------------------------------
def fit_ols_logit(df: pd.DataFrame) -> dict:
    formula = f"logit_eg_adj ~ {FORMULA_RHS}"
    y, X = dmatrices(formula, data=df, return_type="dataframe")
    X = drop_rank_deficient(X)
    model = sm.OLS(y.to_numpy().ravel(), X)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = model.fit(
            cov_type="cluster",
            cov_kwds={"groups": df["focal_openalex_work_id"].astype(str).to_numpy()},
        )
    return extract_ai_row(
        "S3_ols_logit_eg",
        res.params, res.bse, res.pvalues,
        res.conf_int()[0], res.conf_int()[1],
        extra={
            "n_focals": int(len(df)),
            "haldane_adjustment": "(k+0.5)/(N+1)",
        },
    )


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------
def main() -> None:
    _paths.ensure_dirs()

    per_focal = pd.read_pickle(_paths.EG_PER_FOCAL)
    per_focal = per_focal[per_focal["n_citing"] >= _paths.EG_MIN_CITATION].copy()
    df = prepare(per_focal)

    n_ai = int((df["focal_role"] == "AI").sum())
    n_non = int((df["focal_role"] == "nonAI").sum())
    if n_ai < 10 or n_non < 10:
        status = {
            "status": "insufficient_data",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "n_focals_used": int(len(df)),
            "n_ai": n_ai,
            "n_non": n_non,
        }
        (_paths.REPORTS_STATUS / "12b_p1_glm_sensitivity_status.json").write_text(
            json.dumps(status, indent=2), encoding="utf-8"
        )
        print(json.dumps(status, indent=2))
        return

    rows: list[dict] = []
    for name, fn in (
        ("quasi_binomial", fit_quasi_binomial),
        ("fractional_logit", fit_fractional_logit),
        ("ols_logit_eg", fit_ols_logit),
    ):
        try:
            rows.append(fn(df))
        except Exception as e:
            rows.append({"model": name, "param": "ai", "error": str(e)})

    out_df = pd.DataFrame(rows)
    out_df.to_csv(_paths.REPORTS_P1 / "p1_glm_sensitivity.csv", index=False, encoding="utf-8-sig")

    status = {
        "status": "completed",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "n_focals_used": int(len(df)),
        "n_ai": n_ai,
        "n_non": n_non,
        "models": [r.get("model") for r in rows],
        "ai_coef_estimates": {r.get("model"): r.get("estimate") for r in rows if "estimate" in r},
    }
    (_paths.REPORTS_STATUS / "12b_p1_glm_sensitivity_status.json").write_text(
        json.dumps(status, indent=2), encoding="utf-8"
    )
    print(json.dumps(status, indent=2))


if __name__ == "__main__":
    main()
