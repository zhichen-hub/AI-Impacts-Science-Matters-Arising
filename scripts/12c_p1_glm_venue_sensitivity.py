"""Pillar 1 venue-FE sensitivity: actual venue_key fixed effects vs venue_size_stratum.

Purpose : legitimise the "venue FE" label by showing the AI coefficient is
          robust to replacing the 5-level venue_size_stratum with actual
          venue_key fixed effects.  Venues with < VK_MIN_FOCALS focals are
          pooled into an "Other" bucket so no data is lost.

Inputs  : data/processed/eg_per_focal.pkl
Outputs : results/p1/p1_glm_venue_sensitivity.csv
          results/status/12c_p1_glm_venue_sensitivity_status.json

Models reported (all with cluster-robust SE on focal_openalex_work_id):

  M3_stratum      : ai + bs(log10_n,5) + C(venue_size_stratum) + C(year)
                    — reproduces the current headline for comparison.

  M4_venue_key    : ai + bs(log10_n,5) + C(venue_key_grouped)  + C(year)
                    — actual venue FE (small venues pooled as "Other").

  M4b_venue_strict: same design as M4, but drops focals in "Other" venues.
                    Pure venue-FE sensitivity (no pooled residual category).

Also emits a quasi-binomial diagnostic for the M3_stratum and M4_venue_key
designs into p1_glm_venue_quasi.csv — confirms that within-focal
overdispersion (Pearson scale) is comparable across coarse and fine venue
controls, and that the inflated SE on the AI coefficient under quasi-binomial
holds under M4 as well as M3.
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

VK_MIN_FOCALS = 5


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


def fit_quasi_binomial_glm(df: pd.DataFrame, formula: str, label: str) -> dict:
    """Fit binomial GLM with quasi-binomial Pearson-scale-inflated SEs."""
    from scipy.stats import norm

    df = df.copy()
    df["N_pairs"] = (df["n_citing"] * (df["n_citing"] - 1) // 2).astype(int)
    df["N_minus_k"] = (df["N_pairs"] - df["k_engaged"]).astype(int)
    df = df[(df["N_minus_k"] >= 0) & (df["N_pairs"] > 0)].copy()

    y, X = dmatrices(formula, data=df, return_type="dataframe")
    X = drop_rank_deficient(X)

    model = sm.GLM(y.to_numpy(), X, family=sm.families.Binomial())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = model.fit(
            cov_type="cluster",
            cov_kwds={"groups": df["focal_openalex_work_id"].astype(str).to_numpy()},
            maxiter=300,
        )
    if "ai" not in res.params.index:
        return {"model": label, "param": "ai", "error": "ai dropped from design"}

    pearson_resid = res.resid_pearson
    dof = max(int(res.df_resid), 1)
    scale = float(np.sum(pearson_resid ** 2) / dof)
    se_factor = float(np.sqrt(max(scale, 1.0)))
    bse_scaled = res.bse * se_factor
    z_scaled = res.params / bse_scaled
    p_scaled = 2 * (1 - norm.cdf(np.abs(z_scaled)))
    ci_low = res.params - 1.96 * bse_scaled
    ci_high = res.params + 1.96 * bse_scaled
    return {
        "model": label,
        "param": "ai",
        "estimate": float(res.params["ai"]),
        "std_err_scaled": float(bse_scaled["ai"]),
        "z_scaled": float(z_scaled["ai"]),
        "p_value_scaled": float(p_scaled[list(res.params.index).index("ai")]),
        "ci_low_scaled": float(ci_low["ai"]),
        "ci_high_scaled": float(ci_high["ai"]),
        "or_estimate": float(np.exp(res.params["ai"])),
        "or_ci_low_scaled": float(np.exp(ci_low["ai"])),
        "or_ci_high_scaled": float(np.exp(ci_high["ai"])),
        "dispersion_scale": scale,
        "se_inflation_factor": se_factor,
        "n_focals": int(X.shape[0]),
        "n_params": int(X.shape[1]),
    }


def fit_binomial_glm(df: pd.DataFrame, formula: str, label: str) -> dict:
    """Fit binomial GLM with cluster-robust SE; return AI row."""
    df = df.copy()
    df["N_pairs"] = (df["n_citing"] * (df["n_citing"] - 1) // 2).astype(int)
    df["N_minus_k"] = (df["N_pairs"] - df["k_engaged"]).astype(int)
    df = df[df["N_minus_k"] >= 0].copy()
    df = df[df["N_pairs"] > 0].copy()

    y, X = dmatrices(formula, data=df, return_type="dataframe")
    X = drop_rank_deficient(X)

    n_params = X.shape[1]
    n_obs = X.shape[0]

    model = sm.GLM(y.to_numpy(), X, family=sm.families.Binomial())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = model.fit(
            cov_type="cluster",
            cov_kwds={"groups": df["focal_openalex_work_id"].astype(str).to_numpy()},
            maxiter=300,
        )

    if "ai" not in res.params.index:
        return {"model": label, "param": "ai", "error": "ai dropped from design"}

    ci = res.conf_int()
    return {
        "model": label,
        "param": "ai",
        "estimate": float(res.params["ai"]),
        "std_err": float(res.bse["ai"]),
        "z": float(res.tvalues["ai"]),
        "p_value": float(res.pvalues["ai"]),
        "ci_low": float(ci.loc["ai", 0]),
        "ci_high": float(ci.loc["ai", 1]),
        "or_estimate": float(np.exp(res.params["ai"])),
        "or_ci_low": float(np.exp(ci.loc["ai", 0])),
        "or_ci_high": float(np.exp(ci.loc["ai", 1])),
        "n_focals": int(n_obs),
        "n_params": int(n_params),
        "n_venue_levels": int(df["venue_factor"].nunique()) if "venue_factor" in df.columns else None,
    }


def prepare_base(per_focal: pd.DataFrame) -> pd.DataFrame:
    df = per_focal.copy()
    df["ai"] = (df["focal_role"] == "AI").astype(int)
    df["log10_n"] = np.log10(df["n_citing"].astype(float))
    df["year_factor"] = df["focal_publication_year"].astype(int).astype(str)

    # Drop singleton years
    y_counts = df["year_factor"].value_counts()
    df = df[df["year_factor"].isin(y_counts[y_counts >= 5].index)].copy()
    return df


def main() -> None:
    _paths.ensure_dirs()

    per_focal = pd.read_pickle(_paths.EG_PER_FOCAL)
    per_focal = per_focal[per_focal["n_citing"] >= _paths.EG_MIN_CITATION].copy()
    df = prepare_base(per_focal)

    n_ai = int((df["ai"] == 1).sum())
    n_non = int((df["ai"] == 0).sum())
    if n_ai < 10 or n_non < 10:
        status = {
            "status": "insufficient_data",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "n_ai": n_ai, "n_non": n_non,
        }
        (_paths.REPORTS_STATUS / "12c_p1_glm_venue_sensitivity_status.json").write_text(
            json.dumps(status, indent=2), encoding="utf-8"
        )
        print(json.dumps(status, indent=2))
        return

    rows: list[dict] = []

    # ----- M3_stratum: venue_size_stratum (current headline) -----
    df_m3 = df.copy()
    df_m3["venue_factor"] = df_m3["focal_venue_size_stratum"].astype(str)
    v_counts = df_m3["venue_factor"].value_counts()
    df_m3 = df_m3[df_m3["venue_factor"].isin(v_counts[v_counts >= 5].index)].copy()
    f_m3 = "k_engaged + N_minus_k ~ ai + bs(log10_n, df=5) + C(venue_factor) + C(year_factor)"
    try:
        rows.append(fit_binomial_glm(df_m3, f_m3, "M3_stratum"))
    except Exception as e:
        rows.append({"model": "M3_stratum", "param": "ai", "error": str(e)})

    # ----- M4_venue_key: actual venue FE (small venues pooled as "Other") -----
    df_m4 = df.copy()
    vk = df_m4["focal_venue_key"].astype(str)
    vk_counts = vk.value_counts()
    large_venues = set(vk_counts[vk_counts >= VK_MIN_FOCALS].index)
    df_m4["venue_factor"] = vk.where(vk.isin(large_venues), "Other")
    # Drop venue levels with < 2 focals after grouping (shouldn't happen, but safe)
    vf_counts = df_m4["venue_factor"].value_counts()
    df_m4 = df_m4[df_m4["venue_factor"].isin(vf_counts[vf_counts >= 2].index)].copy()
    f_m4 = "k_engaged + N_minus_k ~ ai + bs(log10_n, df=5) + C(venue_factor) + C(year_factor)"
    try:
        rows.append(fit_binomial_glm(df_m4, f_m4, "M4_venue_key"))
    except Exception as e:
        rows.append({"model": "M4_venue_key", "param": "ai", "error": str(e)})

    # ----- M4b_venue_strict: drop "Other" focals entirely -----
    df_m4b = df_m4[df_m4["venue_factor"] != "Other"].copy()
    if (df_m4b["ai"] == 1).sum() >= 10 and (df_m4b["ai"] == 0).sum() >= 10:
        try:
            rows.append(fit_binomial_glm(df_m4b, f_m4, "M4b_venue_strict"))
        except Exception as e:
            rows.append({"model": "M4b_venue_strict", "param": "ai", "error": str(e)})
    else:
        rows.append({"model": "M4b_venue_strict", "param": "ai",
                      "error": f"insufficient data after strict filter (AI={int((df_m4b['ai']==1).sum())}, nonAI={int((df_m4b['ai']==0).sum())})"})

    out_df = pd.DataFrame(rows)
    out_df.to_csv(_paths.REPORTS_P1 / "p1_glm_venue_sensitivity.csv", index=False, encoding="utf-8-sig")

    # ----- Quasi-binomial diagnostic for M3_stratum and M4_venue_key designs -----
    quasi_rows: list[dict] = []
    try:
        quasi_rows.append(fit_quasi_binomial_glm(df_m3, f_m3, "S1_quasi_binomial_M3_stratum"))
    except Exception as e:
        quasi_rows.append({"model": "S1_quasi_binomial_M3_stratum", "param": "ai", "error": str(e)})
    try:
        quasi_rows.append(fit_quasi_binomial_glm(df_m4, f_m4, "S1_quasi_binomial_M4_venue_key"))
    except Exception as e:
        quasi_rows.append({"model": "S1_quasi_binomial_M4_venue_key", "param": "ai", "error": str(e)})
    pd.DataFrame(quasi_rows).to_csv(
        _paths.REPORTS_P1 / "p1_glm_venue_quasi.csv", index=False, encoding="utf-8-sig"
    )

    status = {
        "status": "completed",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "n_focals_total": int(len(df)),
        "n_ai": n_ai,
        "n_non": n_non,
        "n_large_venues": int(len(large_venues)),
        "vk_min_focals": VK_MIN_FOCALS,
        "models": [r.get("model") for r in rows],
        "ai_coef_estimates": {r.get("model"): r.get("estimate") for r in rows if "estimate" in r},
        "ai_or_estimates": {r.get("model"): r.get("or_estimate") for r in rows if "or_estimate" in r},
        "quasi_dispersion": {r.get("model"): r.get("dispersion_scale") for r in quasi_rows if "dispersion_scale" in r},
        "quasi_p_value_scaled": {r.get("model"): r.get("p_value_scaled") for r in quasi_rows if "p_value_scaled" in r},
    }
    (_paths.REPORTS_STATUS / "12c_p1_glm_venue_sensitivity_status.json").write_text(
        json.dumps(status, indent=2), encoding="utf-8"
    )
    print(json.dumps(status, indent=2))


if __name__ == "__main__":
    main()
