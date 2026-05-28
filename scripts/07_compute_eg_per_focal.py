"""Compute per-focal EG, n, k, and per-citing-paper in-family incident degree.

Purpose : turn the raw citing edges into the per-focal table consumed by
          Pillar 1 and the P0 EG row. Reports:
              EG_f = k_f / C(n_f, 2)
              k_f  = #ordered pairs (i, j) with t(j) > t(i) and i in refs(j)
              d_i  = |refs(i) cap (C(f) minus {i})|
                     -- this is the per-citing-paper INCIDENT DEGREE in the
                     undirected within-family citation graph (each engaged tie
                     contributes 1 to both endpoints). Identity 2k = sum(d_i).
                     [NOT an out-degree: a true out-degree would satisfy
                      k = sum(d_out_i) where only the later paper of each tie
                      gets the +1.]
Inputs  : data/interim/eg_focal_citing_edges.pkl
          data/processed/eg_focal_sample.pkl  (focal publication dates)
Outputs : data/processed/eg_per_focal.pkl
          data/processed/eg_outdeg_per_citing.pkl
          results/p1/p1_eg_by_role.csv
          results/status/07_compute_eg_per_focal_status.json
"""

from __future__ import annotations

import importlib.util
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("_paths", _HERE / "00_paths.py")
_paths = importlib.util.module_from_spec(spec)
sys.modules["_paths"] = _paths
spec.loader.exec_module(_paths)


def parse_refs(value) -> set[str]:
    if isinstance(value, (list, tuple, set, np.ndarray)):
        out = set()
        for x in value:
            s = str(x).strip()
            if s and s.lower() not in {"nan", "none", "null"}:
                out.add(s.rsplit("/", 1)[-1])
        return out
    return set()


def per_focal_metrics(group: pd.DataFrame) -> tuple[dict, list[dict]]:
    g = group.sort_values("citing_publication_date_dt", kind="mergesort").reset_index(drop=True)
    ids = g["citing_work_id"].tolist()
    dates = g["citing_publication_date_dt"].tolist()
    refs = [parse_refs(r) for r in g["citing_referenced_works"].tolist()]
    n = len(ids)
    id_set = set(ids)
    incident_deg = [0] * n
    k = 0
    for later in range(n):
        r_later = refs[later]
        # count ties to earlier citing works (j cites i, t(j) > t(i)).
        # Each tie increments both endpoints (undirected incident degree, 2k = sum d).
        for earlier in range(later):
            if dates[earlier] < dates[later] and ids[earlier] in r_later:
                k += 1
                incident_deg[later] += 1
                incident_deg[earlier] += 1
    denom = n * (n - 1) // 2
    focal_row = {
        "focal_openalex_work_id": g["focal_openalex_work_id"].iloc[0],
        "focal_role": g["focal_role"].iloc[0],
        "focal_publication_year": g["focal_publication_year"].iloc[0],
        "focal_publication_date": g["focal_publication_date"].iloc[0],
        "focal_period": g["focal_period"].iloc[0],
        "focal_venue_key": g["focal_venue_key"].iloc[0],
        "focal_venue_size_stratum": g["focal_venue_size_stratum"].iloc[0],
        "focal_era": g["focal_era"].iloc[0],
        "n_citing": int(n),
        "k_engaged": int(k),
        "eg": float(k / denom) if denom else np.nan,
        "log10_n": float(np.log10(n)) if n > 0 else np.nan,
        "mean_incident_deg": float(np.mean(incident_deg)) if n > 0 else np.nan,
        "median_incident_deg": float(np.median(incident_deg)) if n > 0 else np.nan,
        "frac_engaged_citing": float(np.mean([d > 0 for d in incident_deg])) if n > 0 else np.nan,
    }
    per_citing_rows = [
        {
            "focal_openalex_work_id": focal_row["focal_openalex_work_id"],
            "focal_role": focal_row["focal_role"],
            "citing_work_id": cid,
            "n_citing": n,
            "incident_deg_in_family": incident_deg[idx],
            "engaged_flag": int(incident_deg[idx] > 0),
        }
        for idx, cid in enumerate(ids)
    ]
    return focal_row, per_citing_rows


def main() -> None:
    _paths.ensure_dirs()

    edges = pd.read_pickle(_paths.EG_FOCAL_CITING_EDGES)
    if edges.empty:
        raise RuntimeError("EG focal citing edges is empty; run 06_retrieve_citing_works.py first")

    focal_dates = pd.read_pickle(_paths.EG_FOCAL_SAMPLE)[["openalex_work_id", "publish_date"]].copy()
    focal_dates["focal_publication_date"] = pd.to_datetime(focal_dates["publish_date"], errors="coerce")
    date_map = dict(zip(focal_dates["openalex_work_id"].astype(str), focal_dates["focal_publication_date"]))
    edges["focal_publication_date"] = edges["focal_openalex_work_id"].astype(str).map(date_map)
    missing_focal_dates = int(edges["focal_publication_date"].isna().sum())
    if missing_focal_dates:
        edges["focal_publication_date"] = edges["focal_publication_date"].fillna(
            pd.to_datetime(edges["focal_publication_year"].astype(str) + "-12-31", errors="coerce")
        )
    edges["citing_publication_date_dt"] = pd.to_datetime(edges["citing_publication_date"], errors="coerce")
    valid = (
        edges["citing_work_id"].notna()
        & edges["citing_publication_date_dt"].notna()
        & edges["focal_publication_date"].notna()
        & edges["citing_publication_date_dt"].gt(edges["focal_publication_date"])
        & ~edges["citing_is_retracted"].fillna(False).astype(bool)
    )
    edges = edges.loc[valid].drop_duplicates(["focal_openalex_work_id", "citing_work_id"]).reset_index(drop=True)

    focal_rows: list[dict] = []
    per_citing_rows: list[dict] = []
    for _, g in edges.groupby("focal_openalex_work_id", sort=False):
        if len(g) < 2:
            continue
        f_row, c_rows = per_focal_metrics(g)
        focal_rows.append(f_row)
        per_citing_rows.extend(c_rows)

    per_focal = pd.DataFrame(focal_rows)
    per_citing = pd.DataFrame(per_citing_rows)
    per_focal.to_pickle(_paths.EG_PER_FOCAL)
    per_citing.to_pickle(_paths.EG_OUTDEG_PER_CITING)

    # Sanity: 2*sum(k) ?= sum(incident_deg)
    sum_2k = int(2 * per_focal["k_engaged"].sum())
    sum_incident_deg = int(per_citing["incident_deg_in_family"].sum())
    identity_holds = sum_2k == sum_incident_deg

    counts_by_role = per_focal.groupby("focal_role").agg(
        n_focals=("focal_openalex_work_id", "nunique"),
        mean_n=("n_citing", "mean"),
        median_n=("n_citing", "median"),
        mean_eg=("eg", "mean"),
        median_eg=("eg", "median"),
        weighted_eg=("eg", lambda s: float(s.sum() / max(1, len(s)))),
    ).reset_index()
    counts_by_role.to_csv(_paths.REPORTS_P1 / "p1_eg_by_role.csv", index=False, encoding="utf-8-sig")

    status = {
        "status": "completed",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "n_focals_with_eg": int(len(per_focal)),
        "n_citing_rows": int(len(per_citing)),
        "identity_2k_eq_sum_incident_deg": bool(identity_holds),
        "sum_2k": sum_2k,
        "sum_incident_deg": sum_incident_deg,
        "n_focals_ai": int((per_focal["focal_role"] == "AI").sum()),
        "n_focals_nonai": int((per_focal["focal_role"] == "nonAI").sum()),
        "missing_focal_publication_dates": missing_focal_dates,
    }
    (_paths.REPORTS_STATUS / "07_compute_eg_per_focal_status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
    print(json.dumps(status, indent=2))


if __name__ == "__main__":
    main()
