"""Build engaged and disengaged citing-work pairs for minimum-distance analysis.

Purpose : for every focal, enumerate ordered pairs (i, j) of its citing works
          with t(j) > t(i) and lag <= max_lag (default 24 months), tagged as
          engaged (j cites i) or disengaged. Pillar 3 (min distance) consumes
          this table.
Inputs  : data/interim/eg_focal_citing_edges.pkl
          data/processed/eg_focal_sample.pkl   (focal publication dates)
Outputs : data/processed/engaged_disengaged_pairs.pkl
          results/status/08_build_engaged_disengaged_pairs_status.json
"""

from __future__ import annotations

import argparse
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

ROOT = _paths.ROOT
REPORTS = _paths.REPORTS_STATUS
EG_DIR = _paths.EG_INTERIM_DIR

PAIR_COLUMNS = [
    "focal_pair_id",
    "focal_role",
    "focal_openalex_work_id",
    "earlier_work_id",
    "later_work_id",
    "earlier_publication_date",
    "later_publication_date",
    "lag_days",
    "lag_months",
    "is_engaged",
    "pair_type",
]


def normalize_work_id(value) -> str:
    text = str(value).strip()
    if text.startswith("https://openalex.org/"):
        return text.rsplit("/", 1)[-1]
    return text


def parse_refs(value) -> set[str]:
    if isinstance(value, (list, tuple, set)):
        return {normalize_work_id(x) for x in value}
    return set()


def add_focal_dates(edges: pd.DataFrame) -> pd.DataFrame:
    """Attach focal publication dates when the edge cache stores only years."""
    out = edges.copy()
    if "focal_publication_date" in out.columns:
        out["focal_publication_date_dt"] = pd.to_datetime(out["focal_publication_date"], errors="coerce")
    else:
        out["focal_publication_date_dt"] = pd.NaT

    if out["focal_publication_date_dt"].isna().any() and _paths.EG_FOCAL_SAMPLE.exists():
        focal = pd.read_pickle(_paths.EG_FOCAL_SAMPLE)
        if {"openalex_work_id", "publish_date"}.issubset(focal.columns):
            date_map = dict(
                zip(
                    focal["openalex_work_id"].astype(str),
                    pd.to_datetime(focal["publish_date"], errors="coerce"),
                )
            )
            mapped = out["focal_openalex_work_id"].astype(str).map(date_map)
            out["focal_publication_date_dt"] = out["focal_publication_date_dt"].fillna(mapped)

    missing = out["focal_publication_date_dt"].isna() & out["focal_publication_year"].notna()
    if missing.any():
        fallback = pd.to_datetime(
            pd.to_numeric(out.loc[missing, "focal_publication_year"], errors="coerce").astype("Int64").astype(str)
            + "-12-31",
            errors="coerce",
        )
        out.loc[missing, "focal_publication_date_dt"] = fallback

    return out


def add_focal_ids(edges: pd.DataFrame) -> pd.DataFrame:
    """Ensure a stable focal_pair_id column for downstream P3 grouping."""
    out = edges.copy()
    if "focal_pair_id" in out.columns:
        return out
    focal_ids = out["focal_openalex_work_id"].astype(str)
    order = {fid: idx + 1 for idx, fid in enumerate(pd.unique(focal_ids))}
    out["focal_pair_id"] = focal_ids.map(order).astype("int64")
    return out


def prepare_edges(edges: pd.DataFrame, censor_date: str) -> pd.DataFrame:
    out = add_focal_ids(add_focal_dates(edges))
    out["focal_openalex_work_id"] = out["focal_openalex_work_id"].apply(normalize_work_id)
    out["citing_work_id"] = out["citing_work_id"].apply(normalize_work_id)
    out["citing_publication_date_dt"] = pd.to_datetime(out["citing_publication_date"], errors="coerce")
    out["reference_set"] = out["citing_referenced_works"].apply(parse_refs)
    valid_type = ~out["citing_type"].fillna("").astype(str).str.lower().isin(["paratext"])
    valid_citing_id = out["citing_work_id"].str.strip().ne("") & ~out["citing_work_id"].str.lower().isin(["nan", "none", "null"])
    valid = (
        valid_citing_id
        & out["citing_publication_date_dt"].notna()
        & out["focal_publication_date_dt"].notna()
        & out["citing_publication_date_dt"].gt(out["focal_publication_date_dt"])
        & out["citing_publication_date_dt"].le(pd.Timestamp(censor_date))
        & ~out["citing_is_retracted"].fillna(False).astype(bool)
        & valid_type
    )
    return out.loc[valid].drop_duplicates(["focal_openalex_work_id", "citing_work_id"]).reset_index(drop=True)


def build_pairs_for_focal(group: pd.DataFrame, max_lag_days: int) -> pd.DataFrame:
    g = group.sort_values(["citing_publication_date_dt", "citing_work_id"]).reset_index(drop=True)
    if len(g) < 2:
        return pd.DataFrame(columns=PAIR_COLUMNS)

    ids = g["citing_work_id"].astype(str).tolist()
    dates = g["citing_publication_date_dt"].to_numpy(dtype="datetime64[ns]")
    refs = g["reference_set"].tolist()

    data = {col: [] for col in PAIR_COLUMNS}
    focal_pair_id = g["focal_pair_id"].iloc[0]
    focal_role = g["focal_role"].iloc[0]
    focal_work_id = g["focal_openalex_work_id"].iloc[0]

    for later in range(len(ids)):
        lower = dates[later] - np.timedelta64(max_lag_days, "D")
        start = int(np.searchsorted(dates, lower, side="left"))
        stop = int(np.searchsorted(dates, dates[later], side="left"))
        if stop <= start:
            continue

        earlier_ids = ids[start:stop]
        earlier_dates = dates[start:stop]
        count = stop - start
        lag_days = ((dates[later] - earlier_dates) / np.timedelta64(1, "D")).astype(int)
        engaged = [eid in refs[later] for eid in earlier_ids]

        data["focal_pair_id"].extend([focal_pair_id] * count)
        data["focal_role"].extend([focal_role] * count)
        data["focal_openalex_work_id"].extend([focal_work_id] * count)
        data["earlier_work_id"].extend(earlier_ids)
        data["later_work_id"].extend([ids[later]] * count)
        data["earlier_publication_date"].extend([pd.Timestamp(x).date().isoformat() for x in earlier_dates])
        data["later_publication_date"].extend([pd.Timestamp(dates[later]).date().isoformat()] * count)
        data["lag_days"].extend(lag_days.astype(int).tolist())
        data["lag_months"].extend((lag_days / 30.4375).astype(float).tolist())
        data["is_engaged"].extend(engaged)
        data["pair_type"].extend(["engaged" if x else "disengaged" for x in engaged])

    return pd.DataFrame(data, columns=PAIR_COLUMNS)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--citing-edges", default=str(_paths.EG_FOCAL_CITING_EDGES))
    parser.add_argument("--max-lag-months", type=int, default=24)
    parser.add_argument("--censor-date", default="2025-12-31")
    parser.add_argument("--limit-focals", type=int, default=0, help="Process only the first N focals for smoke tests")
    parser.add_argument("--progress-every", type=int, default=250)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.dry_run:
        print(f"Would read {args.citing_edges}")
        print(f"Would write {_paths.ENGAGED_DISENGAGED_PAIRS}")
        return
    _paths.ensure_dirs()
    edges = prepare_edges(pd.read_pickle(args.citing_edges), args.censor_date)
    max_lag_days = int(args.max_lag_months * 30.4375)
    pair_frames = []
    grouped = edges.groupby("focal_openalex_work_id", sort=False)
    for idx, (_, group) in enumerate(grouped):
        if args.limit_focals and idx >= args.limit_focals:
            break
        frame = build_pairs_for_focal(group, max_lag_days)
        if not frame.empty:
            pair_frames.append(frame)
        if args.progress_every and (idx + 1) % args.progress_every == 0:
            n_pairs_so_far = sum(len(x) for x in pair_frames)
            print(f"processed {idx + 1} focals; pairs so far {n_pairs_so_far:,}", flush=True)
    pairs = pd.concat(pair_frames, ignore_index=True) if pair_frames else pd.DataFrame(columns=PAIR_COLUMNS)
    if not pairs.empty:
        pairs.insert(0, "citing_pair_id", range(1, len(pairs) + 1))
    pairs.to_pickle(_paths.ENGAGED_DISENGAGED_PAIRS)
    if not pairs.empty:
        pairs.groupby(["focal_role", "pair_type"], as_index=False).size().to_csv(
            REPORTS / "08_engaged_disengaged_pair_counts.csv", index=False, encoding="utf-8-sig"
        )
    (REPORTS / "08_build_engaged_disengaged_pairs_status.json").write_text(
        json.dumps(
            {
                "status": "completed",
                "created_at": datetime.now(timezone.utc).isoformat(),
                "pairs": int(len(pairs)),
                "limit_focals": int(args.limit_focals),
            },
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
