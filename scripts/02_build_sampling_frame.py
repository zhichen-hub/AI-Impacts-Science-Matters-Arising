"""Build the 2010-2024 initial sampling frame from raw PKL files.

Purpose : merge paper-level AIProb metadata with venue-level statistics and
          tag each paper with role flags (is_ai_high / is_nonai_high) plus
          venue strata used downstream by both KE and EG samples.
Inputs  : data/raw/paper_info.pkl, data/raw/venue_info.pkl
Outputs : data/interim/sampling_frame_2010_2024.pkl
          results/status/02_build_sampling_frame_status.json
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
RAW = _paths.DATA_RAW
REPORTS = _paths.REPORTS_STATUS


def norm_name(x: str) -> str:
    return str(x).lower().replace(" ", "").replace("_", "").replace("-", "")


def pick_col(df: pd.DataFrame, candidates: list[str], required: bool = True) -> str | None:
    lookup = {norm_name(c): c for c in df.columns}
    for c in candidates:
        if norm_name(c) in lookup:
            return lookup[norm_name(c)]
    for c in candidates:
        key = norm_name(c)
        for k, real in lookup.items():
            if key in k or k in key:
                return real
    if required:
        raise KeyError(f"Cannot find columns {candidates}. Existing: {list(df.columns)}")
    return None


def missing_text(s: pd.Series) -> pd.Series:
    x = s.astype("string").str.strip()
    return x.isna() | x.eq("") | x.str.lower().isin(["nan", "none", "null", "na"])


def parse_year_month(s: pd.Series) -> tuple[pd.Series, pd.Series]:
    if pd.api.types.is_datetime64_any_dtype(s):
        return s.dt.year.astype("Int64"), s.dt.month.astype("Int64")
    x = s.astype("string").str.strip()
    year = pd.to_numeric(x.str.extract(r"((?:19|20)\d{2})", expand=False), errors="coerce").astype("Int64")
    month = pd.to_numeric(x.str.extract(r"(?:19|20)\d{2}[-/](\d{1,2})", expand=False), errors="coerce")
    return year, month.where(month.between(1, 12)).astype("Int64")


def qcut_series(s: pd.Series, q: int, labels: list[str]) -> pd.Series:
    x = pd.to_numeric(s, errors="coerce")
    out = pd.Series(pd.NA, index=s.index, dtype="object")
    ok = x.notna()
    if ok.sum() >= q:
        out.loc[ok] = pd.qcut(x.loc[ok].rank(method="first"), q=q, labels=labels).astype("object")
    return out


def load_pkl(path: Path) -> pd.DataFrame:
    obj = pd.read_pickle(path)
    if isinstance(obj, pd.DataFrame):
        return obj
    if isinstance(obj, dict):
        return pd.DataFrame(obj)
    raise TypeError(f"{path} is not DataFrame-like")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--paper-file", default=str(RAW / "paper_info.pkl"))
    parser.add_argument("--venue-file", default=str(RAW / "venue_info.pkl"))
    parser.add_argument("--output", default=str(_paths.SAMPLING_FRAME))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    paper_file = Path(args.paper_file)
    venue_file = Path(args.venue_file)
    output = Path(args.output)
    if args.dry_run:
        print(f"Would read {paper_file}")
        print(f"Would read {venue_file}")
        print(f"Would write {output}")
        return

    _paths.ensure_dirs()
    papers = load_pkl(paper_file)
    venues = load_pkl(venue_file)

    pid = pick_col(papers, ["PaperID", "Paper ID", "paper_id", "work_id", "id"])
    title = pick_col(papers, ["Title", "title", "display_name"])
    date = pick_col(papers, ["PublishDate", "Publish Date", "PublicationDate", "publication_date", "publication_year", "Year"])
    aiprob = pick_col(papers, ["AIProb", "AI Prob", "ai_prob", "AIProbability"])
    p_vid = pick_col(papers, ["VenueID", "Venue ID", "venue_id", "source_id"], required=False)
    p_vname = pick_col(papers, ["Venue Name", "VenueName", "venue_name", "source_display_name", "Journal"], required=False)

    df = pd.DataFrame(
        {
            "paper_id": papers[pid],
            "title": papers[title],
            "publish_date": papers[date],
            "aiprob": pd.to_numeric(papers[aiprob], errors="coerce"),
            "venue_id": papers[p_vid] if p_vid else pd.NA,
            "venue_name": papers[p_vname] if p_vname else pd.NA,
        }
    )
    df["year"], df["month"] = parse_year_month(df["publish_date"])
    df["title_len"] = df["title"].astype("string").fillna("").str.len()
    masks = {
        "missing_paper_id": missing_text(df["paper_id"]),
        "missing_title": missing_text(df["title"]),
        "unparsed_year": df["year"].isna(),
        "missing_venue": missing_text(df["venue_id"]) & missing_text(df["venue_name"]),
        "missing_aiprob": df["aiprob"].isna(),
        "invalid_aiprob": df["aiprob"].notna() & ~df["aiprob"].between(0, 1),
        "outside_2010_2024": df["year"].notna() & ~df["year"].between(2010, 2024),
    }
    valid = ~pd.concat(masks.values(), axis=1).any(axis=1)
    frame = df.loc[valid].drop_duplicates("paper_id").copy()
    frame["venue_key"] = frame["venue_id"].astype("string").str.strip()
    no_id = missing_text(frame["venue_id"])
    frame.loc[no_id, "venue_key"] = frame.loc[no_id, "venue_name"].astype("string").str.strip().str.lower()
    frame["is_ai_high"] = frame["aiprob"].ge(0.80).astype("int8")
    frame["is_nonai_high"] = frame["aiprob"].le(0.05).astype("int8")
    frame["is_ambiguous"] = ((frame["aiprob"] > 0.05) & (frame["aiprob"] < 0.80)).astype("int8")
    frame["ai_group"] = np.select([frame["is_ai_high"].eq(1), frame["is_nonai_high"].eq(1)], ["AI_high", "NonAI_high"], default="Ambiguous")
    frame["period"] = pd.cut(frame["year"].astype(int), [2009, 2014, 2019, 2024], labels=["2010-2014", "2015-2019", "2020-2024"]).astype("string")

    v_vid = pick_col(venues, ["Venue ID", "VenueID", "venue_id", "source_id"], required=False)
    v_vname = pick_col(venues, ["Venue Name", "VenueName", "venue_name", "display_name", "source_display_name"], required=False)
    v_count = pick_col(venues, ["Paper Count", "PaperCount", "paper_count", "n_papers", "count"], required=False)
    v_avg = pick_col(venues, ["AvgAIProb", "Avg AIProb", "avg_aiprob", "average_ai_prob"], required=False)
    if v_vid or v_vname:
        ven = pd.DataFrame()
        ven["venue_key"] = venues[v_vid].astype("string").str.strip() if v_vid else venues[v_vname].astype("string").str.strip().str.lower()
        if v_count:
            ven["venue_paper_count"] = pd.to_numeric(venues[v_count], errors="coerce")
        if v_avg:
            ven["venue_avg_aiprob"] = pd.to_numeric(venues[v_avg], errors="coerce")
        frame = frame.merge(ven.drop_duplicates("venue_key"), on="venue_key", how="left")
    if "venue_paper_count" not in frame.columns:
        frame["venue_paper_count"] = frame.groupby("venue_key")["paper_id"].transform("size")
    if "venue_avg_aiprob" not in frame.columns:
        frame["venue_avg_aiprob"] = frame.groupby("venue_key")["aiprob"].transform("mean")
    venue_level = frame.drop_duplicates("venue_key")[["venue_key", "venue_paper_count", "venue_avg_aiprob"]].copy()
    venue_level["venue_size_stratum"] = qcut_series(venue_level["venue_paper_count"], 3, ["small", "medium", "large"])
    venue_level["venue_aiprob_stratum"] = qcut_series(venue_level["venue_avg_aiprob"], 4, ["low", "mid_low", "mid_high", "high"])
    frame = frame.merge(venue_level[["venue_key", "venue_size_stratum", "venue_aiprob_stratum"]], on="venue_key", how="left")

    frame.to_pickle(output)
    pd.DataFrame([{"item": k, "n": int(v.sum())} for k, v in masks.items()] + [{"item": "sampling_frame_rows", "n": len(frame)}]).to_csv(
        REPORTS / "01_sampling_frame_exclusion_counts.csv", index=False, encoding="utf-8-sig"
    )
    frame.groupby(["year", "ai_group"], as_index=False).size().to_csv(REPORTS / "01_sampling_frame_year_group_counts.csv", index=False, encoding="utf-8-sig")
    (REPORTS / "02_build_sampling_frame_status.json").write_text(
        json.dumps({"status": "completed", "created_at": datetime.now(timezone.utc).isoformat(), "rows": int(len(frame))}, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
