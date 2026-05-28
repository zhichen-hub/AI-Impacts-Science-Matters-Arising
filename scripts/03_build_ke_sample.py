"""Build the KE analysis sample: 5,400 matched pairs, pair-complete text sample.

Purpose : draw the 1:1 AI-vs-nonAI matched focal set used by Pillar 2 (KE
          dispersion). For every retained focal, fetch title+abstract from
          OpenAlex so SPECTER2/SciBERT embeddings can be computed downstream.
Inputs  : data/interim/sampling_frame_2010_2024.pkl
          data/interim/ke_openalex_text_cache.pkl  (warm cache, written
          incrementally during OpenAlex pulls)
Outputs : data/processed/ke_sample_pair_complete.pkl
          results/status/03_build_ke_sample_status.json
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests


_HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("_paths", _HERE / "00_paths.py")
_paths = importlib.util.module_from_spec(spec)
sys.modules["_paths"] = _paths
spec.loader.exec_module(_paths)

ROOT = _paths.ROOT
REPORTS = _paths.REPORTS_STATUS
KE_INTERIM_DIR = _paths.KE_INTERIM_DIR
KE_DIR = _paths.KE_DIR
SEED = 20260116
OPENALEX_API = "https://api.openalex.org/works"


def restore_abstract(inv) -> str:
    if inv is None or (isinstance(inv, float) and pd.isna(inv)) or not isinstance(inv, dict):
        return ""
    try:
        max_pos = max(pos for positions in inv.values() for pos in positions)
        words = [""] * (max_pos + 1)
        for word, positions in inv.items():
            for pos in positions:
                if 0 <= pos < len(words):
                    words[pos] = word
        return " ".join(words).strip()
    except Exception:
        return ""


def fetch_work(work_id: str, mailto: str = "", api_key: str = "") -> dict:
    params = {"select": "id,doi,display_name,publication_year,language,cited_by_count,abstract_inverted_index"}
    if mailto:
        params["mailto"] = mailto
    if api_key:
        params["api_key"] = api_key
    url = f"{OPENALEX_API}/{work_id}"
    for attempt in range(5):
        r = requests.get(url, params=params, timeout=60)
        if r.status_code in {429, 500, 502, 503, 504}:
            time.sleep(2**attempt + 0.5)
            continue
        r.raise_for_status()
        return r.json()
    r.raise_for_status()
    return {}


def make_pairs(frame: pd.DataFrame, target_pairs: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    eligible = frame[frame["is_ai_high"].eq(1) | frame["is_nonai_high"].eq(1)].copy()
    eligible["stratum"] = eligible["period"].astype(str) + " | size=" + eligible["venue_size_stratum"].astype(str) + " | venueAI=" + eligible["venue_aiprob_stratum"].astype(str)
    rng = np.random.default_rng(SEED)
    pair_rows = []
    sample_rows = []
    pair_id = 0
    for _, cell in eligible.groupby(["stratum", "venue_key", "year"], sort=True):
        ai = cell[cell["is_ai_high"].eq(1)].sample(frac=1, random_state=int(rng.integers(1, 2**31 - 1)))
        non = cell[cell["is_nonai_high"].eq(1)].sample(frac=1, random_state=int(rng.integers(1, 2**31 - 1)))
        n = min(len(ai), len(non))
        for k in range(n):
            pair_id += 1
            a = ai.iloc[k]
            b = non.iloc[k]
            pair_rows.append(
                {
                    "pair_id": pair_id,
                    "stratum": a["stratum"],
                    "venue_key": a["venue_key"],
                    "year": int(a["year"]),
                    "ai_paper_id": a["paper_id"],
                    "nonai_paper_id": b["paper_id"],
                    "ai_aiprob": a["aiprob"],
                    "nonai_aiprob": b["aiprob"],
                }
            )
            for role, row, matched in [("AI", a, b), ("nonAI", b, a)]:
                rec = row.to_dict()
                rec["pair_id"] = pair_id
                rec["s1_role"] = role
                rec["matched_paper_id"] = matched["paper_id"]
                sample_rows.append(rec)
            if pair_id >= target_pairs:
                return pd.DataFrame(pair_rows), pd.DataFrame(sample_rows)
    return pd.DataFrame(pair_rows), pd.DataFrame(sample_rows)


def add_openalex_text(sample: pd.DataFrame, cache_path: Path, fetch_missing: bool) -> pd.DataFrame:
    if cache_path.exists():
        cache = pd.read_pickle(cache_path)
    else:
        cache = pd.DataFrame()
    cached = {} if cache.empty else {str(row["openalex_work_id"]): row for _, row in cache.iterrows()}
    rows = []
    mailto = os.environ.get("OPENALEX_MAILTO", "")
    api_key = os.environ.get("OPENALEX_API_KEY", "")
    for _, row in sample.iterrows():
        wid = "W" + str(row["paper_id"]).replace(".0", "")
        if wid in cached:
            meta = dict(cached[wid])
        elif fetch_missing:
            w = fetch_work(wid, mailto=mailto, api_key=api_key)
            meta = {
                "openalex_work_id": wid,
                "api_display_name": w.get("display_name"),
                "api_publication_year": w.get("publication_year"),
                "api_language": w.get("language"),
                "api_cited_by_count": w.get("cited_by_count"),
                "api_doi": w.get("doi"),
                "abstract": restore_abstract(w.get("abstract_inverted_index")),
            }
            cached[wid] = meta
        else:
            meta = {"openalex_work_id": wid, "abstract": ""}
        rec = row.to_dict()
        rec.update(meta)
        rows.append(rec)
    out = pd.DataFrame(rows)
    for col in ["api_display_name", "api_publication_year", "api_language", "api_cited_by_count", "api_doi", "abstract"]:
        if col not in out.columns:
            out[col] = pd.NA
    pd.DataFrame(list(cached.values())).to_pickle(cache_path)
    out["title_clean"] = out["title"].fillna("").astype(str).str.lower()
    out["abstract_clean"] = out["abstract"].fillna("").astype(str).str.lower()
    out["has_english_abstract"] = out["api_language"].eq("en") & out["abstract_clean"].str.split().str.len().ge(20)
    out["text_title_abstract"] = out["title_clean"] + " [SEP] " + out["abstract_clean"]
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sampling-frame", default=str(_paths.SAMPLING_FRAME))
    parser.add_argument("--target-pairs", type=int, default=5400)
    parser.add_argument("--fetch-missing-openalex", action="store_true")
    parser.add_argument("--write-preview", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.dry_run:
        print(f"Would read {args.sampling_frame}")
        print(f"Would write {KE_INTERIM_DIR / 'ke_matched_pairs_5400.pkl'} and {_paths.KE_PAIR_COMPLETE}")
        return
    _paths.ensure_dirs()
    frame = pd.read_pickle(args.sampling_frame)
    pairs, sample = make_pairs(frame, args.target_pairs)
    pairs.to_pickle(KE_INTERIM_DIR / "ke_matched_pairs_5400.pkl")
    sample.to_pickle(KE_INTERIM_DIR / "ke_matched_sample_10800.pkl")
    text = add_openalex_text(sample, _paths.KE_OPENALEX_CACHE, args.fetch_missing_openalex)
    text.to_pickle(KE_INTERIM_DIR / "ke_sample_with_text.pkl")
    complete_ids = text[text["has_english_abstract"].eq(True)].groupby("pair_id")["s1_role"].nunique()
    complete_ids = complete_ids[complete_ids.ge(2)].index
    final = text[text["pair_id"].isin(complete_ids)].sort_values(["pair_id", "s1_role"]).reset_index(drop=True)
    final.to_pickle(_paths.KE_PAIR_COMPLETE)
    if args.write_preview:
        final.drop(columns=["abstract"], errors="ignore").to_csv(REPORTS / "02_ke_sample_pair_complete_no_abstract.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(
        [
            {"stage": "matched_pairs_initial", "pairs": len(pairs), "papers": len(sample)},
            {"stage": "with_text_table", "pairs": text["pair_id"].nunique(), "papers": len(text)},
            {"stage": "pair_complete_text", "pairs": final["pair_id"].nunique(), "papers": len(final)},
        ]
    ).to_csv(REPORTS / "02_ke_sample_counts.csv", index=False, encoding="utf-8-sig")
    (REPORTS / "03_build_ke_sample_status.json").write_text(
        json.dumps({"status": "completed", "created_at": datetime.now(timezone.utc).isoformat(), "final_pairs": int(final["pair_id"].nunique())}, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
