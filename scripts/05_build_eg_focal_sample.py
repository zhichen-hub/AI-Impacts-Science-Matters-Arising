"""Build the canonical EG focal sample (~5,000 papers, full n variation).

Purpose : draw the single EG focal universe used by the P0 EG row, Pillar 1
          (engagement normalization), and Pillar 3 (min distance).
          Stratified by venue_size x period x role; NO citation-range filter
          and NO 1:1 pair matching, so the full n distribution survives.
Inputs  : data/interim/sampling_frame_2010_2024.pkl
Outputs : data/processed/eg_focal_sample.pkl
          results/status/05_build_eg_focal_sample_status.json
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


def normalize_work_id(value) -> str:
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "null"}:
        return ""
    if text.startswith("https://openalex.org/"):
        return text.rsplit("/", 1)[-1]
    if text.startswith("W"):
        return text
    try:
        return "W" + str(int(float(text)))
    except ValueError:
        return "W" + text.replace(".0", "")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target-per-role", type=int, default=_paths.EG_TARGET_FOCALS // 2)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    _paths.ensure_dirs()

    frame = pd.read_pickle(_paths.SAMPLING_FRAME)
    frame["year"] = pd.to_numeric(frame["year"], errors="coerce").astype("Int64")
    year_lo, year_hi = _paths.EG_YEAR_RANGE
    eligible = frame[
        frame["year"].between(year_lo, year_hi)
        & (frame["is_ai_high"].eq(1) | frame["is_nonai_high"].eq(1))
        & frame["venue_key"].notna()
    ].copy()
    eligible["focal_role"] = np.where(eligible["is_ai_high"].eq(1), "AI", "nonAI")

    # Build venue size and venue aiprob strata from existing columns.
    # The sampling frame has venue_paper_count and venue_avg_aiprob but no
    # pre-computed stratum buckets. If these are missing, use a degenerate
    # "all" stratum.
    size_edges = [-1, 50, 200, 1000, 5000, np.inf]
    size_labels = ["xs(<=50)", "s(51-200)", "m(201-1000)", "l(1001-5000)", "xl(>5000)"]
    if "venue_paper_count" in eligible.columns:
        eligible["venue_size_stratum"] = pd.cut(
            pd.to_numeric(eligible["venue_paper_count"], errors="coerce").fillna(0),
            bins=size_edges,
            labels=size_labels,
        ).astype(str)
    else:
        eligible["venue_size_stratum"] = "all"

    aiprob_edges = [-0.01, 0.05, 0.20, 0.50, 0.80, 1.01]
    aiprob_labels = ["lo(<=0.05)", "ml(0.05-0.20)", "mh(0.20-0.50)", "hi(0.50-0.80)", "xhi(>0.80)"]
    if "venue_avg_aiprob" in eligible.columns:
        eligible["venue_aiprob_stratum"] = pd.cut(
            pd.to_numeric(eligible["venue_avg_aiprob"], errors="coerce").fillna(0),
            bins=aiprob_edges,
            labels=aiprob_labels,
        ).astype(str)
    else:
        eligible["venue_aiprob_stratum"] = "all"

    eligible["stratum"] = (
        eligible["period"].astype(str)
        + " | size=" + eligible["venue_size_stratum"].astype(str)
        + " | venueAI=" + eligible["venue_aiprob_stratum"].astype(str)
    )

    if args.dry_run:
        print(f"Eligible rows: {len(eligible)}")
        print(eligible.groupby(["focal_role", "year"]).size())
        return

    rng = np.random.default_rng(_paths.SEED)
    target = args.target_per_role
    pool_frames: list[pd.DataFrame] = []
    for stratum, cell in eligible.groupby("stratum", sort=True):
        ai = cell[cell["focal_role"].eq("AI")]
        non = cell[cell["focal_role"].eq("nonAI")]
        # Take all from each role; we will downsample globally below.
        # Preserve the old row order (AI then non-AI within sorted strata) without iterrows.
        if not ai.empty:
            pool_frames.append(ai.assign(stratum_used=stratum))
        if not non.empty:
            pool_frames.append(non.assign(stratum_used=stratum))

    pool = pd.concat(pool_frames, ignore_index=False) if pool_frames else pd.DataFrame()
    if pool.empty:
        raise RuntimeError("No eligible focal papers in chosen year range")

    # Global downsample to target per role, preserving stratum proportions
    chosen_frames = []
    for role in ("AI", "nonAI"):
        sub = pool[pool["focal_role"].eq(role)]
        if len(sub) <= target:
            chosen_frames.append(sub)
            continue
        # Upweight rows from larger strata during the global draw.
        # This preserves broad strata while avoiding dominance by many tiny cells.
        weights = sub.groupby("stratum_used").size().reindex(sub["stratum_used"]).to_numpy()
        keep = rng.choice(sub.index.to_numpy(), size=target, replace=False, p=weights / weights.sum())
        chosen_frames.append(sub.loc[keep])
    focal = pd.concat(chosen_frames, ignore_index=True)
    focal["openalex_work_id"] = focal["paper_id"].map(normalize_work_id)
    focal["era"] = focal["year"].astype(int).map(_paths.era_for_year)

    keep_cols = [
        "paper_id",
        "openalex_work_id",
        "focal_role",
        "year",
        "publish_date",
        "period",
        "era",
        "venue_key",
        "venue_size_stratum",
        "venue_aiprob_stratum",
        "aiprob",
        "stratum_used",
    ]
    focal = focal[keep_cols].reset_index(drop=True)
    focal.to_pickle(_paths.EG_FOCAL_SAMPLE)

    counts_path = _paths.REPORTS_P1 / "p1_focal_sample_counts.csv"
    focal.groupby(["focal_role", "year", "era"], as_index=False).size().to_csv(counts_path, index=False, encoding="utf-8-sig")

    status = {
        "status": "completed",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "target_per_role": target,
        "n_focals_ai": int((focal["focal_role"] == "AI").sum()),
        "n_focals_nonai": int((focal["focal_role"] == "nonAI").sum()),
        "n_focals_total": int(len(focal)),
        "year_range": list(_paths.EG_YEAR_RANGE),
        "note": (
            "No citation-range or ratio filter applied; full n variation preserved. "
            "log(n) stratification happens post hoc in 11_p1_diagnostics.py."
        ),
    }
    (_paths.REPORTS_STATUS / "05_build_eg_focal_sample_status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
    print(f"Wrote {_paths.EG_FOCAL_SAMPLE} ({len(focal):,} focals)")


if __name__ == "__main__":
    main()
