"""Pillar 3 - minimum-distance sample-size diagnostics.

Purpose : test whether the "closest disengaged pairs 76.51% closer than
          closest engaged pairs" finding (paper #26, Fig 4d) is partly a
          sample-size artefact: disengaged pools are much larger than engaged
          pools, and a minimum-distance is an extreme-value statistic.
Inputs  : data/processed/engaged_disengaged_pairs.pkl
          data/processed/citing_work_embedding_index.csv
          data/interim/citing_embeddings_*_l2.npy   (4 variants)
Outputs : results/p3/p3_equal_n_per_focal.csv
          results/p3/p3_equal_n_bootstrap.csv
          results/p3/p3_min_curve.csv
          results/p3/p3_memo_numbers.json
          results/status/14_p3_min_distance_status.json

Three analyses in one script:

1. Focal-level equal-n bootstrap (B = 500). For each focal with engaged
   pair count >= 10, subsample its disengaged pool down to the engaged
   size (without replacement) B times, compute min / p1 / p5 of each
   subsample, then run a paired Wilcoxon engaged vs disengaged-equal-n
   across focals (split by AI / non-AI). Tests whether the engaged
   minimum is closer than disengaged minima drawn at equal pool size.

2. Global min-vs-n curve. Pool all engaged and disengaged distances
   per role per variant; subsample at n in {1k, 10k, 100k, 1M} (clipped
   to availability), R = 200; record mean(min) and mean(p1). If the
   disengaged minimum decays monotonically toward zero with n, the
   raw min-distance gap reported in paper #26 is largely a sample-size
   asymmetry effect.

3. Memo numbers JSON. Extracts the headline cells from the two CSV
   outputs into results/p3/p3_memo_numbers.json for the hand-written
   summary.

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


B_BOOTSTRAP = 500
MIN_ENGAGED = 10
SAMPLE_SIZES = [1_000, 10_000, 100_000, 1_000_000]
R_CURVE = 200


def pair_distances(arr: np.ndarray, left_idx: np.ndarray, right_idx: np.ndarray, chunk: int = 100_000) -> np.ndarray:
    out = np.empty(len(left_idx), dtype=np.float32)
    for s in range(0, len(left_idx), chunk):
        e = min(s + chunk, len(left_idx))
        out[s:e] = np.linalg.norm(arr[left_idx[s:e]] - arr[right_idx[s:e]], axis=1)
    return out


def load_pairs_with_distances() -> pd.DataFrame:
    """Load engaged/disengaged pairs and append precomputed distances per variant."""
    pairs = pd.read_pickle(_paths.ENGAGED_DISENGAGED_PAIRS)
    index = pd.read_csv(_paths.CITING_EMBED_INDEX)
    id_to_row = dict(zip(index["citing_work_id"].astype(str), index["embedding_row"].astype(int)))
    pairs["earlier_row"] = pairs["earlier_work_id"].astype(str).map(id_to_row)
    pairs["later_row"] = pairs["later_work_id"].astype(str).map(id_to_row)
    pairs = pairs[pairs["earlier_row"].notna() & pairs["later_row"].notna()].copy()
    pairs["earlier_row"] = pairs["earlier_row"].astype(int)
    pairs["later_row"] = pairs["later_row"].astype(int)

    for variant, fname in _paths.CITING_EMBEDDINGS.items():
        path = _paths.CITING_EMBED_DIR / fname
        if not path.exists():
            continue
        arr = np.load(path, mmap_mode="r").astype(np.float32)
        pairs[f"d_{variant}"] = pair_distances(arr, pairs["earlier_row"].to_numpy(), pairs["later_row"].to_numpy())
    return pairs


def equal_n_bootstrap(pairs: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-focal equal-n bootstrap, returns (per-focal table, paired-Wilcoxon table)."""
    rng = np.random.default_rng(_paths.SEED)
    focal_rows: list[dict] = []

    for (fpid, role), g in pairs.groupby(["focal_pair_id", "focal_role"], sort=False):
        eng = g[g["pair_type"] == "engaged"]
        dis = g[g["pair_type"] == "disengaged"]
        n_eng = len(eng)
        n_dis = len(dis)
        if n_eng < MIN_ENGAGED or n_dis < n_eng:
            continue
        row = {
            "focal_pair_id": fpid,
            "focal_role": role,
            "n_engaged": int(n_eng),
            "n_disengaged_full": int(n_dis),
        }
        for variant in _paths.CITING_EMBEDDINGS:
            col = f"d_{variant}"
            if col not in g.columns:
                continue
            eng_d = eng[col].to_numpy()
            dis_d_full = dis[col].to_numpy()
            row[f"{variant}_min_engaged"] = float(eng_d.min())
            row[f"{variant}_p1_engaged"] = float(np.percentile(eng_d, 1))
            row[f"{variant}_p5_engaged"] = float(np.percentile(eng_d, 5))
            min_samples = np.empty(B_BOOTSTRAP, dtype=np.float32)
            p1_samples = np.empty(B_BOOTSTRAP, dtype=np.float32)
            p5_samples = np.empty(B_BOOTSTRAP, dtype=np.float32)
            for b in range(B_BOOTSTRAP):
                idx = rng.choice(n_dis, size=n_eng, replace=False)
                sub = dis_d_full[idx]
                min_samples[b] = sub.min()
                p1_samples[b] = np.percentile(sub, 1)
                p5_samples[b] = np.percentile(sub, 5)
            row[f"{variant}_min_disengaged_equal_n_mean"] = float(min_samples.mean())
            row[f"{variant}_min_disengaged_equal_n_p5"] = float(np.percentile(min_samples, 5))
            row[f"{variant}_min_disengaged_equal_n_p95"] = float(np.percentile(min_samples, 95))
            row[f"{variant}_p5_disengaged_equal_n_mean"] = float(p5_samples.mean())
        focal_rows.append(row)
    per_focal = pd.DataFrame(focal_rows)

    test_rows: list[dict] = []
    for variant in _paths.CITING_EMBEDDINGS:
        for role, g in per_focal.groupby("focal_role"):
            eng_col = f"{variant}_min_engaged"
            dis_col = f"{variant}_min_disengaged_equal_n_mean"
            if eng_col not in g.columns or dis_col not in g.columns:
                continue
            sub = g[[eng_col, dis_col]].dropna()
            if len(sub) < 10:
                continue
            try:
                # zero_method='wilcox' = scipy default; pinned explicitly for reproducibility
                w = stats.wilcoxon(sub[eng_col], sub[dis_col], zero_method='wilcox')
                stat = float(w.statistic)
                pval = float(w.pvalue)
            except Exception:
                stat = np.nan
                pval = np.nan
            test_rows.append({
                "embedding": variant,
                "focal_role": role,
                "n_focals": int(len(sub)),
                "mean_engaged_min": float(sub[eng_col].mean()),
                "mean_disengaged_equal_n_min": float(sub[dis_col].mean()),
                "diff_engaged_minus_equal_n_disengaged": float((sub[eng_col] - sub[dis_col]).mean()),
                "wilcoxon_stat": stat,
                "wilcoxon_p": pval,
            })
    return per_focal, pd.DataFrame(test_rows)


def min_vs_n_curve(pairs: pd.DataFrame) -> pd.DataFrame:
    """Global pooled min-vs-n decay curve per (variant, role, pair_type)."""
    rng = np.random.default_rng(_paths.SEED)
    rows: list[dict] = []
    for variant in _paths.CITING_EMBEDDINGS:
        col = f"d_{variant}"
        if col not in pairs.columns:
            continue
        d_all = pairs[col].to_numpy()
        for role in ("AI", "nonAI"):
            for ptype in ("engaged", "disengaged"):
                mask = (pairs["focal_role"] == role) & (pairs["pair_type"] == ptype)
                d_pool = d_all[mask.to_numpy()]
                if len(d_pool) == 0:
                    continue
                for n in SAMPLE_SIZES:
                    if n > len(d_pool):
                        continue
                    mins = np.empty(R_CURVE, dtype=np.float32)
                    p1s = np.empty(R_CURVE, dtype=np.float32)
                    for r in range(R_CURVE):
                        idx = rng.choice(len(d_pool), size=n, replace=False)
                        sub = d_pool[idx]
                        mins[r] = sub.min()
                        p1s[r] = np.percentile(sub, 1)
                    rows.append({
                        "embedding": variant,
                        "focal_role": role,
                        "pair_type": ptype,
                        "n_subsample": n,
                        "pool_size": int(len(d_pool)),
                        "mean_min": float(mins.mean()),
                        "min_min": float(mins.min()),
                        "p95_min": float(np.percentile(mins, 95)),
                        "mean_p1": float(p1s.mean()),
                    })
    return pd.DataFrame(rows)


def emit_memo_numbers(eq_path: Path, curve_path: Path, out_path: Path) -> dict:
    """Extract headline cells from the two CSVs into a compact JSON."""
    payload: dict = {"created_at": datetime.now(timezone.utc).isoformat()}
    if eq_path.exists():
        payload["equal_n_bootstrap"] = pd.read_csv(eq_path).to_dict("records")
    else:
        payload["equal_n_bootstrap"] = None
    if curve_path.exists():
        payload["min_curve"] = pd.read_csv(curve_path).to_dict("records")
    else:
        payload["min_curve"] = None
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main() -> None:
    _paths.ensure_dirs()

    pairs = load_pairs_with_distances()

    per_focal, test_table = equal_n_bootstrap(pairs)
    per_focal.to_csv(_paths.REPORTS_P3 / "p3_equal_n_per_focal.csv", index=False, encoding="utf-8-sig")
    test_table.to_csv(_paths.REPORTS_P3 / "p3_equal_n_bootstrap.csv", index=False, encoding="utf-8-sig")

    curve = min_vs_n_curve(pairs)
    curve.to_csv(_paths.REPORTS_P3 / "p3_min_curve.csv", index=False, encoding="utf-8-sig")

    memo = emit_memo_numbers(
        _paths.REPORTS_P3 / "p3_equal_n_bootstrap.csv",
        _paths.REPORTS_P3 / "p3_min_curve.csv",
        _paths.REPORTS_P3 / "p3_memo_numbers.json",
    )

    status = {
        "status": "completed",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "n_focals_tested": int(len(per_focal)),
        "n_wilcoxon_rows": int(len(test_table)),
        "n_curve_rows": int(len(curve)),
        "B": B_BOOTSTRAP,
        "R_curve": R_CURVE,
        "sample_sizes": SAMPLE_SIZES,
        "has_memo_equal_n": memo.get("equal_n_bootstrap") is not None,
        "has_memo_min_curve": memo.get("min_curve") is not None,
    }
    (_paths.REPORTS_STATUS / "14_p3_min_distance_status.json").write_text(
        json.dumps(status, indent=2), encoding="utf-8"
    )
    print(json.dumps(status, indent=2))


if __name__ == "__main__":
    main()
