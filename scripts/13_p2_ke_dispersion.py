"""Pillar 2 - robust dispersion metrics on the KE pair-complete sample.

Purpose : test whether the "AI narrower by 4.63%" headline survives if the
          mislabeled max-radius "diameter" is replaced by genuinely robust
          dispersion statistics, and head-to-head SPECTER2 vs SciBERT.
Inputs  : data/processed/ke_sample_pair_complete.pkl
          data/interim/ke_embeddings_*_l2.npy   (4 variants)
Outputs : results/p2/p2_dispersion.csv
          results/p2/p2_trim_topk_sensitivity.csv
          results/p2/p2_diameter.csv
          results/p2/p2_model_compare.csv
          results/p2/p2_model_compare_pivot.csv
          results/p2/p2_dispersion_ci.csv
          results/status/13_p2_ke_dispersion_status.json

For every KE embedding variant in `KE_EMBEDDINGS` and every role
{AI, nonAI} on the 5,093-pair sample, this script computes:

Centroid-based metrics:
    max_radius        : Eq. 8 (replicates paper #26's "diameter")
    p95_radius        : 95th-percentile distance to centroid
    p99_radius
    median_radius
    rms_radius        : sqrt(mean |p_i - centroid|^2)
    trim_top_{1,3,5}  : max radius after removing 1/3/5 most extreme points

Pairwise metrics (L2 distance; using d^2 = 2 - 2 cos for L2-normalized X):
    median_pairwise   : exact for small n, subsampled for large n
    true_diameter     : max_{i,j} |p_i - p_j|, computed chunked (peak RAM < 50MB)
    p95_pairwise      : 95th-percentile distance, sampled

And a SPECTER2-vs-SciBERT (citation-aware vs text-only) head-to-head
table that pivots the per-variant metrics into a single comparison.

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


# ---------------------------------------------------------------------------
# Distance utilities (exploit L2 normalisation: d^2 = 2 - 2 cos)
# ---------------------------------------------------------------------------
def median_pairwise_distance_l2(
    X: np.ndarray,
    max_pairs: int = 5_000_000,
    rng=None,
    sample_chunk: int = 50_000,
) -> float:
    """Median pairwise L2 distance. Exact when feasible, otherwise sampled."""
    n = X.shape[0]
    n_pairs = n * (n - 1) // 2
    if rng is None:
        rng = np.random.default_rng(0)
    if n_pairs <= max_pairs:
        Xn = X.astype(np.float32, copy=False)
        sims = Xn @ Xn.T
        iu = np.triu_indices(n, k=1)
        sims_flat = sims[iu]
        d = np.sqrt(np.clip(2.0 - 2.0 * sims_flat, 0.0, None))
        return float(np.median(d))
    i_idx = rng.integers(0, n, size=max_pairs)
    j_idx = rng.integers(0, n, size=max_pairs)
    mask = i_idx != j_idx
    i_idx = i_idx[mask]
    j_idx = j_idx[mask]
    Xn = X.astype(np.float32, copy=False)
    d = np.empty(len(i_idx), dtype=np.float32)
    for start in range(0, len(i_idx), sample_chunk):
        end = min(start + sample_chunk, len(i_idx))
        sims = np.einsum("ij,ij->i", Xn[i_idx[start:end]], Xn[j_idx[start:end]])
        d[start:end] = np.sqrt(np.clip(2.0 - 2.0 * sims, 0.0, None))
    return float(np.median(d))


def diameter_and_p95(X: np.ndarray, chunk: int = 512, sample_chunk: int = 50_000) -> tuple[float, float]:
    """Exact diameter and sampled p95 pairwise L2 on L2-normalised X."""
    n = X.shape[0]
    X = X.astype(np.float32, copy=False)
    min_cos_global = 1.0
    rng = np.random.default_rng(0)
    sample_size = min(500_000, n * (n - 1) // 2)
    i_idx = rng.integers(0, n, size=sample_size)
    j_idx = rng.integers(0, n, size=sample_size)
    mask = i_idx != j_idx
    i_idx = i_idx[mask]
    j_idx = j_idx[mask]
    sims = np.empty(len(i_idx), dtype=np.float32)
    for start in range(0, len(i_idx), sample_chunk):
        end = min(start + sample_chunk, len(i_idx))
        sims[start:end] = np.einsum("ij,ij->i", X[i_idx[start:end]], X[j_idx[start:end]])
    p95_cos = float(np.percentile(sims, 5))  # 5th cos pct = 95th distance pct
    for a in range(0, n, chunk):
        Xa = X[a:a + chunk]
        for b in range(a, n, chunk):
            Xb = X[b:b + chunk]
            sims_block = Xa @ Xb.T
            if a == b:
                np.fill_diagonal(sims_block, 1.0)
            block_min = float(sims_block.min())
            if block_min < min_cos_global:
                min_cos_global = block_min
    diameter = float(np.sqrt(max(0.0, 2.0 - 2.0 * min_cos_global)))
    p95_dist = float(np.sqrt(max(0.0, 2.0 - 2.0 * p95_cos)))
    return diameter, p95_dist


# ---------------------------------------------------------------------------
# Per-role dispersion (centroid-based)
# ---------------------------------------------------------------------------
def dispersion_for_role(X: np.ndarray) -> dict:
    centroid = X.mean(axis=0)
    radii = np.linalg.norm(X - centroid, axis=1)
    sorted_r = np.sort(radii)
    return {
        "n": int(X.shape[0]),
        "max_radius": float(radii.max()),
        "p95_radius": float(np.percentile(radii, 95)),
        "p99_radius": float(np.percentile(radii, 99)),
        "median_radius": float(np.median(radii)),
        "rms_radius": float(np.sqrt((radii ** 2).mean())),
        "trim_top1_max": float(sorted_r[-2]) if len(sorted_r) >= 2 else np.nan,
        "trim_top3_max": float(sorted_r[-4]) if len(sorted_r) >= 4 else np.nan,
        "trim_top5_max": float(sorted_r[-6]) if len(sorted_r) >= 6 else np.nan,
        "median_pairwise": median_pairwise_distance_l2(X),
    }


# ---------------------------------------------------------------------------
# Matched-pair bootstrap (95% CIs for dispersion metrics)
# ---------------------------------------------------------------------------
_LIGHT_METRICS = ("max_radius", "p95_radius", "p99_radius", "median_radius", "rms_radius")


def dispersion_fast(X: np.ndarray) -> dict:
    """Centroid-radius metrics only (skip median_pairwise) for bootstrap loops."""
    centroid = X.mean(axis=0)
    radii = np.linalg.norm(X - centroid, axis=1)
    return {
        "max_radius": float(radii.max()),
        "p95_radius": float(np.percentile(radii, 95)),
        "p99_radius": float(np.percentile(radii, 99)),
        "median_radius": float(np.median(radii)),
        "rms_radius": float(np.sqrt((radii ** 2).mean())),
    }


def matched_pair_bootstrap(
    sample: pd.DataFrame,
    arr: np.ndarray,
    n_boot: int = 1000,
    seed: int = 20260518,
) -> list[dict]:
    """For each centroid-radius metric, resample pair_ids with replacement and
    record AI/nonAI percentile differences. Returns one row per metric with
    point estimate plus percentile-bootstrap 95% CI on (AI - nonAI) and on
    pct_diff_vs_non.
    """
    pair_groups = sample.groupby("pair_id")
    pair_ids = np.array(sorted(pair_groups.groups.keys()))

    # Precompute AI/nonAI row indices for each pair
    ai_rows = []
    non_rows = []
    for pid in pair_ids:
        g = pair_groups.get_group(pid)
        ai_r = g.index[g["s1_role"].eq("AI")].to_numpy()
        non_r = g.index[g["s1_role"].eq("nonAI")].to_numpy()
        if len(ai_r) == 0 or len(non_r) == 0:
            continue
        ai_rows.append(int(ai_r[0]))
        non_rows.append(int(non_r[0]))
    ai_rows = np.asarray(ai_rows)
    non_rows = np.asarray(non_rows)

    rng = np.random.default_rng(seed)
    n_pairs = len(ai_rows)
    boot_ai = {m: np.empty(n_boot, dtype=np.float64) for m in _LIGHT_METRICS}
    boot_non = {m: np.empty(n_boot, dtype=np.float64) for m in _LIGHT_METRICS}

    for b in range(n_boot):
        idx = rng.integers(0, n_pairs, size=n_pairs)
        ai_X = arr[ai_rows[idx]]
        non_X = arr[non_rows[idx]]
        d_ai = dispersion_fast(ai_X)
        d_non = dispersion_fast(non_X)
        for m in _LIGHT_METRICS:
            boot_ai[m][b] = d_ai[m]
            boot_non[m][b] = d_non[m]

    # Point estimates on the full sample
    pt_ai = dispersion_fast(arr[ai_rows])
    pt_non = dispersion_fast(arr[non_rows])

    rows: list[dict] = []
    for m in _LIGHT_METRICS:
        diff_dist = boot_ai[m] - boot_non[m]
        pct_dist = 100.0 * diff_dist / np.where(boot_non[m] == 0, np.nan, boot_non[m])
        rows.append({
            "metric": m,
            "ai_value": pt_ai[m],
            "nonai_value": pt_non[m],
            "diff": pt_ai[m] - pt_non[m],
            "pct_diff_vs_non": 100.0 * (pt_ai[m] - pt_non[m]) / pt_non[m] if pt_non[m] else np.nan,
            "ci_low_diff": float(np.nanpercentile(diff_dist, 2.5)),
            "ci_high_diff": float(np.nanpercentile(diff_dist, 97.5)),
            "ci_low_pct": float(np.nanpercentile(pct_dist, 2.5)),
            "ci_high_pct": float(np.nanpercentile(pct_dist, 97.5)),
            "n_pairs": int(n_pairs),
            "n_boot": int(n_boot),
        })
    return rows


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------
def main() -> None:
    _paths.ensure_dirs()
    sample = pd.read_pickle(_paths.KE_PAIR_COMPLETE).reset_index(drop=True)

    disp_rows: list[dict] = []
    trim_rows: list[dict] = []
    diam_rows: list[dict] = []
    ci_rows: list[dict] = []

    for variant, fname in _paths.KE_EMBEDDINGS.items():
        path = _paths.KE_EMBED_DIR / fname
        if not path.exists():
            continue
        arr = np.load(path, mmap_mode="r").astype(np.float32)
        if len(arr) != len(sample):
            raise ValueError(f"{variant}: embedding rows {len(arr)} != sample rows {len(sample)}")
        ai_idx = sample.index[sample["s1_role"].eq("AI")].to_numpy()
        non_idx = sample.index[sample["s1_role"].eq("nonAI")].to_numpy()
        ai_X = np.asarray(arr[ai_idx])
        non_X = np.asarray(arr[non_idx])

        ai_disp = dispersion_for_role(ai_X)
        non_disp = dispersion_for_role(non_X)
        row = {"embedding": variant}
        for k, v in ai_disp.items():
            row[f"ai_{k}"] = v
        for k, v in non_disp.items():
            row[f"nonai_{k}"] = v
        for metric in ["max_radius", "p95_radius", "median_radius", "rms_radius", "median_pairwise"]:
            ai_v = ai_disp[metric]
            non_v = non_disp[metric]
            row[f"diff_{metric}"] = ai_v - non_v
            row[f"pct_diff_{metric}"] = 100 * (ai_v - non_v) / non_v if non_v else np.nan
        disp_rows.append(row)

        for k in (0, 1, 3, 5):
            ai_sorted = np.sort(np.linalg.norm(ai_X - ai_X.mean(0), axis=1))
            non_sorted = np.sort(np.linalg.norm(non_X - non_X.mean(0), axis=1))
            ai_max = float(ai_sorted[-1 - k]) if len(ai_sorted) > k else np.nan
            non_max = float(non_sorted[-1 - k]) if len(non_sorted) > k else np.nan
            trim_rows.append({
                "embedding": variant,
                "trim_k": k,
                "ai_max_radius_trimmed": ai_max,
                "nonai_max_radius_trimmed": non_max,
                "diff": ai_max - non_max,
                "pct_diff_vs_non": 100 * (ai_max - non_max) / non_max if non_max else np.nan,
            })

        # Matched-pair bootstrap (centroid-radius metrics only — pairwise
        # diameter is too expensive to bootstrap 1000x)
        boot_rows = matched_pair_bootstrap(sample, arr, n_boot=1000, seed=_paths.SEED)
        for br in boot_rows:
            br["embedding"] = variant
            ci_rows.append(br)

        ai_d, ai_p95 = diameter_and_p95(ai_X)
        non_d, non_p95 = diameter_and_p95(non_X)
        diam_rows.append({
            "embedding": variant,
            "ai_n": int(len(ai_X)),
            "nonai_n": int(len(non_X)),
            "ai_diameter": ai_d,
            "nonai_diameter": non_d,
            "diameter_diff": ai_d - non_d,
            "diameter_pct_diff_vs_non": 100 * (ai_d - non_d) / non_d if non_d else np.nan,
            "ai_p95_pairwise": ai_p95,
            "nonai_p95_pairwise": non_p95,
            "p95_diff": ai_p95 - non_p95,
            "p95_pct_diff_vs_non": 100 * (ai_p95 - non_p95) / non_p95 if non_p95 else np.nan,
        })

    disp = pd.DataFrame(disp_rows)
    trim = pd.DataFrame(trim_rows)
    diam = pd.DataFrame(diam_rows)

    disp.to_csv(_paths.REPORTS_P2 / "p2_dispersion.csv", index=False, encoding="utf-8-sig")
    trim.to_csv(_paths.REPORTS_P2 / "p2_trim_topk_sensitivity.csv", index=False, encoding="utf-8-sig")
    diam.to_csv(_paths.REPORTS_P2 / "p2_diameter.csv", index=False, encoding="utf-8-sig")
    ci_df = pd.DataFrame(ci_rows)
    if not ci_df.empty:
        ci_df = ci_df[[
            "embedding", "metric", "ai_value", "nonai_value",
            "diff", "pct_diff_vs_non",
            "ci_low_diff", "ci_high_diff", "ci_low_pct", "ci_high_pct",
            "n_pairs", "n_boot",
        ]]
    ci_df.to_csv(_paths.REPORTS_P2 / "p2_dispersion_ci.csv", index=False, encoding="utf-8-sig")

    # SPECTER2 vs SciBERT head-to-head (raw vs masked, all metrics)
    merged = disp.merge(
        diam[[
            "embedding", "ai_diameter", "nonai_diameter", "diameter_pct_diff_vs_non",
            "ai_p95_pairwise", "nonai_p95_pairwise", "p95_pct_diff_vs_non",
        ]],
        on="embedding", how="left",
    )

    metric_cols = ["max_radius", "p95_radius", "median_radius", "rms_radius", "median_pairwise"]
    compare_rows: list[dict] = []
    for _, r in merged.iterrows():
        emb = r["embedding"]
        base_model = emb.replace("_masked", "")
        masked = "_masked" in emb
        for m in metric_cols:
            compare_rows.append({
                "embedding": emb,
                "base_model": base_model,
                "masked": masked,
                "metric": m,
                "ai_value": r[f"ai_{m}"],
                "nonai_value": r[f"nonai_{m}"],
                "diff": r[f"diff_{m}"],
                "pct_diff_vs_non": r[f"pct_diff_{m}"],
            })
        compare_rows.append({
            "embedding": emb,
            "base_model": base_model,
            "masked": masked,
            "metric": "true_diameter",
            "ai_value": r["ai_diameter"],
            "nonai_value": r["nonai_diameter"],
            "diff": r["ai_diameter"] - r["nonai_diameter"],
            "pct_diff_vs_non": r["diameter_pct_diff_vs_non"],
        })
        compare_rows.append({
            "embedding": emb,
            "base_model": base_model,
            "masked": masked,
            "metric": "p95_pairwise",
            "ai_value": r["ai_p95_pairwise"],
            "nonai_value": r["nonai_p95_pairwise"],
            "diff": r["ai_p95_pairwise"] - r["nonai_p95_pairwise"],
            "pct_diff_vs_non": r["p95_pct_diff_vs_non"],
        })
    compare = pd.DataFrame(compare_rows)
    compare.to_csv(_paths.REPORTS_P2 / "p2_model_compare.csv", index=False, encoding="utf-8-sig")

    pivot = compare.pivot_table(
        index=["metric"],
        columns=["base_model", "masked"],
        values="pct_diff_vs_non",
        aggfunc="first",
    )
    pivot.to_csv(_paths.REPORTS_P2 / "p2_model_compare_pivot.csv", encoding="utf-8-sig")

    status = {
        "status": "completed",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "variants_evaluated": [r["embedding"] for r in disp_rows],
        "trim_rows": int(len(trim_rows)),
        "model_compare_rows": int(len(compare_rows)),
        "ci_rows": int(len(ci_rows)),
        "ci_n_boot": 1000,
    }
    (_paths.REPORTS_STATUS / "13_p2_ke_dispersion_status.json").write_text(
        json.dumps(status, indent=2), encoding="utf-8"
    )
    print(json.dumps(status, indent=2))


if __name__ == "__main__":
    main()
