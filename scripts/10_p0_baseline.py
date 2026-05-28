"""P0 in-sample baseline (approximation of paper #26's headline metrics).

Purpose : reproduce the DIRECTIONAL pattern of paper #26's two headline
          metrics on our local samples - max-radius KE (Eq. 8) on the
          KE pair-complete sample, and EG = k / C(n,2) (Eq. 11)
          aggregated from the per-focal EG table. This is an
          in-pipeline baseline, NOT a Source-Data replication;
          magnitudes will not match 4.63% / 22%.
Inputs  : data/processed/ke_sample_pair_complete.pkl
          data/interim/ke_embeddings_*_l2.npy
          data/processed/eg_per_focal.pkl
Outputs : results/p0/p0_ke_baseline.csv
          results/p0/p0_eg_baseline.csv
          results/p0/p0_baseline_table.csv
          results/status/10_p0_baseline_status.json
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


def ke_max_radius_per_role(embedding_path: Path, sample: pd.DataFrame) -> dict:
    """Original Eq. 8 KE on a single embedding, split by AI / non-AI role."""
    arr = np.load(embedding_path, mmap_mode="r").astype(np.float32)
    if len(arr) != len(sample):
        raise ValueError(f"embedding rows {len(arr)} != sample rows {len(sample)}")
    out = {}
    for role in ("AI", "nonAI"):
        idx = sample.index[sample["s1_role"].eq(role)].to_numpy()
        X = np.asarray(arr[idx])
        centroid = X.mean(axis=0)
        d = np.linalg.norm(X - centroid, axis=1)
        out[role] = {"n": int(len(X)), "ke_max_radius": float(d.max())}
    return out


def main() -> None:
    _paths.ensure_dirs()

    # ---- KE baseline (max radius) on the 5,093-pair sample ----
    ke_sample = pd.read_pickle(_paths.KE_PAIR_COMPLETE).reset_index(drop=True)
    ke_rows: list[dict] = []
    for variant, fname in _paths.KE_EMBEDDINGS.items():
        path = _paths.KE_EMBED_DIR / fname
        if not path.exists():
            continue
        per_role = ke_max_radius_per_role(path, ke_sample)
        ai_r = per_role["AI"]["ke_max_radius"]
        non_r = per_role["nonAI"]["ke_max_radius"]
        ke_rows.append(
            {
                "metric": "ke_max_radius (Eq.8)",
                "embedding": variant,
                "ai_value": ai_r,
                "nonai_value": non_r,
                "ai_minus_nonai": ai_r - non_r,
                "pct_diff_vs_nonai": 100 * (ai_r - non_r) / non_r if non_r else np.nan,
                "ai_n": per_role["AI"]["n"],
                "nonai_n": per_role["nonAI"]["n"],
            }
        )

    # ---- EG baseline on the canonical per-focal table from 07 ----
    eg_by_focal = pd.read_pickle(_paths.EG_PER_FOCAL)
    eg_rows: list[dict] = []
    if not eg_by_focal.empty:
        for role, group in eg_by_focal.groupby("focal_role"):
            denom_sum = (group["n_citing"] * (group["n_citing"] - 1) // 2).sum()
            eg_rows.append(
                {
                    "metric": "eg_mean (Eq.11)",
                    "role": role,
                    "n_focals": int(len(group)),
                    "mean_eg": float(group["eg"].mean()),
                    "median_eg": float(group["eg"].median()),
                    "weighted_eg": float(group["k_engaged"].sum() / max(1, int(denom_sum))),
                    "mean_n_citing": float(group["n_citing"].mean()),
                }
            )

    # ---- Pairwise EG diff (AI vs non-AI weighted) ----
    pairwise_summary = {}
    if not eg_by_focal.empty:
        mean_ai = eg_by_focal[eg_by_focal["focal_role"].eq("AI")]["eg"].mean()
        mean_non = eg_by_focal[eg_by_focal["focal_role"].eq("nonAI")]["eg"].mean()
        pairwise_summary = {
            "mean_eg_ai": float(mean_ai) if pd.notna(mean_ai) else None,
            "mean_eg_nonai": float(mean_non) if pd.notna(mean_non) else None,
            "ai_minus_nonai": float(mean_ai - mean_non) if pd.notna(mean_ai) and pd.notna(mean_non) else None,
            "pct_diff_vs_nonai": float(100 * (mean_ai - mean_non) / mean_non) if pd.notna(mean_non) and mean_non != 0 else None,
        }

    # Write outputs
    pd.DataFrame(ke_rows).to_csv(_paths.REPORTS_P0 / "p0_ke_baseline.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(eg_rows).to_csv(_paths.REPORTS_P0 / "p0_eg_baseline.csv", index=False, encoding="utf-8-sig")

    headline = []
    for r in ke_rows:
        headline.append({"family": "KE", **r})
    for r in eg_rows:
        headline.append({"family": "EG", **r})
    pd.DataFrame(headline).to_csv(_paths.REPORTS_P0 / "p0_baseline_table.csv", index=False, encoding="utf-8-sig")

    status = {
        "status": "completed",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "ke_variants_evaluated": [r["embedding"] for r in ke_rows],
        "eg_focal_count": int(len(eg_by_focal)),
        "eg_pairwise_summary": pairwise_summary,
        "is_source_data_replication": False,
        "approximation_note": (
            "P0 uses paper_info.pkl-derived AI labels (AIProb threshold 0.80/0.05), the existing "
            "KE pair-complete sample (5,093 pairs), and the 600-focal citing edges. "
            "Magnitudes do not match paper #26's reported 4.63% (KE) or 22% (EG)."
        ),
    }
    (_paths.REPORTS_STATUS / "10_p0_baseline_status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
    print(f"P0 baseline complete. KE rows: {len(ke_rows)}, EG focals: {len(eg_by_focal)}")
    if pairwise_summary:
        print(
            f"EG mean AI={pairwise_summary['mean_eg_ai']:.4f}, "
            f"mean nonAI={pairwise_summary['mean_eg_nonai']:.4f}, "
            f"pct_diff={pairwise_summary['pct_diff_vs_nonai']:.2f}%"
        )


if __name__ == "__main__":
    main()
