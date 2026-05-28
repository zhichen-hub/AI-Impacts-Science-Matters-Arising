"""Compose results/final/matters_arising_results.md skeleton.

Purpose : concatenate per-pillar CSVs into a single Markdown file with
          embedded tables. The narrative is hand-written; this script only
          assembles the numerical scaffolding.
Inputs  : results/p0/*.csv, results/p1/*.csv, results/p2/*.csv, results/p3/*.csv
Outputs : results/final/matters_arising_results.md
          results/status/15_compile_final_report_status.json
"""

from __future__ import annotations

import importlib.util
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

_HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("_paths", _HERE / "00_paths.py")
_paths = importlib.util.module_from_spec(spec)
sys.modules["_paths"] = _paths
spec.loader.exec_module(_paths)


def csv_to_md(path: Path, title: str, max_rows: int = 50) -> str:
    if not path.exists():
        return f"### {title}\n\n_(not yet generated: `{path.name}`)_\n"
    df = pd.read_csv(path)
    if len(df) > max_rows:
        df_show = df.head(max_rows)
        truncated = f"\n\n_(showing first {max_rows} of {len(df)} rows)_"
    else:
        df_show = df
        truncated = ""
    return f"### {title}\n\n{df_show.to_markdown(index=False)}{truncated}\n"


def main() -> None:
    _paths.ensure_dirs()

    chunks = [f"# Matters-Arising Results\n\nGenerated: {datetime.now(timezone.utc).isoformat()}\n"]

    chunks.append("## P0 - In-sample baseline (approximation, not Source Data replication)\n")
    chunks.append(csv_to_md(_paths.REPORTS_P0 / "p0_baseline_table.csv", "P0 baseline (max-radius KE and Eq.11 EG)"))

    chunks.append("## Pillar 1 - Engagement: normalization-artifact test (SPINE)\n")
    chunks.append(csv_to_md(_paths.REPORTS_P1 / "p1_headline_table.csv", "P1 headline: raw / n-matched / GLM-adjusted / IPTW"))
    chunks.append(csv_to_md(_paths.REPORTS_P1 / "p1_stratified.csv", "P1 stratified (log-n bin x era)"))
    chunks.append(csv_to_md(_paths.REPORTS_P1 / "p1_logit_main.csv", "P1 binomial logit (cluster-robust SE)"))
    chunks.append(csv_to_md(_paths.REPORTS_P1 / "p1_logit_era.csv", "P1 binomial logit, era splits"))
    chunks.append(csv_to_md(_paths.REPORTS_P1 / "p1_incident_degree.csv", "P1 alternative engagement (incident degree, linear-in-n)"))
    chunks.append(csv_to_md(_paths.REPORTS_P1 / "p1_glm_sensitivity.csv", "P1 sensitivity: quasi-binomial + focal-level fractional logit"))

    chunks.append("## Pillar 2 - Knowledge Extent: robust dispersion\n")
    chunks.append(csv_to_md(_paths.REPORTS_P2 / "p2_dispersion.csv", "P2 dispersion metrics"))
    chunks.append(csv_to_md(_paths.REPORTS_P2 / "p2_diameter.csv", "P2 true diameter (vs max-radius mislabel)"))
    chunks.append(csv_to_md(_paths.REPORTS_P2 / "p2_trim_topk_sensitivity.csv", "P2 trim-top-k max-radius sensitivity"))
    chunks.append(csv_to_md(_paths.REPORTS_P2 / "p2_model_compare.csv", "P2 SPECTER2 vs SciBERT comparison"))
    chunks.append(csv_to_md(_paths.REPORTS_P2 / "p2_model_compare_pivot.csv", "P2 pivot: pct_diff by (model, masked, metric)"))
    chunks.append(csv_to_md(_paths.REPORTS_P2 / "p2_dispersion_ci.csv", "P2 matched-pair bootstrap 95% CIs for dispersion metrics"))

    chunks.append("## Pillar 3 - Min distance: equal-n bootstrap\n")
    chunks.append(csv_to_md(_paths.REPORTS_P3 / "p3_equal_n_bootstrap.csv", "P3 equal-n bootstrap (paired Wilcoxon)"))
    chunks.append(csv_to_md(_paths.REPORTS_P3 / "p3_min_curve.csv", "P3 min-distance vs sample-size curve"))

    chunks.append("## Caveats\n")
    chunks.append(
        "- P0 is an approximation: uses paper_info.pkl-derived AIProb labels and the existing "
        "5,093 KE pair-complete sample under `data/processed/` plus the "
        "600-focal citing edges under `data/interim/`. Magnitudes will not "
        "match the original paper's 4.63% (KE) or 22% (EG).\n"
        "- Embedding arrays (KE x 4, citing x 4) are stored directly under `data/interim/`; "
        "the build scripts regenerate them only when model inference is explicitly requested.\n"
        "- Era boundaries in `00_paths.py` are PLACEHOLDER (ML 2010-14 / DL 2015-19 / GAI 2020-24); "
        "swap when paper #26's exact era definition is available.\n"
    )

    out_path = _paths.REPORTS_FINAL / "matters_arising_results.md"
    out_path.write_text("\n".join(chunks), encoding="utf-8")
    (_paths.REPORTS_STATUS / "15_compile_final_report_status.json").write_text(
        f'{{\n  "status": "completed",\n  "created_at": "{datetime.now(timezone.utc).isoformat()}",\n  "output": "{out_path.name}"\n}}\n',
        encoding="utf-8",
    )
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
