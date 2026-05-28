"""Generate display figures for the Matters Arising manuscript.

Purpose : produce the two manuscript figures from the per-pillar CSVs.
Inputs  : results/p1/p1_headline_table.csv, p1_incident_degree.csv, p1_logit_main.csv
          results/p2/p2_dispersion.csv, p2_diameter.csv, p2_trim_topk_sensitivity.csv
          results/p3/p3_min_curve.csv, p3_equal_n_bootstrap.csv
Outputs : results/final/figures/fig1_engagement_ladder.png (300 dpi)
          results/final/figures/fig2_ke_min_robust.png (300 dpi)
          results/final/figures/figures_manifest.json
          results/status/16_generate_figures_status.json
"""

from __future__ import annotations

import importlib.util
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("_paths", _HERE / "00_paths.py")
_paths = importlib.util.module_from_spec(spec)
sys.modules["_paths"] = _paths
spec.loader.exec_module(_paths)

P1 = _paths.REPORTS_P1
P2 = _paths.REPORTS_P2
P3 = _paths.REPORTS_P3
OUT = _paths.REPORTS_FINAL / "figures"
STATUS = _paths.REPORTS_STATUS
OUT.mkdir(parents=True, exist_ok=True)
STATUS.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 8,
    "axes.titlesize": 8,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.8,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
})

EMBEDDING_ORDER = ["specter2", "specter2_masked", "scibert", "scibert_masked"]
EMBEDDING_LABELS = {
    "specter2": "SPECTER2",
    "specter2_masked": "SPECTER2 masked",
    "scibert": "SciBERT",
    "scibert_masked": "SciBERT masked",
}
EMBEDDING_STYLES = {
    # Okabe-Ito inspired colors with hatching on masked variants for grayscale use.
    "specter2": {"color": "#0072B2", "marker": "o", "linestyle": "-", "hatch": ""},
    "specter2_masked": {"color": "#56B4E9", "marker": "^", "linestyle": "--", "hatch": "///"},
    "scibert": {"color": "#D55E00", "marker": "s", "linestyle": "-", "hatch": ""},
    "scibert_masked": {"color": "#CC79A7", "marker": "D", "linestyle": "--", "hatch": "///"},
}


def panel_title(ax: plt.Axes, letter: str, title: str) -> None:
    ax.set_title(f"{letter}  {title}", loc="left", fontweight="bold", pad=5)


def fig1_engagement() -> None:
    """Pillar 1: AI-vs-nonAI engagement gap across adjustment strategies."""
    headline = pd.read_csv(P1 / "p1_headline_table.csv").iloc[0]
    out_df = pd.read_csv(P1 / "p1_incident_degree.csv")
    venue_sens = pd.read_csv(P1 / "p1_glm_venue_sensitivity.csv")
    m4_row = venue_sens[(venue_sens["model"] == "M4_venue_key") & (venue_sens["param"] == "ai")].iloc[0]

    fig, (axL, axR) = plt.subplots(
        1,
        2,
        figsize=(7.4, 3.15),
        gridspec_kw={"width_ratios": [1.08, 1.0], "wspace": 0.62},
    )

    # Left: effect-size ladder (percentage gap)
    labels = ["Raw EG", "NN matched", "IPTW", "GLM M4", "Incident degree"]
    raw_pct = float(headline["raw_pct_diff_vs_non"])
    matched_pct = float(headline["matched_pct_diff_vs_non"])
    iptw_pct = float(headline["iptw_pct_diff_vs_non"])
    glm_or = float(m4_row["or_estimate"])
    glm_pct = (glm_or - 1.0) * 100.0
    glm_lo = (float(m4_row["or_ci_low"]) - 1.0) * 100.0
    glm_hi = (float(m4_row["or_ci_high"]) - 1.0) * 100.0
    out_sub = out_df[(out_df["scope"] == "RAW_ALL") & (out_df["metric"] == "mean_incident_deg")]
    out_pct = float(out_sub["pct_diff_vs_nonai"].iloc[0])

    values = [raw_pct, matched_pct, iptw_pct, glm_pct, out_pct]
    errs_low = [0, 0, 0, glm_pct - glm_lo, 0]
    errs_high = [0, 0, 0, glm_hi - glm_pct, 0]
    colors = ["#b03060", "#d97a4a", "#e0a020", "#2a7fb0", "#3aa14a"]

    y = np.arange(len(labels))[::-1]
    axL.barh(y, values, color=colors, alpha=0.88, height=0.56, edgecolor="none")
    axL.errorbar(
        [glm_pct], [y[3]],
        xerr=[[errs_low[3]], [errs_high[3]]],
        fmt="none", ecolor="black", capsize=2.5, lw=0.9,
    )
    axL.axvline(0, color="black", lw=0.8)
    axL.set_yticks(y)
    axL.set_yticklabels(labels)
    axL.set_xlabel("AI - non-AI engagement gap (%)")
    panel_title(axL, "a", "Engagement gap")
    for yi, v in zip(y, values):
        axL.text(-47.0, yi, f"{v:+.1f}%", va="center", ha="left", fontsize=7.5)
    axL.set_xlim(min(values) - 8, 14)

    # Right: forest plot of GLM AI coef across the full model cascade
    logit = pd.read_csv(P1 / "p1_logit_main.csv")
    ai_rows = logit[logit["param"] == "ai"].copy()
    ai_rows = ai_rows[ai_rows["model"].isin(["M1_raw_ai_only", "M2_ai_plus_logn_spline"])].copy()
    ai_rows["or"] = np.exp(ai_rows["estimate"])
    ai_rows["or_lo"] = np.exp(ai_rows["ci_low"])
    ai_rows["or_hi"] = np.exp(ai_rows["ci_high"])
    ai_rows["label"] = ai_rows["model"].map({
        "M1_raw_ai_only": "M1 raw (AI only)",
        "M2_ai_plus_logn_spline": "M2 + bs(log n)",
    })

    vs_rows = venue_sens[venue_sens["param"] == "ai"].copy()
    vs_rows = vs_rows.rename(columns={
        "or_estimate": "or", "or_ci_low": "or_lo", "or_ci_high": "or_hi", "p_value": "p_value",
    })
    vs_rows["label"] = vs_rows["model"].map({
        "M3_stratum": "M3 venue-stratum FE",
        "M4_venue_key": "M4 venue-key FE (headline)",
        "M4b_venue_strict": "M4b venues strict",
    })
    ai_rows = pd.concat([
        ai_rows[["model", "or", "or_lo", "or_hi", "p_value", "label"]],
        vs_rows[["model", "or", "or_lo", "or_hi", "p_value", "label"]],
    ], ignore_index=True)
    order = ["M1_raw_ai_only", "M2_ai_plus_logn_spline", "M3_stratum", "M4_venue_key", "M4b_venue_strict"]
    ai_rows["__o"] = ai_rows["model"].map({m: i for i, m in enumerate(order)})
    ai_rows = ai_rows.sort_values("__o").reset_index(drop=True).drop(columns="__o")

    yy = np.arange(len(ai_rows))[::-1]
    # Highlight the headline M4 row
    is_head = (ai_rows["model"] == "M4_venue_key").to_numpy()
    head_color = "#b03060"
    base_color = "#2a7fb0"
    point_colors = [head_color if h else base_color for h in is_head]
    for orv, yi, lo, hi, col in zip(ai_rows["or"], yy, ai_rows["or_lo"], ai_rows["or_hi"], point_colors):
        axR.errorbar(
            [orv], [yi],
            xerr=[[orv - lo], [hi - orv]],
            fmt="o", color=col, ecolor=col, capsize=2.5, lw=1.0, markersize=4.5,
        )
    axR.axvline(1.0, color="black", lw=0.8, ls="--")
    axR.set_yticks(yy)
    axR.set_yticklabels(ai_rows["label"])
    axR.set_xscale("log")
    axR.set_xlabel("AI odds ratio (engagement)")
    panel_title(axR, "b", "AI coefficient")
    for yi, orv, lo, hi in zip(yy, ai_rows["or"], ai_rows["or_lo"], ai_rows["or_hi"]):
        axR.text(1.45, yi, f"{orv:.2f} [{lo:.2f}, {hi:.2f}]", va="center", ha="left", fontsize=7)
    axR.text(1.45, len(ai_rows) - 0.35, "OR [95% CI]", ha="left", va="bottom", fontsize=7)
    axR.set_xlim(0.2, 2.05)
    axR.set_ylim(-0.7, len(ai_rows) - 0.3)
    from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator
    axR.xaxis.set_major_locator(FixedLocator([0.25, 0.5, 1.0, 2.0]))
    axR.xaxis.set_major_formatter(FixedFormatter(["0.25", "0.5", "1.0", "2.0"]))
    axR.xaxis.set_minor_locator(NullLocator())

    fig.subplots_adjust(left=0.17, right=0.98, top=0.9, bottom=0.18, wspace=0.62)
    fig.savefig(OUT / "fig1_engagement_ladder.png")
    plt.close(fig)


def fig2_ke_and_min() -> None:
    """Pillar 2 (left + middle) and Pillar 3 (right)."""
    disp = pd.read_csv(P2 / "p2_dispersion.csv")
    diam = pd.read_csv(P2 / "p2_diameter.csv")
    eqn = pd.read_csv(P3 / "p3_equal_n_bootstrap.csv")
    curve = pd.read_csv(P3 / "p3_min_curve.csv")

    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.35))
    axA, axB, axC = axes

    # A: KE dispersion metrics × 4 embeddings, % diff AI − nonAI
    metrics = [
        ("pct_diff_max_radius", "max_radius\n(paper label)"),
        ("pct_diff_p95_radius", "p95 radius"),
        ("pct_diff_median_pairwise", "median\npairwise"),
    ]
    # Add true diameter from p2_diameter.csv
    available_embeddings = set(disp["embedding"])
    embeddings = [emb for emb in EMBEDDING_ORDER if emb in available_embeddings]
    width = 0.17
    x = np.arange(len(metrics) + 1)  # +1 slot for true diameter
    for i, emb in enumerate(embeddings):
        vals = []
        for col, _ in metrics:
            vals.append(float(disp.loc[disp["embedding"] == emb, col].iloc[0]))
        # append true diameter
        d_row = diam[diam["embedding"] == emb]
        if not d_row.empty:
            vals.append(float(d_row["diameter_pct_diff_vs_non"].iloc[0]))
        else:
            vals.append(np.nan)
        style = EMBEDDING_STYLES[emb]
        axA.bar(
            x + (i - (len(embeddings) - 1) / 2) * width,
            vals,
            width=width,
            label=EMBEDDING_LABELS[emb],
            color=style["color"],
            edgecolor="#222222",
            linewidth=0.45,
            hatch=style["hatch"],
        )
    axA.axhline(0, color="black", lw=0.8)
    axA.set_xticks(x)
    axA.set_xticklabels([m[1] for m in metrics] + ["true diameter\n(geometric)"])
    axA.set_ylabel("AI - non-AI (% of non-AI)")
    panel_title(axA, "a", "Dispersion metrics")
    axA.legend(loc="lower left", frameon=False, ncols=1, handlelength=1.8)
    axA.set_ylim(-12, 2)

    # B: trim-top-k sensitivity for max_radius, SPECTER2 vs SciBERT
    trim = pd.read_csv(P2 / "p2_trim_topk_sensitivity.csv")
    for emb in embeddings:
        style = EMBEDDING_STYLES[emb]
        sub = trim[trim["embedding"] == emb].sort_values("trim_k")
        axB.plot(
            sub["trim_k"],
            sub["pct_diff_vs_non"],
            color=style["color"],
            marker=style["marker"],
            ls=style["linestyle"],
            lw=1.5,
            label=EMBEDDING_LABELS[emb],
            markeredgecolor="#222222",
            markeredgewidth=0.35,
            alpha=0.95,
        )
    axB.axhline(0, color="black", lw=0.8)
    axB.set_xlabel("Trimmed outlier count (k)")
    axB.set_ylabel("AI - non-AI max-radius (% of non-AI)")
    panel_title(axB, "b", "Outlier trim sensitivity")
    axB.set_xticks([0, 1, 3, 5])
    axB.set_xlim(-0.25, 6.25)
    label_offsets = {
        "specter2": 0.02,
        "specter2_masked": -0.10,
        "scibert": 0.08,
        "scibert_masked": -0.06,
    }
    for emb in embeddings:
        style = EMBEDDING_STYLES[emb]
        sub = trim[trim["embedding"] == emb].sort_values("trim_k")
        end = sub.iloc[-1]
        axB.text(
            float(end["trim_k"]) + 0.12,
            float(end["pct_diff_vs_non"]) + label_offsets.get(emb, 0.0),
            EMBEDDING_LABELS[emb],
            color=style["color"],
            va="center",
            ha="left",
            fontsize=7,
        )

    # C: min-vs-n curve (SPECTER2) + equal-n bootstrap annotation
    sp = curve[curve["embedding"] == "specter2"].copy()
    # disengaged decay (combine both roles by mean)
    for role, color, marker in [("AI", "#0072B2", "o"), ("nonAI", "#D55E00", "s")]:
        dis = sp[(sp["focal_role"] == role) & (sp["pair_type"] == "disengaged")].sort_values("n_subsample")
        eng = sp[(sp["focal_role"] == role) & (sp["pair_type"] == "engaged")].sort_values("n_subsample")
        axC.plot(
            dis["n_subsample"],
            dis["mean_min"],
            color=color,
            marker=marker,
            lw=1.5,
            markeredgecolor="#222222",
            markeredgewidth=0.35,
            label=f"{role} disengaged",
            alpha=0.95,
        )
        if not eng.empty:
            axC.scatter(eng["n_subsample"], eng["mean_min"], color=color, marker=marker, edgecolor="#222222", s=38, zorder=5,
                        label=f"{role} engaged (pool n)")
    axC.set_xscale("log")
    axC.set_xlabel("Subsample pool size n")
    axC.set_ylabel("mean min distance (SPECTER2)")
    panel_title(axC, "c", "Minimum distance")
    # Annotate equal-n result
    sp_ai = eqn[(eqn["embedding"] == "specter2") & (eqn["focal_role"] == "AI")].iloc[0]
    delta_min = float(sp_ai["diff_engaged_minus_equal_n_disengaged"])
    p_text = r"$P < 10^{-80}$" if float(sp_ai["wilcoxon_p"]) < 1e-80 else rf"$P = {sp_ai['wilcoxon_p']:.1e}$"
    txt = rf"Equal n: $\Delta$min = {delta_min:.3f}, {p_text}"
    axC.text(0.98, 0.88, txt, transform=axC.transAxes, fontsize=7.2, va="top", ha="right")
    axC.legend(loc="center right", bbox_to_anchor=(0.99, 0.42), frameon=False, fontsize=7)
    axC.set_ylim(bottom=-0.005)

    fig.subplots_adjust(left=0.06, right=0.985, top=0.88, bottom=0.20, wspace=0.42)
    fig.savefig(OUT / "fig2_ke_min_robust.png")
    plt.close(fig)


def main() -> None:
    fig1_engagement()
    fig2_ke_and_min()
    manifest = {
        "fig1_engagement_ladder.png": "Pillar 1: effect-size ladder + GLM forest.",
        "fig2_ke_min_robust.png": "Pillar 2 dispersion/trim + Pillar 3 min-vs-n.",
    }
    (OUT / "figures_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    status = {
        "status": "completed",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "figures": list(manifest),
    }
    (STATUS / "16_generate_figures_status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
