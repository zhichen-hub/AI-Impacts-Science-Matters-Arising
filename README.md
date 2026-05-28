# AI-Impacts-Science-Matters-Arising

Reproducibility repository for a **Matters Arising** submission to *Nature* concerning

> Xu, F. *et al.* "Artificial intelligence tools expand scientists' impact but contract science's focus." *Nature* (2025). doi: [10.1038/s41586-025-09922-y](https://doi.org/10.1038/s41586-025-09922-y).

Author: **Zhichen Guo** · The Chinese University of Hong Kong · `guozhichen@cuhk.edu.cn`
Date: 2026-05-27

The Matters Arising re-analyses three quantitative claims of the original paper on a post-2010 OpenAlex-derived subset:

1. **Engagement (EG).** EG = k / C(n, 2) decays mechanically as 1/n; a focal-level Binomial GLM with n in the link function and venue/year fixed effects attenuates the raw -39.5% AI-vs-non-AI gap to OR = 0.895 (95% CI 0.74-1.08, p = 0.25).
2. **Knowledge extent (KE).** The "diameter" in the original paper is in fact a maximum radius; the true geometric diameter widens the SPECTER2 gap to -8.7%, but the same metric on SciBERT (text-only) attenuates to -1.9%.
3. **Minimum distance.** The original 76.51% "closest disengaged closer than closest engaged" comparison is dominated by a ~75x pool-size asymmetry; under a focal-level equal-n bootstrap (B = 500) the direction **inverts** (paired Wilcoxon p ~ 1e-84).

The full manuscript and bilingual companion report are under [`results/final/`](results/final/).

---

## Repository layout

```
.
|-- scripts/                       # complete analysis pipeline (00 -> 16)
|   |-- 00_paths.py                # shared paths, constants, RNG seeds, era boundaries
|   |-- 01_validate_inputs.py
|   |-- 02_build_sampling_frame.py
|   |-- 03_build_ke_sample.py / 04_build_ke_embeddings.py            # KE chain (P0 + P2)
|   |-- 05_build_eg_focal_sample.py / 06_retrieve_citing_works.py
|   |-- 07_compute_eg_per_focal.py / 08_build_engaged_disengaged_pairs.py
|   |-- 09_build_citing_work_embeddings.py
|   |-- 10_p0_baseline.py           # P0
|   |-- 11_p1_diagnostics.py / 12_p1_glm_headline.py / 12b/c/d        # P1
|   |-- 13_p2_ke_dispersion.py      # P2
|   |-- 14_p3_min_distance.py       # P3
|   |-- 15_compile_final_report.py / 16_generate_figures.py
|   `-- README.md                  # execution order, costly steps, method notes
|
|-- data/
|   |-- raw/method_terms.csv       # method-term lexicon (included)
|   |-- raw/paper_info.pkl         # authors' dataset, doi:10.5281/zenodo.15779090 (NOT in repo)
|   |-- raw/venue_info.pkl         # authors' dataset, same DOI (NOT in repo)
|   |-- interim/                   # generated, NOT in repo (our Zenodo deposit)
|   |-- processed/                 # generated, small CSVs only in repo
|   `-- README.md                  # full data manifest + how to obtain large files
|
|-- results/
|   |-- p0/ p1/ p2/ p3/            # per-pillar tables (CSV / JSON)
|   |-- status/                    # housekeeping JSON written by each script
|   |-- final/matters_arising_report.md            # main manuscript (also Manuscript.docx)
|   |-- final/part1_framework_results_bilingual.html # companion report (full Table 6)
|   `-- final/figures/             # Figure 1, Figure 2 (PNG)
|
|-- Manuscript.docx                # Nature submission file
|-- Email.docx                     # Author-correspondence file (Part 3 of report)
|-- requirements.txt
|-- CITATION.cff
`-- README.md
```

---

## Quick start

```bash
# 1. clone
git clone https://github.com/zhichen-hub/AI-Impacts-Science-Matters-Arising.git
cd AI-Impacts-Science-Matters-Arising

# 2. install deps (Python 3.10+)
python -m venv .venv && source .venv/bin/activate    # or activate.bat on Windows
pip install -r requirements.txt

# 3. fetch data:
#    (a) authors' dataset: download paper_info.pkl and venue_info.pkl from
#        https://doi.org/10.5281/zenodo.15779090 -> data/raw/
#    (b) our generated intermediates (sampling frame, embedding arrays,
#        edge caches): download from our Zenodo deposit <ZENODO_DOI>
#        (see data/README.md for the file manifest)

# 4. validate inputs
python scripts/01_validate_inputs.py

# 5. run the analysis pipeline (small CSVs in results/ are already committed; re-running overwrites them)
python scripts/10_p0_baseline.py
python scripts/11_p1_diagnostics.py
python scripts/12_p1_glm_headline.py
python scripts/12b_p1_glm_sensitivity.py
python scripts/12c_p1_glm_venue_sensitivity.py
python scripts/12d_p1_iptw_balance.py
python scripts/13_p2_ke_dispersion.py
python scripts/14_p3_min_distance.py
python scripts/16_generate_figures.py
```

For full pipeline execution order including the costly OpenAlex retrieval and embedding-inference steps, see [`scripts/README.md`](scripts/README.md).

---

## Reproducing headline numbers without re-running the heavy pipeline

The pre-computed result tables under [`results/`](results/) (all small CSV / JSON) reproduce every number in the manuscript:

| Manuscript claim | Result file |
|---|---|
| Pillar 1 raw / matched / IPTW / GLM ladder | `results/p1/p1_glm_venue_sensitivity.csv`, `p1_iptw_balance.csv`, `p1_nnmatch_balance.csv` |
| Pillar 1 quasi-binomial diagnostic | `results/p1/p1_glm_venue_quasi.csv` |
| Pillar 1 fractional logit / OLS-on-logit | `results/p1/p1_glm_sensitivity.csv` |
| Pillar 2 KE max-radius, true diameter, p95, median, trim-top-k | `results/p2/p2_dispersion.csv`, `p2_diameter.csv`, `p2_trim_topk_sensitivity.csv` |
| Pillar 3 equal-n bootstrap | `results/p3/p3_equal_n_bootstrap.csv`, `p3_memo_numbers.json` |
| Pillar 3 min-vs-n decay curve | `results/p3/p3_min_curve.csv` |
| Figures 1 and 2 | `results/final/figures/` |

---

## Method highlights

- **Identity check.** Per-focal `2k = sum_i d_i` (in-family incident degree) holds exactly on the analysis sample (612,348 = 612,348).
- **RNG.** All seeds fixed centrally in `scripts/00_paths.py` (`SEED = 20260101`); pipeline is bit-reproducible given identical OpenAlex snapshots.
- **Embeddings.** All four variants (SPECTER2 / SciBERT, plain / method-masked) are L2-normalised; the true diameter is computed via d^2 = 2 - 2 cos(theta) in a single chunked pass.
- **GLM specification.** `logit(p_f) = alpha + beta * AI_f + bs(log10 n_f, df = 5) + venue_FE + year_FE`, fit on `C(n, 2)` Binomial trials with cluster-robust SE clustered on focal.
- **Wilcoxon test (Pillar 3).** `scipy.stats.wilcoxon(..., zero_method='wilcox')` pinned explicitly in `scripts/14_p3_min_distance.py` for reproducibility.

---

## Data availability

This re-analysis uses the **authors' own published dataset** as input:

> Xu, F. *et al.* AI in natural science research across 41.3 million papers. *Zenodo* (2024). doi: [10.5281/zenodo.15779090](https://doi.org/10.5281/zenodo.15779090).

Code lives in this GitHub repository. Generated intermediates (sampling frame, embedding arrays, citing-work edge caches) are archived on a separate **Zenodo** deposit with its own DOI (see [`data/README.md`](data/README.md) for the manifest and reproducibility tiers). All OpenAlex enrichment uses snapshots dated **April 2026**.

## Citation

If you use this code, please cite via [`CITATION.cff`](CITATION.cff) or as:

> Guo, Z. *AI-Impacts-Science-Matters-Arising* (2026). GitHub: https://github.com/zhichen-hub/AI-Impacts-Science-Matters-Arising

## License

MIT (see `LICENSE` once added).

## Disclaimer

This repository contains an independent re-analysis intended to motivate a Matters Arising submission to *Nature*. It is **not** affiliated with the authors of the original paper. The original paper's PDF and *Nature*'s Matters Arising submission guidelines are **not** redistributed in this repository.
