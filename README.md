# AI-Impacts-Science-Matters-Arising

Reproducibility repository for a re-analysis of

> Xu, F. *et al.* "Artificial intelligence tools expand scientists' impact but contract science's focus." *Nature* (2025). doi: [10.1038/s41586-025-09922-y](https://doi.org/10.1038/s41586-025-09922-y).

Author: **Zhichen Guo** · The Chinese University of Hong Kong (Shenzhen) · `guozhichen@cuhk.edu.cn`

The re-analysis covers three of the original paper's quantitative claims:

1. **Engagement (EG).** EG = k / C(n, 2) decays mechanically as 1/n; a focal-level Binomial GLM with n in the link function and venue/year fixed effects attenuates the raw -39.5% AI-vs-non-AI gap to OR = 0.895 (95% CI 0.74-1.08, p = 0.25).
2. **Knowledge extent (KE).** The "diameter" in the original paper is in fact a maximum radius; the true geometric diameter widens the SPECTER2 gap to -8.7%, but the same metric on SciBERT (text-only) attenuates to -1.9%.
3. **Minimum distance.** The original 76.51% "closest disengaged closer than closest engaged" comparison is dominated by a ~75x pool-size asymmetry; under a focal-level equal-n bootstrap (B = 500) the direction inverts (paired Wilcoxon p ~ 1e-84).

---

## Repository layout

```
.
|-- scripts/                 # complete analysis pipeline (00 -> 16)
|-- data/
|   |-- raw/method_terms.csv # method-term lexicon (in repo)
|   |-- raw/                 # paper_info.pkl, venue_info.pkl -> authors' Zenodo
|   |-- interim/             # generated, our Zenodo deposit
|   |-- processed/           # small CSVs in repo; large pkls -> our Zenodo
|   `-- README.md            # data manifest + Zenodo DOIs
|-- results/
|   |-- p0/ p1/ p2/ p3/      # per-pillar tables (CSV / JSON)
|   |-- status/              # housekeeping JSON written by each script
|   `-- figures/             # Figure 1, Figure 2 (PNG)
|-- requirements.txt
|-- .gitignore
`-- README.md
```

---

## Quick start

```bash
# 1. clone
git clone https://github.com/zhichen-hub/AI-Impacts-Science-Matters-Arising.git
cd AI-Impacts-Science-Matters-Arising

# 2. install deps (Python 3.10+)
python -m venv .venv && source .venv/bin/activate   # or activate.bat on Windows
pip install -r requirements.txt

# 3. fetch data
#    (a) authors' dataset:
#        download paper_info.pkl and venue_info.pkl from
#        https://doi.org/10.5281/zenodo.15779090 -> data/raw/
#    (b) this re-analysis's intermediates (sampling frame, embeddings, edge caches):
#        download from https://doi.org/10.5281/zenodo.20408362
#        (see data/README.md for the file manifest)

# 4. validate inputs
python scripts/01_validate_inputs.py

# 5. run the analysis pipeline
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

For the full pipeline execution order including the costly OpenAlex retrieval and embedding-inference steps, see [`scripts/README.md`](scripts/README.md).

---

## Reproducing headline numbers without re-running the heavy pipeline

The pre-computed result tables under [`results/`](results/) (all small CSV / JSON) reproduce every number reported in the re-analysis:

| Claim | Result file |
|---|---|
| Pillar 1 raw / matched / IPTW / GLM ladder | `results/p1/p1_glm_venue_sensitivity.csv`, `p1_iptw_balance.csv`, `p1_nnmatch_balance.csv` |
| Pillar 1 quasi-binomial diagnostic | `results/p1/p1_glm_venue_quasi.csv` |
| Pillar 1 fractional logit / OLS-on-logit | `results/p1/p1_glm_sensitivity.csv` |
| Pillar 2 KE dispersion + true diameter + trim-top-k | `results/p2/p2_dispersion.csv`, `p2_diameter.csv`, `p2_trim_topk_sensitivity.csv` |
| Pillar 3 equal-n bootstrap | `results/p3/p3_equal_n_bootstrap.csv`, `p3_memo_numbers.json` |
| Pillar 3 min-vs-n decay curve | `results/p3/p3_min_curve.csv` |
| Figures 1 and 2 | `results/figures/` |


---

## Data availability

- **Raw inputs** (`paper_info.pkl`, `venue_info.pkl`): authors' published dataset, doi: [10.5281/zenodo.15779090](https://doi.org/10.5281/zenodo.15779090).
- **Generated intermediates** (sampling frame, embedding arrays, citing-work edge caches): doi: [10.5281/zenodo.20408362](https://doi.org/10.5281/zenodo.20408362).
- All OpenAlex enrichment uses snapshots dated **April 2026**.

See [`data/README.md`](data/README.md) for the per-file manifest and reproducibility tiers.
