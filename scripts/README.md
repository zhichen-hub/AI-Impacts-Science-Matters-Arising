# scripts/ Pipeline

This directory contains the complete analysis pipeline. Raw inputs live under
`data/raw/`, generated intermediate files under `data/interim/`, analysis-ready
datasets under `data/processed/`, and tables/figures/status files under
`results/`.

## Execution Order

```
00_paths.py                          # shared paths, constants, directory setup
01_validate_inputs.py                # read-only inventory of required artifacts

02_build_sampling_frame.py           # data/raw PKLs -> data/interim sampling frame

# KE chain (feeds P0 KE row + P2)
03_build_ke_sample.py                # sampling frame + OpenAlex cache -> KE sample
04_build_ke_embeddings.py            # KE text sample -> KE embedding arrays (L2)

# EG chain (feeds P0 EG row + P1 + P3); single canonical sample, no citation-band filter
05_build_eg_focal_sample.py          # ~5,000 stratified EG focal papers
06_retrieve_citing_works.py          # focal papers -> citing-work edge cache
07_compute_eg_per_focal.py           # per-focal n, k, EG, per-citing incident degree
08_build_engaged_disengaged_pairs.py # citing edges -> engaged/disengaged pairs (P3)
09_build_citing_work_embeddings.py   # citing works -> citing embedding arrays/index

# Analyses
10_p0_baseline.py                    # P0 baseline (KE row from 04, EG row from 07)
11_p1_diagnostics.py                 # stratified comparison + linear-in-n incident degree
12_p1_glm_headline.py                # binomial GLM + raw/matched/GLM/IPTW ladder
13_p2_ke_dispersion.py               # dispersion metrics, true diameter, SPECTER2 vs SciBERT
14_p3_min_distance.py                # equal-n bootstrap, min-vs-n curve, memo JSON

# Composition
15_compile_final_report.py           # results/final/matters_arising_report.md
16_generate_figures.py               # display figures under results/final/figures
```

## Costly Steps

OpenAlex retrieval and transformer embedding inference are intentionally
separated from downstream analysis. Existing caches and embedding arrays are
reused by default.

- `03_build_ke_sample.py`, `05_build_eg_focal_sample.py`, and
  `06_retrieve_citing_works.py` only call OpenAlex when the relevant fetch
  flag is supplied.
- `04_build_ke_embeddings.py` and `09_build_citing_work_embeddings.py` only run
  transformer models when `--run-models` is supplied. Without it, they
  regenerate L2-normalized companions from existing raw arrays.
- `data/raw/method_terms.csv` supplies the masking lexicon used by the masked
  embedding variants.

## Data Inputs

| Path | Purpose |
|---|---|
| `data/raw/paper_info.pkl` | original paper metadata |
| `data/raw/venue_info.pkl` | original venue metadata |
| `data/raw/method_terms.csv` | static method-term lexicon for masked embeddings |
| `data/interim/sampling_frame_2010_2024.pkl` | generated sampling frame |
| `data/processed/ke_sample_pair_complete.pkl` | generated KE analysis sample |
| `data/interim/ke_embeddings_*_l2.npy` | KE embedding inputs (4 variants) |
| `data/processed/eg_focal_sample.pkl` | canonical EG focal sample |
| `data/interim/eg_focal_citing_edges.pkl` | EG citing-edge cache |
| `data/interim/eg_unique_citing_works.pkl` | unique citing-work metadata |
| `data/processed/eg_per_focal.pkl` | per-focal n, k, EG (Eq. 11) |
| `data/processed/eg_outdeg_per_citing.pkl` | per-citing in-family incident degree (filename kept as legacy; column is `incident_deg_in_family`, satisfying 2k = Σd) |
| `data/processed/engaged_disengaged_pairs.pkl` | P3 pair sample |
| `data/processed/citing_work_embedding_index.csv` | citing embedding row map |
| `data/interim/citing_embeddings_*_l2.npy` | citing-work embedding inputs (4 variants) |

## Smoke Test

```
python scripts/01_validate_inputs.py
python scripts/02_build_sampling_frame.py --dry-run
python scripts/03_build_ke_sample.py --dry-run
python scripts/04_build_ke_embeddings.py --dry-run
python scripts/06_retrieve_citing_works.py --dry-run
```

Each analysis script writes a `results/status/{n}_{name}_status.json`
housekeeping file at completion so progress can be inspected without rerunning
the pipeline.

## Method Notes

- The EG focal sample (built by `05`) deliberately does not apply the
  citation 30-150 filter or within-pair citation-ratio cap. Preserving
  variation in citing-paper count is necessary for testing the normalization
  artifact in Pillar 1.
- KE and EG samples are independent by design: KE (03/04) feeds P0 KE row
  and P2; EG (05-09) feeds P0 EG row, P1, and P3.
- Era boundaries are centralized in `00_paths.py` under `ERAS_PLACEHOLDER`.
  Replace them there if the target paper's exact era definitions are required.
