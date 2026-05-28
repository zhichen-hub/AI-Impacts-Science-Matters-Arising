# Data Layout

This directory holds the inputs and pipeline-generated artefacts under three
canonical subdirectories:

- `raw/` — original inputs.
- `interim/` — intermediate caches and embedding arrays.
- `processed/` — analysis-ready datasets consumed directly by `scripts/`.

Small artefacts are committed to git; large files live on Zenodo.

| Where it lives | DOI |
|---|---|
| Raw inputs (`paper_info.pkl`, `venue_info.pkl`) — authors' published dataset | [10.5281/zenodo.15779090](https://doi.org/10.5281/zenodo.15779090) |
| Generated intermediates and large processed files | [10.5281/zenodo.20408362](https://doi.org/10.5281/zenodo.20408362) |

---

## `raw/`

| File | Size | In repo | Source |
|---|---|---|---|
| `method_terms.csv` | 41 KB | yes | curated method-term lexicon used by `04_build_ke_embeddings.py` and `09_build_citing_work_embeddings.py` to construct the `*_masked` embedding variants |
| `paper_info.pkl` | 5.2 GB | no | authors' Zenodo (10.5281/zenodo.15779090) — download into `data/raw/` |
| `venue_info.pkl` | 8.4 MB | no | same authors' Zenodo — download into `data/raw/` |

## `interim/`

None of these are in the git repo; all live on the re-analysis Zenodo deposit (10.5281/zenodo.20408362).

| File | Size | Produced by |
|---|---|---|
| `sampling_frame_2010_2024.pkl` | 5.3 GB | `02_build_sampling_frame.py` |
| `openalex_cache.pkl` | 466 MB | `03_build_ke_sample.py --fetch` |
| `ke_openalex_text_cache.pkl` | 15 MB | `03_build_ke_sample.py` |
| `eg_focal_citing_edges.pkl` | 465 MB | `06_retrieve_citing_works.py` |
| `eg_unique_citing_works.pkl` | 422 MB | `06_retrieve_citing_works.py` |
| `ke_embeddings_{specter2,scibert}[_masked]_l2.npy` | 4 × 30 MB | `04_build_ke_embeddings.py --run-models` |
| `citing_embeddings_{specter2,scibert}[_masked]_l2.npy` | 4 × 563 MB | `09_build_citing_work_embeddings.py --run-models` |

All embedding arrays are L2-normalised; the true geometric diameter is computed via `d^2 = 2 - 2 cos(theta)` in a single chunked pass.

## `processed/`

| File | Size | In repo | Produced by |
|---|---|---|---|
| `eg_focal_sample.pkl` | 472 KB | yes | `05_build_eg_focal_sample.py` |
| `eg_per_focal.pkl` | 468 KB | yes | `07_compute_eg_per_focal.py` |
| `citing_work_embedding_index.csv` | 3.4 MB | yes | `09_build_citing_work_embeddings.py` |
| `ke_sample_pair_complete.pkl` | 63 MB | no (Zenodo) | `03_build_ke_sample.py` |
| `eg_outdeg_per_citing.pkl` | 9.4 MB | no (Zenodo) | `07_compute_eg_per_focal.py` |
| `engaged_disengaged_pairs.pkl` | 1.4 GB | no (Zenodo) | `08_build_engaged_disengaged_pairs.py` |

*`eg_outdeg_per_citing.pkl` stores in-family incident degree `d_i = |refs(i) ∩ (C(f) \ {i})|` satisfying `2k = sum_i d_i`; filename retained for compatibility with intermediate scripts.*

---

## Reproducibility tiers

1. **Verify headline numbers only** — read `results/*.csv` / `*.json`. No data download needed.
2. **Re-run analyses** — from the re-analysis Zenodo deposit, fetch `processed/ke_sample_pair_complete.pkl`, `processed/engaged_disengaged_pairs.pkl`, `processed/eg_outdeg_per_citing.pkl`, and `interim/*_l2.npy`. Then run scripts 10–16. ~5–10 GB.
3. **Full rebuild from sampling frame** — additionally fetch `data/raw/{paper_info,venue_info}.pkl` from the authors' Zenodo and `interim/sampling_frame_2010_2024.pkl` + OpenAlex caches from the re-analysis Zenodo. Then run scripts 02–16. ~15 GB; needs several hours of CPU and a GPU for `--run-models`.
4. **Full rebuild from OpenAlex** — fetch the two raw pkls from the authors' Zenodo, register for the OpenAlex polite pool, then run scripts 02–16 with `--fetch` and `--run-models` flags. Hours of OpenAlex API time plus GPU time.

---

## Zenodo manifest (10.5281/zenodo.20408362)

```
interim/
  sampling_frame_2010_2024.pkl                                5.3 GB
  openalex_cache.pkl                                          466 MB
  ke_openalex_text_cache.pkl                                  15 MB
  eg_focal_citing_edges.pkl                                   465 MB
  eg_unique_citing_works.pkl                                  422 MB
  ke_embeddings_{specter2,scibert}[_masked]_l2.npy            4 x 30 MB
  citing_embeddings_{specter2,scibert}[_masked]_l2.npy        4 x 563 MB
processed/
  ke_sample_pair_complete.pkl                                 63 MB
  eg_outdeg_per_citing.pkl                                    9.4 MB
  engaged_disengaged_pairs.pkl                                1.4 GB
```
