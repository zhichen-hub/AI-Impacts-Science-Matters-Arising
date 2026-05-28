from __future__ import annotations
from pathlib import Path

# ---------------------------------------------------------------------------
# Roots
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
DATA_RAW = DATA / "raw"
DATA_INTERIM = DATA / "interim"
DATA_PROCESSED = DATA / "processed"
RAW = DATA_RAW
RESULTS = ROOT / "results"


# ---------------------------------------------------------------------------
# Raw and shared inputs
# ---------------------------------------------------------------------------
PAPER_INFO = DATA_RAW / "paper_info.pkl"
VENUE_INFO = DATA_RAW / "venue_info.pkl"
METHOD_TERMS = DATA_RAW / "method_terms.csv"
SAMPLING_FRAME = DATA_INTERIM / "sampling_frame_2010_2024.pkl"


# ---------------------------------------------------------------------------
# KE branch (Pillar 2 + P0 KE row)
# 03_build_ke_sample          -> KE_PAIR_COMPLETE
# 04_build_ke_embeddings      -> KE_EMBED_DIR / ke_embeddings_*.npy
# ---------------------------------------------------------------------------
# Keep these semantic aliases so existing scripts stay readable while all
# data artifacts remain directly under raw/, interim/, or processed/.
KE_DIR = DATA_PROCESSED
KE_INTERIM_DIR = DATA_INTERIM
EMBEDDING_DIR = DATA_INTERIM
KE_EMBED_DIR = DATA_INTERIM
KE_PAIR_COMPLETE = KE_DIR / "ke_sample_pair_complete.pkl"
KE_OPENALEX_CACHE = KE_INTERIM_DIR / "ke_openalex_text_cache.pkl"

KE_EMBEDDINGS = {
    "specter2": "ke_embeddings_specter2_l2.npy",
    "scibert": "ke_embeddings_scibert_l2.npy",
    "specter2_masked": "ke_embeddings_specter2_masked_l2.npy",
    "scibert_masked": "ke_embeddings_scibert_masked_l2.npy",
}


# ---------------------------------------------------------------------------
# EG branch (Pillar 1 + P0 EG row + Pillar 3)
# 05_build_eg_focal_sample           -> EG_FOCAL_SAMPLE
# 06_retrieve_citing_works           -> EG_FOCAL_CITING_EDGES,
#                                       EG_UNIQUE_CITING_WORKS
# 07_compute_eg_per_focal            -> EG_PER_FOCAL, EG_OUTDEG_PER_CITING
# 08_build_engaged_disengaged_pairs  -> ENGAGED_DISENGAGED_PAIRS
# 09_build_citing_work_embeddings    -> CITING_EMBED_DIR / citing_embeddings_*.npy,
#                                       CITING_EMBED_INDEX
# ---------------------------------------------------------------------------
EG_DIR = DATA_PROCESSED
EG_INTERIM_DIR = DATA_INTERIM
CITING_EMBED_DIR = DATA_INTERIM

EG_FOCAL_SAMPLE = EG_DIR / "eg_focal_sample.pkl"
EG_OPENALEX_CACHE = EG_INTERIM_DIR / "openalex_cache.pkl"
EG_FOCAL_CITING_EDGES = EG_INTERIM_DIR / "eg_focal_citing_edges.pkl"
EG_UNIQUE_CITING_WORKS = EG_INTERIM_DIR / "eg_unique_citing_works.pkl"
EG_PER_FOCAL = EG_DIR / "eg_per_focal.pkl"
EG_OUTDEG_PER_CITING = EG_DIR / "eg_outdeg_per_citing.pkl"
ENGAGED_DISENGAGED_PAIRS = EG_DIR / "engaged_disengaged_pairs.pkl"
CITING_EMBED_INDEX = EG_DIR / "citing_work_embedding_index.csv"

CITING_EMBEDDINGS = {
    "specter2": "citing_embeddings_specter2_l2.npy",
    "scibert": "citing_embeddings_scibert_l2.npy",
    "specter2_masked": "citing_embeddings_specter2_masked_l2.npy",
    "scibert_masked": "citing_embeddings_scibert_masked_l2.npy",
}


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------
REPORTS_P0 = RESULTS / "p0"
REPORTS_P1 = RESULTS / "p1"
REPORTS_P2 = RESULTS / "p2"
REPORTS_P3 = RESULTS / "p3"
REPORTS_STATUS = RESULTS / "status"
REPORTS_FINAL = RESULTS / "final"


# ---------------------------------------------------------------------------
# EG sample design constants (drive 05 / 11 / 12)
# ---------------------------------------------------------------------------
SEED = 20260518
EG_TARGET_FOCALS = 5000        # balanced AI / non-AI focals
EG_YEAR_RANGE = (2015, 2020)   # paper-publication years; leaves 5+ yr citation window
EG_MIN_CITATION = 5            # minimum citing-paper count for a focal to enter analysis

# log10(n) bin edges for post-hoc stratification (n = citing-paper count per focal).
EG_LOG_N_BIN_EDGES = [0.5, 1.0, 1.5, 2.0, 2.5, 3.5]
EG_LOG_N_BIN_LABELS = ["3-10", "10-32", "32-100", "100-316", "316+"]


# ---------------------------------------------------------------------------
# Era boundaries (placeholder: replace with paper #26 definitions if needed).
# Tag: "PLACEHOLDER_ERA" - search for this token to find/update later.
# ---------------------------------------------------------------------------
ERAS_PLACEHOLDER = {
    "ML": (2010, 2014),
    "DL": (2015, 2019),
    "GAI": (2020, 2024),
}


# ---------------------------------------------------------------------------
# AI classification thresholds used throughout this analysis.
# ---------------------------------------------------------------------------
AI_PROB_HIGH = 0.80
AI_PROB_LOW = 0.05

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def ensure_dirs() -> None:
    """Create all project directories. Idempotent."""
    for d in (
        DATA,
        DATA_RAW,
        DATA_INTERIM,
        DATA_PROCESSED,
        RESULTS,
        REPORTS_P0,
        REPORTS_P1,
        REPORTS_P2,
        REPORTS_P3,
        REPORTS_STATUS,
        REPORTS_FINAL,
    ):
        d.mkdir(parents=True, exist_ok=True)


def era_for_year(year: int) -> str:
    for name, (lo, hi) in ERAS_PLACEHOLDER.items():
        if lo <= year <= hi:
            return name
    return "OTHER"