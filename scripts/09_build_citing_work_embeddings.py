"""Build citing/follow-on work embedding files and L2-normalized companions.

Purpose : produce four citing-work embedding variants (SPECTER2 / SciBERT,
          raw and method-term-masked), L2-normalized, plus a row-index CSV
          mapping citing_work_id -> row. Pillar 3 (min distance) consumes
          these arrays.
Inputs  : data/interim/eg_unique_citing_works.pkl
          data/raw/method_terms.csv            (for masked variants)
          transformer weights                  (--run-models)
Outputs : data/interim/citing_embeddings_{specter2,scibert,specter2_masked,
          scibert_masked}_l2.npy
          data/processed/citing_work_embedding_index.csv
          results/status/09_build_citing_work_embeddings_status.json
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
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

ROOT = _paths.ROOT
REPORTS = _paths.REPORTS_STATUS
EG_DIR = _paths.EG_INTERIM_DIR
EMBED_DIR = _paths.CITING_EMBED_DIR
METHOD_TERMS = _paths.METHOD_TERMS


EMBEDDING_SPECS = {
    "specter2": {
        "raw": "citing_embeddings_specter2.npy",
        "l2": "citing_embeddings_specter2_l2.npy",
    },
    "scibert": {
        "raw": "citing_embeddings_scibert.npy",
        "l2": "citing_embeddings_scibert_l2.npy",
    },
    "specter2_masked": {
        "raw": "citing_embeddings_specter2_masked.npy",
        "l2": "citing_embeddings_specter2_masked_l2.npy",
    },
    "scibert_masked": {
        "raw": "citing_embeddings_scibert_masked.npy",
        "l2": "citing_embeddings_scibert_masked_l2.npy",
    },
}


def l2_normalize(arr: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(arr, axis=1, keepdims=True)
    norm[norm == 0] = 1.0
    return arr / norm


def load_method_patterns(path: Path) -> list[re.Pattern]:
    if not path.exists():
        return []
    terms = pd.read_csv(path)
    if "include_main" in terms.columns:
        terms = terms[terms["include_main"].astype(str).str.upper().isin(["TRUE", "1", "YES"])]
    patterns: list[re.Pattern] = []
    for value in terms.get("regex_hint_python", pd.Series(dtype=str)).dropna():
        for part in str(value).split("||"):
            expr = part.strip()
            if expr:
                patterns.append(re.compile(expr))
    return patterns


def mask_method_terms(text: str, patterns: list[re.Pattern]) -> str:
    out = text
    for pattern in patterns:
        out = pattern.sub("METHOD", out)
    return out


def embed_texts(texts: list[str], backend: str) -> np.ndarray:
    import torch
    from transformers import AutoModel, AutoTokenizer

    model_name = {
        "specter2": "allenai/specter2_base",
        "scibert": "allenai/scibert_scivocab_uncased",
    }[backend]
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    model.eval()
    chunks = []
    with torch.no_grad():
        for start in range(0, len(texts), 16):
            batch = texts[start : start + 16]
            tok = tokenizer(batch, padding=True, truncation=True, max_length=512, return_tensors="pt")
            out = model(**tok)
            chunks.append(out.last_hidden_state[:, 0, :].cpu().numpy().astype(np.float32))
    return np.vstack(chunks)


def make_texts(works: pd.DataFrame) -> list[str]:
    if "citing_text_title_abstract" in works.columns:
        return works["citing_text_title_abstract"].fillna("").astype(str).tolist()
    title = works.get("citing_display_name", pd.Series("", index=works.index)).fillna("").astype(str)
    abstract = works.get("citing_abstract", pd.Series("", index=works.index)).fillna("").astype(str)
    return (title + " [SEP] " + abstract).str.lower().tolist()


def write_index_if_possible(path: Path) -> None:
    if not path.exists():
        return
    works = pd.read_pickle(path).reset_index(drop=True)
    if works.empty or "citing_work_id" not in works.columns:
        return
    _paths.ensure_dirs()
    pd.DataFrame({"embedding_row": range(len(works)), "citing_work_id": works["citing_work_id"].astype(str)}).to_csv(
        _paths.CITING_EMBED_INDEX, index=False, encoding="utf-8-sig"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--citing-works", default=str(_paths.EG_UNIQUE_CITING_WORKS))
    parser.add_argument("--method-terms", default=str(METHOD_TERMS))
    parser.add_argument("--run-models", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.dry_run:
        print(f"Would inspect/write {EMBED_DIR}")
        print(f"Would read citing works {args.citing_works} if --run-models is set")
        return
    _paths.ensure_dirs()
    citing_path = Path(args.citing_works)
    if args.run_models:
        works = pd.read_pickle(citing_path)
        texts = make_texts(works)
        patterns = load_method_patterns(Path(args.method_terms))
        masked_texts = [mask_method_terms(t, patterns) for t in texts]
        jobs = {
            "specter2": ("specter2", texts),
            "scibert": ("scibert", texts),
            "specter2_masked": ("specter2", masked_texts),
            "scibert_masked": ("scibert", masked_texts),
        }
        for name, (backend, job_texts) in jobs.items():
            out = EMBED_DIR / EMBEDDING_SPECS[name]["raw"]
            if args.overwrite or not out.exists():
                np.save(out, embed_texts(job_texts, backend))
    write_index_if_possible(citing_path)
    rows = []
    for name, spec in EMBEDDING_SPECS.items():
        raw_path = EMBED_DIR / spec["raw"]
        if not raw_path.exists():
            rows.append({"embedding": name, "status": "missing_raw"})
            continue
        l2_path = EMBED_DIR / spec["l2"]
        arr = np.load(raw_path).astype(np.float32)
        if args.overwrite or not l2_path.exists():
            np.save(l2_path, l2_normalize(arr).astype(np.float32))
        l2 = np.load(l2_path, mmap_mode="r")
        norms = np.linalg.norm(l2, axis=1)
        rows.append(
            {
                "embedding": name,
                "raw_file": str(raw_path.relative_to(ROOT)),
                "l2_file": str(l2_path.relative_to(ROOT)),
                "shape": "x".join(map(str, arr.shape)),
                "l2_norm_mean": float(norms.mean()),
                "l2_norm_min": float(norms.min()),
                "l2_norm_max": float(norms.max()),
            }
        )
    pd.DataFrame(rows).to_csv(REPORTS / "07_citing_work_embedding_manifest.csv", index=False, encoding="utf-8-sig")
    (REPORTS / "09_build_citing_work_embeddings_status.json").write_text(
        json.dumps({"status": "completed", "created_at": datetime.now(timezone.utc).isoformat(), "n_rows": len(rows)}, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
