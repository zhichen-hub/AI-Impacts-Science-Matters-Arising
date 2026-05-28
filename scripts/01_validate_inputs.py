"""Read-only inventory check on local input artifacts.

Purpose : verify all expected raw / interim / processed artifacts exist
          and the embedding arrays have the expected shape.
Inputs  : data/raw/{paper_info,venue_info}.pkl, data/raw/method_terms.csv,
          all derived files under data/interim/ and data/processed/
          (existence-only check, no full load).
Outputs : results/status/01_input_manifest.json
"""

from __future__ import annotations

import importlib.util
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("_paths", _HERE / "00_paths.py")
_paths = importlib.util.module_from_spec(spec)
sys.modules["_paths"] = _paths
spec.loader.exec_module(_paths)


def file_info(path: Path) -> dict:
    if not path.exists():
        return {"exists": False, "size_bytes": None}
    return {"exists": True, "size_bytes": path.stat().st_size}


def npy_shape(path: Path) -> tuple[int, int] | None:
    if not path.exists():
        return None
    arr = np.load(path, mmap_mode="r")
    return tuple(int(x) for x in arr.shape)


def csv_row_count(path: Path) -> int | None:
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8-sig") as f:
        return max(sum(1 for _ in f) - 1, 0)


def main() -> None:
    _paths.ensure_dirs()
    citing_expected_rows = csv_row_count(_paths.CITING_EMBED_INDEX)

    manifest: dict = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "pkl_inventory": {},
        "optional_inventory": {},
        "shared_input_inventory": {},
        "embedding_inventory": {"ke": {}, "citing": {}},
        "expected_shapes": {
            "ke": [10186, 768],
            "citing": [citing_expected_rows, 768] if citing_expected_rows is not None else None,
        },
        "issues": [],
    }

    manifest["shared_input_inventory"]["method_terms"] = {
        **file_info(_paths.METHOD_TERMS),
        "path": str(_paths.METHOD_TERMS),
    }
    if not manifest["shared_input_inventory"]["method_terms"]["exists"]:
        manifest["issues"].append(f"missing: method_terms at {_paths.METHOD_TERMS}")

    # Core PKL and CSV artifacts required by the main KE/EG analyses.
    for key, path in [
        ("paper_info", _paths.PAPER_INFO),
        ("venue_info", _paths.VENUE_INFO),
        ("sampling_frame", _paths.SAMPLING_FRAME),
        ("ke_pair_complete", _paths.KE_PAIR_COMPLETE),
        ("eg_openalex_cache", _paths.EG_OPENALEX_CACHE),
        ("eg_focal_sample", _paths.EG_FOCAL_SAMPLE),
        ("eg_focal_citing_edges", _paths.EG_FOCAL_CITING_EDGES),
        ("eg_unique_citing_works", _paths.EG_UNIQUE_CITING_WORKS),
        ("eg_per_focal", _paths.EG_PER_FOCAL),
        ("eg_outdeg_per_citing", _paths.EG_OUTDEG_PER_CITING),
        ("ke_openalex_cache", _paths.KE_OPENALEX_CACHE),
    ]:
        info = file_info(path)
        info["path"] = str(path)
        manifest["pkl_inventory"][key] = info
        if not info["exists"]:
            manifest["issues"].append(f"missing: {key} at {path}")

    # P3/min-distance artifacts are derived from the EG branch. They are not
    # required immediately after clearing old min-distance outputs.
    for key, path in [
        ("engaged_disengaged_pairs", _paths.ENGAGED_DISENGAGED_PAIRS),
        ("citing_embed_index", _paths.CITING_EMBED_INDEX),
    ]:
        info = file_info(path)
        info["path"] = str(path)
        manifest["optional_inventory"][key] = info

    # Embedding files
    for variant, fname in _paths.KE_EMBEDDINGS.items():
        path = _paths.KE_EMBED_DIR / fname
        info = file_info(path)
        info["path"] = str(path)
        info["shape"] = npy_shape(path)
        manifest["embedding_inventory"]["ke"][variant] = info
        if info["shape"] is not None and list(info["shape"]) != manifest["expected_shapes"]["ke"]:
            manifest["issues"].append(
                f"KE embedding {variant} shape {info['shape']} != expected {manifest['expected_shapes']['ke']}"
            )

    for variant, fname in _paths.CITING_EMBEDDINGS.items():
        path = _paths.CITING_EMBED_DIR / fname
        info = file_info(path)
        info["path"] = str(path)
        info["shape"] = npy_shape(path)
        manifest["embedding_inventory"]["citing"][variant] = info
        expected_shape = manifest["expected_shapes"]["citing"]
        if info["shape"] is not None and expected_shape is not None and list(info["shape"]) != expected_shape:
            manifest["issues"].append(
                f"citing embedding {variant} shape {info['shape']} != expected {expected_shape}"
            )

    manifest["status"] = "ok" if not manifest["issues"] else "issues_detected"

    out = _paths.REPORTS_STATUS / "01_input_manifest.json"
    out.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Wrote {out}")
    print(f"Status: {manifest['status']}")
    if manifest["issues"]:
        for issue in manifest["issues"]:
            print(f"  - {issue}")


if __name__ == "__main__":
    main()
