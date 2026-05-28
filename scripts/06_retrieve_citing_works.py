"""Retrieve citing works (and their referenced_works) for the EG focal sample.

Purpose : paginate OpenAlex for every focal's citing list, fetching each
          citing paper's referenced_works array (needed to count k =
          cross-citations and the per-citing in-family out-degree).
Inputs  : data/processed/eg_focal_sample.pkl
          data/interim/openalex_cache.pkl   (warm cache, written incrementally)
Outputs : data/interim/eg_focal_citing_edges.pkl    (one row per focal x citing edge)
          data/interim/eg_unique_citing_works.pkl   (one row per unique citing work)
          results/status/06_retrieve_citing_works_status.json
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlencode

import pandas as pd
import requests

_HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("_paths", _HERE / "00_paths.py")
_paths = importlib.util.module_from_spec(spec)
sys.modules["_paths"] = _paths
spec.loader.exec_module(_paths)


OPENALEX_API = "https://api.openalex.org/works"
_CURL_BIN = shutil.which("curl.exe") or shutil.which("curl")
_USE_CURL_ONLY = False
_NETWORK_ERRORS = (
    requests.exceptions.SSLError,
    requests.exceptions.ConnectionError,
    requests.exceptions.Timeout,
    requests.exceptions.ChunkedEncodingError,
)


class OpenAlexResponse:
    def __init__(self, status_code: int, text: str) -> None:
        self.status_code = status_code
        self.text = text

    def json(self) -> dict:
        return json.loads(self.text)

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.exceptions.HTTPError(f"OpenAlex HTTP {self.status_code}")


def normalize_work_id(value) -> str:
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "null"}:
        return ""
    if text.startswith("https://openalex.org/"):
        return text.rsplit("/", 1)[-1]
    if text.startswith("W"):
        return text
    try:
        return "W" + str(int(float(text)))
    except ValueError:
        return "W" + text.replace(".0", "")


def restore_abstract(inv) -> str:
    if not isinstance(inv, dict):
        return ""
    try:
        max_pos = max(pos for positions in inv.values() for pos in positions)
        words = [""] * (max_pos + 1)
        for word, positions in inv.items():
            for pos in positions:
                if 0 <= pos < len(words):
                    words[pos] = word
        return " ".join(words).strip()
    except Exception:
        return ""


def extract_citing_meta(payload: dict) -> dict:
    work_id = normalize_work_id(payload.get("id", ""))
    title = payload.get("display_name") or ""
    abstract = restore_abstract(payload.get("abstract_inverted_index"))
    return {
        "citing_work_id": work_id,
        "citing_display_name": title,
        "citing_publication_year": payload.get("publication_year"),
        "citing_publication_date": payload.get("publication_date"),
        "citing_language": payload.get("language"),
        "citing_cited_by_count": payload.get("cited_by_count"),
        "citing_type": payload.get("type"),
        "citing_is_retracted": bool(payload.get("is_retracted", False)),
        "citing_referenced_works": [normalize_work_id(x) for x in (payload.get("referenced_works") or [])],
        "citing_abstract": abstract,
    }


def curl_get(url: str, params: dict, timeout: int) -> OpenAlexResponse:
    if not _CURL_BIN:
        raise requests.exceptions.ConnectionError("curl fallback is unavailable")
    request_url = f"{url}?{urlencode(params)}"
    proc = subprocess.run(
        [_CURL_BIN, "-sS", "-L", "--max-time", str(timeout), "-w", "\n%{http_code}", request_url],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=timeout + 10,
    )
    if proc.returncode != 0:
        raise requests.exceptions.ConnectionError(f"curl fallback failed with exit code {proc.returncode}")
    body, sep, status_text = proc.stdout.rpartition("\n")
    if not sep:
        raise requests.exceptions.ConnectionError("curl fallback returned malformed output")
    try:
        status_code = int(status_text.strip())
    except ValueError as exc:
        raise requests.exceptions.ConnectionError("curl fallback returned malformed status") from exc
    return OpenAlexResponse(status_code, body)


def openalex_get(url: str, params: dict, timeout: int = 60):
    global _USE_CURL_ONLY
    if _USE_CURL_ONLY:
        return curl_get(url, params, timeout)
    try:
        return requests.get(url, params=params, timeout=timeout)
    except _NETWORK_ERRORS:
        _USE_CURL_ONLY = True
        return curl_get(url, params, timeout)


def load_cache(path: Path) -> dict[str, list[dict]]:
    if not path.exists():
        return {}
    df = pd.read_pickle(path)
    if df.empty:
        return {}
    return {str(row["focal_openalex_work_id"]): row["citing_works"] for _, row in df.iterrows()}


def save_cache(cache: dict[str, list[dict]], path: Path) -> None:
    pd.DataFrame(
        [{"focal_openalex_work_id": k, "citing_works": v} for k, v in cache.items()]
    ).to_pickle(path)


def warm_from_eg_cache(focal_ids: set[str]) -> dict[str, list[dict]]:
    """Incremental warm-restart from a previously written eg_focal_citing_edges.pkl.

    On a fresh run this returns {} and the OpenAlex pulls run from scratch. On
    a re-run with the same focal sample the existing edges file is re-used so
    only newly added focals are fetched.
    """
    edges_path = _paths.EG_FOCAL_CITING_EDGES
    if not edges_path.exists():
        return {}
    edges = pd.read_pickle(edges_path)
    if edges.empty:
        return {}
    edges = edges[edges["focal_openalex_work_id"].isin(focal_ids)].copy()
    if edges.empty:
        return {}
    citing_cols = [
        "citing_work_id",
        "citing_display_name",
        "citing_publication_year",
        "citing_publication_date",
        "citing_language",
        "citing_cited_by_count",
        "citing_type",
        "citing_is_retracted",
        "citing_referenced_works",
        "citing_abstract",
    ]
    cache: dict[str, list[dict]] = {}
    for focal_id, g in edges.groupby("focal_openalex_work_id"):
        cache[str(focal_id)] = g[citing_cols].to_dict("records")
    return cache


def fetch_citing_works(work_id: str, max_pages: int, mailto: str = "", api_key: str = "") -> list[dict]:
    params = {
        "filter": f"cites:{work_id}",
        "select": (
            "id,doi,display_name,publication_year,publication_date,language,cited_by_count,"
            "abstract_inverted_index,referenced_works,is_retracted,type"
        ),
        "per-page": 200,
        "cursor": "*",
    }
    if mailto:
        params["mailto"] = mailto
    if api_key:
        params["api_key"] = api_key
    out: list[dict] = []
    for _ in range(max_pages):
        data = None
        for attempt in range(6):
            try:
                r = openalex_get(OPENALEX_API, params=params, timeout=60)
                if r.status_code in {429, 500, 502, 503, 504}:
                    time.sleep(2**attempt + 0.5)
                    continue
                r.raise_for_status()
                data = r.json()
                break
            except _NETWORK_ERRORS as e:
                # Network-level error: back off and retry
                wait = 2**attempt + 0.5
                print(f"  [retry {attempt+1}/6] {type(e).__name__} on {work_id}, sleeping {wait:.1f}s")
                time.sleep(wait)
                continue
        if data is None:
            # All retries exhausted; do not cache a network failure as an empty citation list.
            raise RuntimeError(f"OpenAlex request failed for {work_id} after exhausting retries")
        out.extend(extract_citing_meta(w) for w in data.get("results", []))
        nxt = data.get("meta", {}).get("next_cursor")
        if not nxt:
            break
        params["cursor"] = nxt
    return out


# ---------------------------------------------------------------------------
# PyCharm-friendly defaults: edit these to change behaviour without CLI args.
# ---------------------------------------------------------------------------
DEFAULT_MAX_PAGES_PER_FOCAL = 25
DEFAULT_LIMIT = 0            # 0 = no cap; set to e.g. 50 for a smoke test
DEFAULT_FETCH_MISSING = True # actually call OpenAlex for focals not in cache
DEFAULT_SAVE_EVERY = 50      # checkpoint cache every N fetched focals
DEFAULT_MAILTO = "guozhichen@cuhk.edu.cn"          # e.g. "you@example.com" for the OpenAlex polite pool
DEFAULT_API_KEY = ""         # Set OPENALEX_API_KEY in the environment if you have one


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-pages-per-focal", type=int, default=DEFAULT_MAX_PAGES_PER_FOCAL)
    parser.add_argument("--limit", type=int, default=DEFAULT_LIMIT, help="Cap focals processed (smoke test)")
    parser.add_argument("--no-fetch", action="store_true", help="Skip API calls, use cache only")
    parser.add_argument("--save-every", type=int, default=DEFAULT_SAVE_EVERY)
    parser.add_argument("--workers", type=int, default=1, help="Concurrent focal fetches")
    args = parser.parse_args()
    fetch_missing = DEFAULT_FETCH_MISSING and not args.no_fetch

    _paths.ensure_dirs()

    focal = pd.read_pickle(_paths.EG_FOCAL_SAMPLE)
    focal["openalex_work_id"] = focal["openalex_work_id"].astype(str)
    focal_ids = set(focal["openalex_work_id"])

    cache_path = _paths.EG_OPENALEX_CACHE
    cache = load_cache(cache_path)
    n_pre = len(cache)

    # Warm from the EG cache where overlap exists and the current cache has not covered it.
    if not cache or n_pre < len(focal_ids):
        warm = warm_from_eg_cache(focal_ids - set(cache.keys()))
        if warm:
            cache.update(warm)
            save_cache(cache, cache_path)
    n_post_warm = len(cache)

    mailto = os.environ.get("OPENALEX_MAILTO", DEFAULT_MAILTO)
    api_key = os.environ.get("OPENALEX_API_KEY", DEFAULT_API_KEY)

    fids = list(focal["openalex_work_id"].unique())
    if args.limit > 0:
        fids = fids[: args.limit]

    n_fetched = 0
    n_skipped = 0
    n_failed = 0
    failed_ids: list[str] = []
    missing_fids: list[str] = []
    for fid in fids:
        if fid in cache:
            n_skipped += 1
            continue
        if not fetch_missing:
            continue
        missing_fids.append(fid)

    def record_result(fid: str, works: list[dict] | None, error: Exception | None) -> None:
        nonlocal n_fetched, n_failed
        if error is None and works is not None:
            cache[fid] = works
            n_fetched += 1
        else:
            n_failed += 1
            failed_ids.append(fid)
            print(f"  [FAIL] {fid}: {type(error).__name__}: {error}", flush=True)
        if (n_fetched + n_failed) > 0 and (n_fetched + n_failed) % args.save_every == 0:
            save_cache(cache, cache_path)
            done = n_skipped + n_fetched + n_failed
            print(f"  saved checkpoint after {n_fetched} fetched, {n_failed} failed ({done}/{len(fids)})", flush=True)

    if fetch_missing and missing_fids and args.workers > 1:
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as executor:
            future_to_fid = {
                executor.submit(fetch_citing_works, fid, args.max_pages_per_focal, mailto, api_key): fid
                for fid in missing_fids
            }
            for future in as_completed(future_to_fid):
                fid = future_to_fid[future]
                try:
                    record_result(fid, future.result(), None)
                except Exception as e:
                    record_result(fid, None, e)
    else:
        for fid in missing_fids:
            try:
                works = fetch_citing_works(fid, args.max_pages_per_focal, mailto=mailto, api_key=api_key)
                record_result(fid, works, None)
            except Exception as e:
                record_result(fid, None, e)

    save_cache(cache, cache_path)

    # Build edges from cache (only for focals in current sample)
    focal_meta = focal.set_index("openalex_work_id")
    edge_rows: list[dict] = []
    for fid, works in cache.items():
        if fid not in focal_meta.index:
            continue
        meta = focal_meta.loc[fid]
        if isinstance(meta, pd.DataFrame):
            meta = meta.iloc[0]
        for w in works:
            rec = {
                "focal_openalex_work_id": fid,
                "focal_role": meta.get("focal_role"),
                "focal_publication_year": int(meta.get("year")) if pd.notna(meta.get("year")) else None,
                "focal_period": meta.get("period"),
                "focal_venue_key": meta.get("venue_key"),
                "focal_venue_size_stratum": meta.get("venue_size_stratum"),
                "focal_era": meta.get("era"),
            }
            rec.update(w)
            edge_rows.append(rec)

    edges = pd.DataFrame(edge_rows)
    edges.to_pickle(_paths.EG_FOCAL_CITING_EDGES)
    unique = (
        edges.drop_duplicates("citing_work_id").reset_index(drop=True)
        if not edges.empty
        else pd.DataFrame()
    )
    unique.to_pickle(_paths.EG_UNIQUE_CITING_WORKS)

    status = {
        "status": "completed",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "focal_papers_in_sample": int(len(fids)),
        "cache_size_before": int(n_pre),
        "cache_size_after_warm": int(n_post_warm),
        "cache_size_final": int(len(cache)),
        "api_fetched_this_run": int(n_fetched),
        "api_failed_this_run": int(n_failed),
        "failed_ids_sample": failed_ids[:20],
        "skipped_already_cached": int(n_skipped),
        "edge_rows": int(len(edges)),
        "unique_citing_works": int(len(unique)),
        "limit_applied": int(args.limit),
        "fetch_missing": bool(fetch_missing),
        "workers": int(args.workers),
    }
    (_paths.REPORTS_STATUS / "06_retrieve_citing_works_status.json").write_text(
        json.dumps(status, indent=2), encoding="utf-8"
    )
    print(json.dumps(status, indent=2))


if __name__ == "__main__":
    main()
