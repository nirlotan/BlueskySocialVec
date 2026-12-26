"""Handles, names and bios of the entities, from Bluesky's public API, cached between runs."""
from __future__ import annotations

import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

from .. import bluesky

log = logging.getLogger(__name__)
COLUMNS = ["did", "handle", "name", "description", "followers", "fetched_at"]
SAVE_EVERY = 400  # calls


def _load(cache: Path) -> pd.DataFrame:
    return pd.read_parquet(cache) if cache.exists() else pd.DataFrame(columns=COLUMNS)


def _save(cache: Path, old: pd.DataFrame, rows: list[dict]) -> pd.DataFrame:
    if not rows:
        return old
    new = pd.DataFrame(rows, columns=COLUMNS)
    merged = new if old.empty else pd.concat([old[~old["did"].isin(new["did"])], new])
    cache.parent.mkdir(parents=True, exist_ok=True)
    temporary = cache.with_suffix(".tmp")
    merged.to_parquet(temporary, index=False)
    os.replace(temporary, cache)
    return merged


def _fetch(dids: list[str], now: float) -> list[dict]:
    profiles = {p["did"]: p for p in bluesky.get_profiles(dids)}
    # Deleted and suspended accounts are recorded too (without a handle), so that they are not
    # asked for again on every run.
    return [{
        "did": did,
        "handle": profiles.get(did, {}).get("handle"),
        "name": profiles.get(did, {}).get("displayName") or "",
        "description": profiles.get(did, {}).get("description") or "",
        "followers": profiles.get(did, {}).get("followersCount"),
        "fetched_at": now,
    } for did in dids]


def fetch_metadata(dids: list[str], cache: str | Path, *, workers: int = 8,
                   max_age_days: float = 30) -> pd.DataFrame:
    """Profiles for ``dids``; saved as it goes, so an interrupted run loses little."""
    cache = Path(cache)
    known = _load(cache)
    now = time.time()
    fresh = set(known.loc[known["fetched_at"] >= now - max_age_days * 86400, "did"])
    missing = [d for d in dids if d not in fresh]
    batches = [missing[i:i + bluesky.PROFILES_PER_CALL]
               for i in range(0, len(missing), bluesky.PROFILES_PER_CALL)]
    if batches:
        log.info("Looking up %s profiles (%s already known)", f"{len(missing):,}",
                 f"{len(dids) - len(missing):,}")
    rows: list[dict] = []
    pool = ThreadPoolExecutor(workers)
    try:
        for done, future in enumerate(as_completed([pool.submit(_fetch, b, now) for b in batches]), 1):
            rows += future.result()
            if done % SAVE_EVERY == 0:
                known, rows = _save(cache, known, rows), []
                log.info("Profiles: %s of %s calls done", f"{done:,}", f"{len(batches):,}")
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
        known = _save(cache, known, rows)
    return known[known["did"].isin(set(dids))]


def merge_metadata(entities: pd.DataFrame, profiles: pd.DataFrame | None) -> pd.DataFrame:
    """Current profile data where there is any, else the handle the collector saw."""
    if profiles is None or profiles.empty:
        return entities.assign(name="", description="", followers=pd.array([None] * len(entities), "Int64"))
    merged = entities.merge(profiles.drop(columns="fetched_at"), on="did", how="left",
                            suffixes=("", "_now"), validate="one_to_one")
    merged["handle"] = merged["handle_now"].fillna(merged["handle"])
    merged["name"] = merged["name"].fillna("")
    merged["description"] = merged["description"].fillna("")
    merged["followers"] = merged["followers"].astype("Float64").astype("Int64")
    return merged.drop(columns="handle_now")
