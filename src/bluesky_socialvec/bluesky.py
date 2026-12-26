"""The few calls to Bluesky's public API that are needed. No login, standard library only."""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Iterable

from .exceptions import SocialVecError

API = "https://public.api.bsky.app/xrpc/"
USER_AGENT = "bluesky-socialvec"
PROFILES_PER_CALL = 25


def call(method: str, params: list[tuple[str, str]], attempts: int = 6) -> dict:
    request = urllib.request.Request(
        f"{API}{method}?{urllib.parse.urlencode(params)}", headers={"User-Agent": USER_AGENT})
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                return json.load(response)
        except urllib.error.HTTPError as e:
            if e.code != 429 and e.code < 500:
                try:
                    detail = json.load(e).get("message", e.reason)
                except ValueError:
                    detail = e.reason
                raise SocialVecError(f"Bluesky refused {method}: {detail}") from e
            error: Exception = e
            reset = e.headers.get("ratelimit-reset", "") if e.code == 429 else ""
            wait = float(reset) - time.time() if reset.isdigit() else 2.0 ** attempt
        except (OSError, ValueError) as e:  # no connection, timeout, cut-off response
            error, wait = e, 2.0 ** attempt
        if attempt < attempts - 1:
            time.sleep(min(max(wait, 1.0), 300.0))
    raise SocialVecError(f"Bluesky could not be reached ({method}): {error}") from error


def get_profiles(actors: Iterable[str]) -> list[dict]:
    """Profiles of up to 25 accounts. Accounts that no longer exist are missing from the result."""
    return call("app.bsky.actor.getProfiles", [("actors", a) for a in actors])["profiles"]


def get_follows(actor: str, limit: int = 10_000) -> list[str]:
    """DIDs of the accounts ``actor`` (a handle or DID) follows."""
    dids: list[str] = []
    cursor = ""
    while len(dids) < limit:
        params = [("actor", actor), ("limit", "100")] + ([("cursor", cursor)] if cursor else [])
        page = call("app.bsky.graph.getFollows", params)
        dids += [f["did"] for f in page["follows"]]
        cursor = page.get("cursor", "")
        if not cursor:
            break
    return dids[:limit]
