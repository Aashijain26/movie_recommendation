"""TMDB Watch Providers lookup with disk caching.

Fetches streaming, rent, and buy availability for a movie by region
(default: IN) using TMDB's `/movie/{movie_id}/watch/providers` endpoint.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import requests
from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROVIDER_CACHE_PATH = PROJECT_ROOT / "models" / "provider_cache.json"
SUPPORTED_REGIONS = ["IN", "US", "GB", "CA", "AU"]


def _load_provider_cache() -> dict[str, dict[str, Any]]:
    if PROVIDER_CACHE_PATH.exists():
        try:
            return json.loads(PROVIDER_CACHE_PATH.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def _save_provider_cache(cache: dict[str, dict[str, Any]]) -> None:
    try:
        PROVIDER_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        PROVIDER_CACHE_PATH.write_text(
            json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    except Exception:
        pass


def parse_region_providers(
    payload: dict[str, Any], region: str = "IN"
) -> dict[str, Any]:
    """Extract flatrate, rent, and TMDB watch link for `region`."""
    region_data = payload.get("results", {}).get(region.upper(), {})
    if not isinstance(region_data, dict):
        return {"flatrate": [], "rent": [], "link": None}

    def _names(key: str) -> list[str]:
        items = region_data.get(key, [])
        if not isinstance(items, list):
            return []
        seen: list[str] = []
        for item in items:
            name = item.get("provider_name") if isinstance(item, dict) else None
            if name and name not in seen:
                seen.append(str(name))
        return seen

    return {
        "flatrate": _names("flatrate"),
        "rent": _names("rent"),
        "link": region_data.get("link"),
    }


def get_watch_providers(movie_id: int, region: str = "IN") -> dict[str, Any]:
    """Fetch and cache watch providers for `movie_id` in `region`."""
    region = region.upper().strip() or "IN"
    cache_key = f"{movie_id}_{region}"
    cache = _load_provider_cache()
    if cache_key in cache:
        return cache[cache_key]

    empty = {"flatrate": [], "rent": [], "link": None}
    api_key = os.getenv("TMDB_API_KEY", "").strip()
    if not api_key:
        return empty

    url = f"https://api.themoviedb.org/3/movie/{movie_id}/watch/providers"
    try:
        resp = requests.get(url, params={"api_key": api_key}, timeout=4.0)
        if resp.status_code == 200:
            parsed = parse_region_providers(resp.json(), region=region)
            cache[cache_key] = parsed
            _save_provider_cache(cache)
            return parsed
    except Exception:
        pass

    return empty
