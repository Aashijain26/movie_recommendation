"""TMDB poster fetching with disk caching and PIL placeholder fallback."""

from __future__ import annotations

import json
import os
import textwrap
from pathlib import Path

import requests
from dotenv import load_dotenv
from PIL import Image, ImageDraw

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent
POSTER_CACHE_PATH = PROJECT_ROOT / "models" / "poster_cache.json"
TMDB_IMAGE_BASE = "https://image.tmdb.org/t/p/w500"


def _load_poster_cache() -> dict[str, str | None]:
    if POSTER_CACHE_PATH.exists():
        try:
            return json.loads(POSTER_CACHE_PATH.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def _save_poster_cache(cache: dict[str, str | None]) -> None:
    try:
        POSTER_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        POSTER_CACHE_PATH.write_text(
            json.dumps(cache, indent=2), encoding="utf-8"
        )
    except Exception:
        pass


def get_poster_url(
    movie_id: int, title: str = "", year: int | str = ""
) -> str | None:
    """Fetch and cache the TMDB poster URL for `movie_id`, with title-search fallback."""
    key = str(movie_id)
    cache = _load_poster_cache()
    if key in cache and cache[key]:
        return cache[key]

    api_key = os.getenv("TMDB_API_KEY", "").strip()
    if not api_key:
        return None

    full_url: str | None = None
    url = f"https://api.themoviedb.org/3/movie/{movie_id}"
    try:
        resp = requests.get(url, params={"api_key": api_key}, timeout=4.0)
        if resp.status_code == 200:
            poster_path = resp.json().get("poster_path")
            if poster_path:
                full_url = f"{TMDB_IMAGE_BASE}{poster_path}"
    except Exception:
        pass

    # Fallback: search TMDB by title (+ year) if ID lookup failed or lacked a poster
    if full_url is None and title:
        try:
            params: dict[str, str] = {"api_key": api_key, "query": title}
            if year and str(year).isdigit() and int(year) > 0:
                params["year"] = str(year)
            s_resp = requests.get(
                "https://api.themoviedb.org/3/search/movie", params=params, timeout=4.0
            )
            if s_resp.status_code == 200:
                for item in s_resp.json().get("results", []):
                    if item.get("poster_path"):
                        full_url = f"{TMDB_IMAGE_BASE}{item['poster_path']}"
                        break
        except Exception:
            pass

    if key not in cache or full_url is not None:
        cache[key] = full_url
        _save_poster_cache(cache)
    return full_url


def make_placeholder_poster(title: str, year: int | str = "", genres: str = "") -> Image.Image:
    """Generate a clean 300x450 placeholder poster image when TMDB is unavailable."""
    width, height = 300, 450
    img = Image.new("RGB", (width, height), color=(24, 28, 42))
    draw = ImageDraw.Draw(img)

    # Subtle border and accent bar
    draw.rectangle([(8, 8), (width - 9, height - 9)], outline=(72, 85, 115), width=2)
    draw.rectangle([(8, 8), (width - 9, 22)], fill=(99, 102, 241))

    wrapped_title = textwrap.fill(title or "Movie", width=18)
    draw.text((24, 150), wrapped_title, fill=(240, 244, 255))

    meta_line = f"{year}" if year else ""
    if genres:
        short_genres = ", ".join(genres.split(",")[:2]).strip()
        meta_line = f"{meta_line}  •  {short_genres}" if meta_line else short_genres
    if meta_line:
        draw.text((24, 290), textwrap.fill(meta_line, width=26), fill=(160, 174, 200))

    draw.text((24, 410), "Poster unavailable (no TMDB key)", fill=(110, 120, 145))
    return img
