"""Fetch recent (2018+) and Hindi/Bollywood movies from TMDB Discover API.

Enriches the 2017 TMDB 5000 snapshot with modern releases and strong Hindi
coverage using TMDB_API_KEY from .env, saving to data/tmdb_extra_movies.csv.

Run directly:
    python -m src.fetch_extra_movies
"""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
EXTRA_MOVIES_PATH = DATA_DIR / "tmdb_extra_movies.csv"
TMDB_BASE = "https://api.themoviedb.org/3"
TMDB_IMAGE_BASE = "https://image.tmdb.org/t/p/w500"


def _make_session() -> requests.Session:
    session = requests.Session()
    retry = Retry(
        total=4,
        backoff_factor=0.6,
        status_forcelist=[429, 500, 502, 503, 504],
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    return session


def fetch_genre_map(session: requests.Session, api_key: str) -> dict[int, str]:
    """Fetch TMDB genre_id -> genre_name mapping."""
    resp = session.get(
        f"{TMDB_BASE}/genre/movie/list",
        params={"api_key": api_key, "language": "en-US"},
        timeout=15.0,
    )
    resp.raise_for_status()
    return {
        int(g["id"]): str(g["name"])
        for g in resp.json().get("genres", [])
        if g.get("id") and g.get("name")
    }


def _discover_pages(
    session: requests.Session,
    api_key: str,
    genre_map: dict[int, str],
    pages: int,
    extra_params: dict[str, str],
) -> list[dict]:
    records: list[dict] = []
    for page in range(1, pages + 1):
        params = {
            "api_key": api_key,
            "sort_by": "popularity.desc",
            "include_adult": "false",
            "vote_count.gte": "20",
            "page": str(page),
            **extra_params,
        }
        try:
            resp = session.get(
                f"{TMDB_BASE}/discover/movie", params=params, timeout=15.0
            )
            if resp.status_code != 200:
                break
            results = resp.json().get("results", [])
            if not results:
                break
            for item in results:
                overview = str(item.get("overview") or "").strip()
                title = str(item.get("title") or "").strip()
                if not overview or not title:
                    continue
                g_names = [
                    genre_map[gid]
                    for gid in item.get("genre_ids", [])
                    if gid in genre_map
                ]
                poster_path = item.get("poster_path")
                records.append(
                    {
                        "id": int(item["id"]),
                        "title": title,
                        "original_title": str(item.get("original_title") or title),
                        "original_language": str(item.get("original_language") or "en"),
                        "overview": overview,
                        "tagline": "",
                        "release_date": str(item.get("release_date") or ""),
                        "runtime": 0.0,
                        "vote_average": float(item.get("vote_average") or 0.0),
                        "vote_count": float(item.get("vote_count") or 0.0),
                        "popularity": float(item.get("popularity") or 0.0),
                        "genres": ", ".join(g_names),
                        "keywords": "",
                        "cast": "",
                        "director": "",
                        "poster_url": f"{TMDB_IMAGE_BASE}{poster_path}" if poster_path else "",
                    }
                )
        except Exception:
            break
    return records


def fetch_and_save_extra_movies(
    hindi_pages: int = 35,
    recent_en_pages: int = 35,
    output_path: Path = EXTRA_MOVIES_PATH,
) -> pd.DataFrame:
    """Fetch popular Hindi movies and recent (2018+) English movies from TMDB."""
    api_key = os.getenv("TMDB_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("TMDB_API_KEY is not set in .env.")

    session = _make_session()
    genre_map = fetch_genre_map(session, api_key)

    hindi_rows = _discover_pages(
        session,
        api_key,
        genre_map,
        pages=hindi_pages,
        extra_params={"with_original_language": "hi", "vote_count.gte": "10"},
    )
    recent_en_rows = _discover_pages(
        session,
        api_key,
        genre_map,
        pages=recent_en_pages,
        extra_params={
            "with_original_language": "en",
            "primary_release_date.gte": "2018-01-01",
            "vote_count.gte": "100",
        },
    )

    df = pd.DataFrame(hindi_rows + recent_en_rows)
    if not df.empty:
        df = df.drop_duplicates(subset=["id"], keep="first").reset_index(drop=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(
        f"Fetched {len(df)} extra movies "
        f"(hi={(df['original_language'] == 'hi').sum()}, "
        f"en={(df['original_language'] == 'en').sum()}) -> {output_path}"
    )
    return df


if __name__ == "__main__":
    fetch_and_save_extra_movies()
