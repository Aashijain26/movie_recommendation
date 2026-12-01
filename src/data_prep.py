"""Data preparation pipeline for the TMDB 5000 Movies & Credits dataset.

Loads raw CSVs from data/, parses JSON metadata columns (genres, keywords,
cast, crew), cleans and deduplicates rows, and produces a unified
data/movies_clean.csv with a combined_text field for embedding.

Run directly:
    python -m src.data_prep
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_MOVIES_CSV = DATA_DIR / "tmdb_5000_movies.csv"
DEFAULT_CREDITS_CSV = DATA_DIR / "tmdb_5000_credits.csv"
CLEAN_DATA_PATH = DATA_DIR / "movies_clean.csv"


def parse_json_list(raw: Any, key: str = "name", limit: int | None = None) -> list[str]:
    """Safely parse a stringified JSON list of dicts and extract `key` values."""
    if pd.isna(raw) or not isinstance(raw, str) or not raw.strip():
        return []
    try:
        items = ast.literal_eval(raw)
        if not isinstance(items, list):
            return []
        values = [
            str(item[key]).strip()
            for item in items
            if isinstance(item, dict) and item.get(key)
        ]
        return values[:limit] if limit is not None else values
    except (ValueError, SyntaxError, TypeError):
        return []


def extract_director(raw_crew: Any) -> str:
    """Extract the director's name from the TMDB crew JSON string."""
    if pd.isna(raw_crew) or not isinstance(raw_crew, str) or not raw_crew.strip():
        return ""
    try:
        crew_list = ast.literal_eval(raw_crew)
        if not isinstance(crew_list, list):
            return ""
        for member in crew_list:
            if isinstance(member, dict) and member.get("job") == "Director":
                return str(member.get("name", "")).strip()
        return ""
    except (ValueError, SyntaxError, TypeError):
        return ""


def extract_year(release_date: Any) -> int:
    """Extract 4-digit release year from YYYY-MM-DD string, or 0 if unavailable."""
    if pd.isna(release_date) or not isinstance(release_date, str):
        return 0
    parts = release_date.strip().split("-")
    if parts and parts[0].isdigit() and len(parts[0]) == 4:
        return int(parts[0])
    return 0


def build_combined_text(row: pd.Series) -> str:
    """Construct a single descriptive text profile for semantic embedding."""
    parts: list[str] = [f"Title: {row['title']}."]
    if row.get("genres"):
        parts.append(f"Genres: {row['genres']}.")
    if row.get("overview"):
        parts.append(f"Overview: {row['overview']}")
    if row.get("keywords"):
        parts.append(f"Keywords: {row['keywords']}.")
    if row.get("cast"):
        parts.append(f"Cast: {row['cast']}.")
    if row.get("director"):
        parts.append(f"Director: {row['director']}.")
    return " ".join(parts).strip()


def prepare_movies_dataframe(
    movies_df: pd.DataFrame, credits_df: pd.DataFrame
) -> pd.DataFrame:
    """Clean, merge, and enrich raw TMDB movies and credits DataFrames."""
    movies = movies_df.copy()
    credits = credits_df.copy()

    # Standardize merge key
    if "movie_id" in credits.columns and "id" not in credits.columns:
        credits = credits.rename(columns={"movie_id": "id"})

    credits_subset = credits[["id", "cast", "crew"]].drop_duplicates(subset=["id"])
    merged = movies.merge(credits_subset, on="id", how="left")

    # Drop rows with missing or blank overviews
    merged["overview"] = merged["overview"].fillna("").astype(str).str.strip()
    merged = merged[merged["overview"] != ""].copy()

    # Deduplicate by TMDB id and then by (title, release_date)
    merged = merged.drop_duplicates(subset=["id"], keep="first")
    merged["title"] = merged["title"].fillna("").astype(str).str.strip()
    merged = merged[merged["title"] != ""].copy()
    merged = merged.drop_duplicates(subset=["title", "release_date"], keep="first")

    # Parse metadata columns
    merged["genres_list"] = merged["genres"].apply(lambda x: parse_json_list(x, "name"))
    merged["keywords_list"] = merged["keywords"].apply(
        lambda x: parse_json_list(x, "name")
    )
    merged["cast_list"] = merged["cast"].apply(
        lambda x: parse_json_list(x, "name", limit=3)
    )
    merged["director"] = merged["crew"].apply(extract_director)

    merged["genres"] = merged["genres_list"].apply(lambda xs: ", ".join(xs))
    merged["keywords"] = merged["keywords_list"].apply(lambda xs: ", ".join(xs))
    merged["cast"] = merged["cast_list"].apply(lambda xs: ", ".join(xs))

    # Numeric & date fields
    merged["release_year"] = merged["release_date"].apply(extract_year)
    merged["vote_average"] = pd.to_numeric(
        merged["vote_average"], errors="coerce"
    ).fillna(0.0)
    merged["vote_count"] = pd.to_numeric(
        merged["vote_count"], errors="coerce"
    ).fillna(0.0)
    merged["popularity"] = pd.to_numeric(
        merged["popularity"], errors="coerce"
    ).fillna(0.0)
    merged["runtime"] = pd.to_numeric(
        merged.get("runtime", 0), errors="coerce"
    ).fillna(0.0)
    merged["original_language"] = (
        merged["original_language"].fillna("en").astype(str).str.strip()
    )
    merged["tagline"] = merged.get("tagline", pd.Series("", index=merged.index)).fillna("").astype(str).str.strip()

    merged["combined_text"] = merged.apply(build_combined_text, axis=1)

    keep_cols = [
        "id",
        "title",
        "original_title",
        "original_language",
        "overview",
        "tagline",
        "release_date",
        "release_year",
        "runtime",
        "vote_average",
        "vote_count",
        "popularity",
        "genres",
        "keywords",
        "cast",
        "director",
        "combined_text",
    ]
    available_cols = [c for c in keep_cols if c in merged.columns]
    result = merged[available_cols].reset_index(drop=True)
    return result


def run_data_prep(
    movies_path: Path = DEFAULT_MOVIES_CSV,
    credits_path: Path = DEFAULT_CREDITS_CSV,
    output_path: Path = CLEAN_DATA_PATH,
) -> pd.DataFrame:
    """Load raw CSVs, clean them, and save to output_path."""
    if not movies_path.exists() or not credits_path.exists():
        raise FileNotFoundError(
            f"TMDB dataset files not found in {DATA_DIR}. "
            "Download 'tmdb_5000_movies.csv' and 'tmdb_5000_credits.csv' from "
            "https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata and place them in data/."
        )

    movies_df = pd.read_csv(movies_path)
    credits_df = pd.read_csv(credits_path)
    clean_df = prepare_movies_dataframe(movies_df, credits_df)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    clean_df.to_csv(output_path, index=False)
    return clean_df


if __name__ == "__main__":
    df = run_data_prep()
    print(f"Saved {len(df)} cleaned movies to {CLEAN_DATA_PATH}")
    print(f"Columns: {list(df.columns)}")
    print(f"Sample combined_text:\n{df['combined_text'].iloc[0][:300]}...")
