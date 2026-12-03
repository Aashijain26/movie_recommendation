"""LLM-powered query understanding and grounded recommendation explanations.

Uses Google Gemini API when GEMINI_API_KEY is configured in .env, with a
deterministic rule/template fallback when no API key is present.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EXPLANATION_CACHE_PATH = PROJECT_ROOT / "models" / "explanation_cache.json"

TMDB_GENRES = [
    "Action", "Adventure", "Animation", "Comedy", "Crime", "Documentary",
    "Drama", "Family", "Fantasy", "History", "Horror", "Music", "Mystery",
    "Romance", "Science Fiction", "Thriller", "War", "Western",
]

LANGUAGE_KEYWORDS: dict[str, str] = {
    "hindi": "hi",
    "bollywood": "hi",
    "हिंदी": "hi",
    "english": "en",
    "hollywood": "en",
    "korean": "ko",
    "japanese": "ja",
    "anime": "ja",
    "french": "fr",
    "spanish": "es",
}

GENRE_KEYWORD_MAP: dict[str, str] = {
    "sci-fi": "Science Fiction",
    "scifi": "Science Fiction",
    "science fiction": "Science Fiction",
    "rom-com": "Romance",
    "romcom": "Romance",
    "romantic": "Romance",
    "romance": "Romance",
    "रोमांटिक": "Romance",
    "प्यार": "Romance",
    "comedy": "Comedy",
    "कॉमेडी": "Comedy",
    "funny": "Comedy",
    "feel-good": "Comedy",
    "action": "Action",
    "एक्शन": "Action",
    "adventure": "Adventure",
    "animation": "Animation",
    "animated": "Animation",
    "crime": "Crime",
    "documentary": "Documentary",
    "drama": "Drama",
    "ड्रामा": "Drama",
    "family": "Family",
    "परिवार": "Family",
    "fantasy": "Fantasy",
    "history": "History",
    "horror": "Horror",
    "हॉरर": "Horror",
    "scary": "Horror",
    "music": "Music",
    "musical": "Music",
    "mystery": "Mystery",
    "thriller": "Thriller",
    "थ्रिलर": "Thriller",
    "suspense": "Thriller",
    "war": "War",
    "western": "Western",
}


@dataclass
class QueryFilters:
    """Structured filters extracted from a natural-language user query."""

    language: str | None = None
    genres: list[str] = field(default_factory=list)
    year_range: tuple[int, int] | None = None
    reference_movie: str | None = None
    semantic_query: str = ""


def _get_gemini_model():
    """Return a configured Gemini GenerativeModel if GEMINI_API_KEY is set."""
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        return None
    try:
        import google.generativeai as genai

        genai.configure(api_key=api_key)
        return genai.GenerativeModel("gemini-2.0-flash")
    except Exception:
        return None


def _rule_based_parse_query(query: str) -> QueryFilters:
    """Extract language, genres, year range, and reference movie using rules."""
    q_lower = query.lower().strip()

    language = None
    if re.search(r"[\u0900-\u097F]", query):
        language = "hi"
    else:
        for kw, code in LANGUAGE_KEYWORDS.items():
            if kw in q_lower:
                language = code
                break

    genres: list[str] = []
    for kw, genre_name in GENRE_KEYWORD_MAP.items():
        if kw in q_lower and genre_name not in genres:
            genres.append(genre_name)

    year_range: tuple[int, int] | None = None
    after_match = re.search(r"(?:after|since|from)\s+(\d{4})", q_lower)
    before_match = re.search(r"(?:before|until)\s+(\d{4})", q_lower)
    decade_match = re.search(r"\b(19\d0|20\d0)s\b", q_lower)
    if after_match:
        year_range = (int(after_match.group(1)), 2025)
    elif before_match:
        year_range = (1920, int(before_match.group(1)))
    elif decade_match:
        start = int(decade_match.group(1))
        year_range = (start, start + 9)

    ref_match = re.search(
        r"(?:like|similar to)\s+([A-Za-z0-9\s:'\-]+?)(?:\s+(?:with|from|in|about|that|and|or)|$)",
        query,
        flags=re.IGNORECASE,
    )
    reference_movie = ref_match.group(1).strip() if ref_match else None

    return QueryFilters(
        language=language,
        genres=genres,
        year_range=year_range,
        reference_movie=reference_movie,
        semantic_query=query.strip(),
    )


def parse_query(query: str) -> QueryFilters:
    """Parse natural-language query into structured filters using Gemini or rules."""
    rule_filters = _rule_based_parse_query(query)
    model = _get_gemini_model()
    if model is None:
        return rule_filters

    prompt = (
        "Extract optional movie search filters from the user query below.\n"
        f"Allowed genres: {', '.join(TMDB_GENRES)}.\n"
        "Return ONLY valid JSON with keys:\n"
        '  "language": ISO 639-1 code like "en", "hi", "ko", "ja", or null\n'
        '  "genres": list of matching allowed genres (empty list if none)\n'
        '  "year_min": integer or null\n'
        '  "year_max": integer or null\n'
        '  "reference_movie": movie title if user says "like <movie>", else null\n'
        f'User query: "{query}"'
    )
    try:
        response = model.generate_content(prompt)
        raw = response.text.strip()
        raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.DOTALL)
        data = json.loads(raw)

        year_min = data.get("year_min")
        year_max = data.get("year_max")
        year_range = None
        if year_min is not None or year_max is not None:
            year_range = (int(year_min or 1920), int(year_max or 2025))

        genres = [g for g in data.get("genres", []) if g in TMDB_GENRES]
        return QueryFilters(
            language=data.get("language") or rule_filters.language,
            genres=genres or rule_filters.genres,
            year_range=year_range or rule_filters.year_range,
            reference_movie=data.get("reference_movie") or rule_filters.reference_movie,
            semantic_query=query.strip(),
        )
    except Exception:
        return rule_filters


def _load_explanation_cache() -> dict[str, str]:
    if EXPLANATION_CACHE_PATH.exists():
        try:
            return json.loads(EXPLANATION_CACHE_PATH.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def _save_explanation_cache(cache: dict[str, str]) -> None:
    try:
        EXPLANATION_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        EXPLANATION_CACHE_PATH.write_text(
            json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    except Exception:
        pass


def _template_explanation(query: str, movie: dict[str, Any]) -> str:
    """Generate a factual one-sentence fallback explanation from metadata."""
    year = int(movie.get("release_year") or 0)
    year_str = f"{year} " if year > 0 else ""
    genres = str(movie.get("genres", "")).strip() or "feature"
    director = str(movie.get("director", "")).strip()
    rating = float(movie.get("vote_average") or 0.0)

    dir_part = f" directed by {director}" if director else ""
    rating_part = f" (rated {rating:.1f}/10)" if rating > 0 else ""
    return (
        f"This {year_str}{genres} film{dir_part}{rating_part} "
        f"matches the themes and tone of \"{query}\"."
    )


def explain_recommendation(query: str, movie: dict[str, Any]) -> str:
    """Return a grounded one-sentence explanation for why `movie` fits `query`."""
    movie_id = str(movie.get("id", movie.get("title", "")))
    cache_key = f"{query.strip().lower()}::{movie_id}"
    cache = _load_explanation_cache()
    if cache_key in cache:
        return cache[cache_key]

    model = _get_gemini_model()
    if model is None:
        explanation = _template_explanation(query, movie)
        cache[cache_key] = explanation
        _save_explanation_cache(cache)
        return explanation

    prompt = (
        "Write ONE concise sentence (max 28 words) explaining why the movie below "
        "is a good match for the user's request.\n"
        "STRICT RULES:\n"
        "- Use ONLY facts explicitly present in the metadata below.\n"
        "- Do NOT invent plot details, awards, actors, or trivia.\n"
        "- Write in English.\n\n"
        f"User request: {query}\n"
        f"Title: {movie.get('title', '')}\n"
        f"Year: {movie.get('release_year', '')}\n"
        f"Genres: {movie.get('genres', '')}\n"
        f"Director: {movie.get('director', '')}\n"
        f"Cast: {movie.get('cast', '')}\n"
        f"Rating: {movie.get('vote_average', '')}/10\n"
        f"Overview: {movie.get('overview', '')}\n"
    )
    try:
        response = model.generate_content(prompt)
        explanation = response.text.strip().replace("\n", " ")
        if not explanation:
            explanation = _template_explanation(query, movie)
    except Exception:
        explanation = _template_explanation(query, movie)

    cache[cache_key] = explanation
    _save_explanation_cache(cache)
    return explanation


def explain_group_compromise(
    friend_requests: list[tuple[str, str]], movie: dict[str, Any]
) -> str:
    """Return a grounded one-sentence explanation of how `movie` satisfies the group."""
    movie_id = str(movie.get("id", movie.get("title", "")))
    req_summary = " | ".join(f"{name}: {req}" for name, req in friend_requests)
    cache_key = f"group::{req_summary.lower()}::{movie_id}"
    cache = _load_explanation_cache()
    if cache_key in cache:
        return cache[cache_key]

    names = ", ".join(name for name, _ in friend_requests)
    year = int(movie.get("release_year") or 0)
    year_str = f"{year} " if year > 0 else ""
    genres = str(movie.get("genres", "")).strip() or "feature"
    rating = float(movie.get("vote_average") or 0.0)
    rating_part = f" (rated {rating:.1f}/10)" if rating > 0 else ""
    fallback = (
        f"This {year_str}{genres} film{rating_part} offers a middle ground "
        f"that blends what {names} are looking for."
    )

    model = _get_gemini_model()
    if model is None:
        cache[cache_key] = fallback
        _save_explanation_cache(cache)
        return fallback

    prompt = (
        "Write ONE concise sentence (max 32 words) explaining how the movie below "
        "satisfies a group of friends watching together (e.g. 'Everyone gets something: ...').\n"
        "STRICT RULES:\n"
        "- Mention each friend by name.\n"
        "- Use ONLY facts explicitly present in the metadata below.\n"
        "- Do NOT invent plot details or actors.\n\n"
        f"Friends' requests: {req_summary}\n"
        f"Title: {movie.get('title', '')}\n"
        f"Year: {movie.get('release_year', '')}\n"
        f"Genres: {movie.get('genres', '')}\n"
        f"Overview: {movie.get('overview', '')}\n"
    )
    try:
        response = model.generate_content(prompt)
        explanation = response.text.strip().replace("\n", " ")
        if not explanation:
            explanation = fallback
    except Exception:
        explanation = fallback

    cache[cache_key] = explanation
    _save_explanation_cache(cache)
    return explanation
