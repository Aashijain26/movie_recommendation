"""Hybrid ranking logic combining semantic similarity, genre/keyword overlap,
and IMDB-style weighted ratings.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

GENRE_ALIASES: dict[str, str] = {
    "sci-fi": "science fiction",
    "scifi": "science fiction",
    "rom-com": "romance comedy",
    "romcom": "romance comedy",
    "animated": "animation",
    "anime": "animation",
    "doc": "documentary",
    "biopic": "history drama",
    "suspense": "thriller",
    "funny": "comedy",
    "scary": "horror",
    "romantic": "romance",
    "musical": "music",
}

STOPWORDS = {
    "a", "an", "the", "and", "or", "with", "for", "of", "in", "on", "to",
    "like", "movie", "movies", "film", "films", "show", "me", "something",
    "about", "good", "best", "top", "watch", "want", "find", "that", "is",
}


@dataclass
class RankingWeights:
    """Weights for the three hybrid scoring components."""

    similarity: float = 0.6
    overlap: float = 0.2
    rating: float = 0.2

    def normalized(self) -> tuple[float, float, float]:
        total = self.similarity + self.overlap + self.rating
        if total <= 0:
            return (0.6, 0.2, 0.2)
        return (
            self.similarity / total,
            self.overlap / total,
            self.rating / total,
        )


def compute_weighted_ratings(
    df: pd.DataFrame, quantile: float = 0.6
) -> tuple[pd.Series, pd.Series]:
    """Compute IMDB-style weighted rating and [0, 1] min-max normalized rating.

    WR = (v / (v + m)) * R + (m / (v + m)) * C
    """
    if df.empty:
        empty = pd.Series(dtype=float)
        return empty, empty

    r = pd.to_numeric(df["vote_average"], errors="coerce").fillna(0.0)
    v = pd.to_numeric(df["vote_count"], errors="coerce").fillna(0.0)
    c = float(r.mean())
    m = float(v.quantile(quantile))
    if m <= 0:
        m = 1.0

    wr = (v / (v + m)) * r + (m / (v + m)) * c
    wr_min = float(wr.min())
    wr_max = float(wr.max())
    if wr_max - wr_min > 1e-9:
        norm_wr = ((wr - wr_min) / (wr_max - wr_min)).clip(0.0, 1.0)
    else:
        norm_wr = pd.Series(0.5, index=df.index, dtype=float)
    return wr, norm_wr


def _tokenize_query(query: str, extra_genres: list[str] | None = None) -> set[str]:
    """Extract meaningful lowercase tokens from query and optional genres."""
    text = query.lower()
    for alias, expansion in GENRE_ALIASES.items():
        if alias in text:
            text = f"{text} {expansion}"
    tokens = set(re.findall(r"[a-z0-9]+", text)) - STOPWORDS
    if extra_genres:
        for g in extra_genres:
            tokens.update(re.findall(r"[a-z0-9]+", g.lower()))
    return tokens


def compute_genre_keyword_overlap(
    query: str,
    movie_genres: str,
    movie_keywords: str,
    extra_genres: list[str] | None = None,
) -> float:
    """Compute a [0, 1] overlap score between query terms and movie genres/keywords."""
    query_tokens = _tokenize_query(query, extra_genres=extra_genres)
    if not query_tokens:
        return 0.0

    genre_list = [g.strip().lower() for g in str(movie_genres).split(",") if g.strip()]
    keyword_list = [k.strip().lower() for k in str(movie_keywords).split(",") if k.strip()]

    genre_tokens = set()
    for g in genre_list:
        genre_tokens.update(re.findall(r"[a-z0-9]+", g))

    keyword_tokens = set()
    for k in keyword_list:
        keyword_tokens.update(re.findall(r"[a-z0-9]+", k))

    genre_hits = len(query_tokens & genre_tokens)
    keyword_hits = len(query_tokens & keyword_tokens)

    # Weight genre matches higher than keyword matches, cap at 1.0
    raw_score = 0.45 * genre_hits + 0.25 * keyword_hits
    return float(min(1.0, raw_score))


def filter_candidates(
    df: pd.DataFrame,
    candidate_indices: np.ndarray,
    candidate_sims: np.ndarray,
    language: str | None = None,
    genres: list[str] | None = None,
    year_range: tuple[int, int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Filter FAISS candidate indices by language, genres, and release year."""
    kept_idx: list[int] = []
    kept_sim: list[float] = []

    req_genres = {g.strip().lower() for g in genres} if genres else set()
    lang_filter = language.strip().lower() if language and language.lower() != "all" else None

    for idx, sim in zip(candidate_indices, candidate_sims):
        if idx < 0 or idx >= len(df):
            continue
        row = df.iloc[int(idx)]

        if lang_filter and str(row.get("original_language", "")).lower() != lang_filter:
            continue

        if year_range is not None:
            yr = int(row.get("release_year", 0) or 0)
            if yr > 0 and (yr < year_range[0] or yr > year_range[1]):
                continue

        if req_genres:
            row_genres = {
                g.strip().lower()
                for g in str(row.get("genres", "")).split(",")
                if g.strip()
            }
            if not (row_genres & req_genres):
                continue

        kept_idx.append(int(idx))
        kept_sim.append(float(sim))

    return np.array(kept_idx, dtype=int), np.array(kept_sim, dtype=np.float32)


def rank_candidates(
    df: pd.DataFrame,
    candidate_indices: np.ndarray,
    candidate_sims: np.ndarray,
    query: str,
    weights: RankingWeights | None = None,
    extra_genres: list[str] | None = None,
    top_n: int = 5,
    norm_ratings: pd.Series | None = None,
) -> pd.DataFrame:
    """Rank candidate movies using the hybrid score formula.

    final_score = w1 * embedding_similarity + w2 * overlap + w3 * norm_rating
    """
    if len(candidate_indices) == 0:
        return pd.DataFrame()

    weights = weights or RankingWeights()
    w1, w2, w3 = weights.normalized()

    if norm_ratings is None:
        _, norm_ratings = compute_weighted_ratings(df)

    records: list[dict] = []
    for idx, sim in zip(candidate_indices, candidate_sims):
        idx_int = int(idx)
        row = df.iloc[idx_int]
        sim_score = float(np.clip(sim, 0.0, 1.0))
        overlap_score = compute_genre_keyword_overlap(
            query=query,
            movie_genres=str(row.get("genres", "")),
            movie_keywords=str(row.get("keywords", "")),
            extra_genres=extra_genres,
        )
        rating_score = float(norm_ratings.iloc[idx_int])
        final_score = w1 * sim_score + w2 * overlap_score + w3 * rating_score

        rec = row.to_dict()
        rec["df_index"] = idx_int
        rec["sim_score"] = round(sim_score, 4)
        rec["overlap_score"] = round(overlap_score, 4)
        rec["rating_score"] = round(rating_score, 4)
        rec["final_score"] = round(final_score, 4)
        records.append(rec)

    ranked = pd.DataFrame(records)
    ranked = ranked.sort_values("final_score", ascending=False).head(top_n).reset_index(drop=True)
    return ranked
