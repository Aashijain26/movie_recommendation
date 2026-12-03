"""Group Movie Night recommendation logic.

Combines multiple friends' natural-language preferences using either
Fair Compromise (best worst-case / minimax satisfaction) or Average Vibe.
"""

from __future__ import annotations

import faiss
import numpy as np
import pandas as pd

from src.ranking import compute_weighted_ratings, filter_candidates
from src.search import normalize_vector, semantic_search


def rank_group_candidates(
    df: pd.DataFrame,
    embeddings: np.ndarray,
    index: faiss.IndexFlatIP,
    friend_queries: list[tuple[str, str, np.ndarray]],
    mode: str = "fair",
    language: str | None = None,
    genres: list[str] | None = None,
    year_range: tuple[int, int] | None = None,
    top_n: int = 5,
    norm_ratings: pd.Series | None = None,
) -> pd.DataFrame:
    """Rank movies that best satisfy all friends in `friend_queries`.

    Args:
        friend_queries: List of (friend_name, query_text, normalized_query_vec).
        mode: "fair" (prioritizes worst-case friend score) or "average".
    """
    if not friend_queries:
        return pd.DataFrame()

    if norm_ratings is None:
        _, norm_ratings = compute_weighted_ratings(df)

    # Average vector for fast FAISS candidate retrieval
    avg_vec = normalize_vector(
        np.mean([vec for _, _, vec in friend_queries], axis=0)
    )
    has_filters = bool(language or genres or year_range)
    pool_k = len(df) if language else (400 if has_filters else 200)
    cand_idx, cand_sims = semantic_search(avg_vec, index, top_k=pool_k)

    if has_filters:
        cand_idx, cand_sims = filter_candidates(
            df,
            cand_idx,
            cand_sims,
            language=language,
            genres=genres,
            year_range=year_range,
        )

    if len(cand_idx) == 0:
        return pd.DataFrame()

    records: list[dict] = []
    for idx in cand_idx[:150]:
        idx_int = int(idx)
        movie_vec = embeddings[idx_int]
        friend_scores: dict[str, float] = {}
        sims: list[float] = []

        for name, _, q_vec in friend_queries:
            sim = float(np.clip(np.dot(movie_vec, normalize_vector(q_vec)), 0.0, 1.0))
            friend_scores[name] = round(sim, 4)
            sims.append(sim)

        avg_sim = float(np.mean(sims))
        min_sim = float(np.min(sims))
        rating_score = float(norm_ratings.iloc[idx_int])

        if mode == "average":
            group_score = 0.85 * avg_sim + 0.15 * rating_score
        else:
            # Fair minimax: reward the lowest-scoring friend so nobody is left out
            group_score = 0.65 * min_sim + 0.25 * avg_sim + 0.10 * rating_score

        rec = df.iloc[idx_int].to_dict()
        rec["df_index"] = idx_int
        rec["friend_scores"] = friend_scores
        rec["min_sim"] = round(min_sim, 4)
        rec["avg_sim"] = round(avg_sim, 4)
        rec["rating_score"] = round(rating_score, 4)
        rec["group_score"] = round(group_score, 4)
        records.append(rec)

    ranked = (
        pd.DataFrame(records)
        .sort_values("group_score", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )
    return ranked
