"""Semantic search and item-to-item similarity via FAISS."""

from __future__ import annotations

import faiss
import numpy as np
import pandas as pd


def normalize_vector(vec: np.ndarray) -> np.ndarray:
    """L2-normalize a 1D float32 vector safely."""
    vec = vec.astype(np.float32)
    norm = float(np.linalg.norm(vec))
    if norm == 0.0:
        return vec
    return vec / norm


def blend_query_with_movie(
    query_vec: np.ndarray, movie_vec: np.ndarray, movie_weight: float = 0.35
) -> np.ndarray:
    """Blend a text query embedding with a reference movie embedding."""
    q = normalize_vector(query_vec)
    m = normalize_vector(movie_vec)
    blended = (1.0 - movie_weight) * q + movie_weight * m
    return normalize_vector(blended)


def find_movie_index(df: pd.DataFrame, title_query: str) -> int | None:
    """Find the best matching DataFrame row index for a movie title."""
    if not title_query or not title_query.strip():
        return None
    needle = title_query.strip().lower()
    titles_lower = df["title"].fillna("").astype(str).str.lower()

    # Exact match first
    exact = df.index[titles_lower == needle]
    if len(exact) > 0:
        return int(exact[0])

    # Substring match fallback (prefer higher popularity)
    contains = df[titles_lower.str.contains(needle, regex=False, na=False)]
    if not contains.empty:
        best = contains.sort_values("popularity", ascending=False).index[0]
        return int(best)

    return None


def semantic_search(
    query_vec: np.ndarray, index: faiss.IndexFlatIP, top_k: int = 50
) -> tuple[np.ndarray, np.ndarray]:
    """Return top_k (indices, cosine_similarities) from the FAISS index."""
    q = normalize_vector(query_vec).reshape(1, -1)
    k = min(top_k, index.ntotal)
    scores, indices = index.search(q, k)
    return indices[0], scores[0]


def similar_movies_by_index(
    movie_idx: int,
    embeddings: np.ndarray,
    index: faiss.IndexFlatIP,
    top_k: int = 20,
) -> tuple[np.ndarray, np.ndarray]:
    """Find movies most similar to the given movie_idx (excluding itself)."""
    movie_vec = embeddings[movie_idx]
    indices, scores = semantic_search(movie_vec, index, top_k=top_k + 1)
    mask = indices != movie_idx
    return indices[mask][:top_k], scores[mask][:top_k]
