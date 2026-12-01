"""Unit tests for src/ranking.py."""

import numpy as np
import pandas as pd

from src.ranking import (
    RankingWeights,
    compute_genre_keyword_overlap,
    compute_weighted_ratings,
    filter_candidates,
    rank_candidates,
)


def _sample_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "id": 1,
                "title": "Interstellar",
                "original_language": "en",
                "release_year": 2014,
                "vote_average": 8.4,
                "vote_count": 25000,
                "genres": "Adventure, Drama, Science Fiction",
                "keywords": "space, black hole, time travel",
            },
            {
                "id": 2,
                "title": "Low Vote Gem",
                "original_language": "en",
                "release_year": 2018,
                "vote_average": 8.5,
                "vote_count": 5,
                "genres": "Comedy",
                "keywords": "friends",
            },
            {
                "id": 3,
                "title": "3 Idiots",
                "original_language": "hi",
                "release_year": 2009,
                "vote_average": 6.0,
                "vote_count": 2000,
                "genres": "Comedy, Drama",
                "keywords": "college, friendship",
            },
        ]
    )


def test_weighted_rating_penalizes_low_vote_count():
    df = _sample_df()
    wr, norm = compute_weighted_ratings(df)
    assert wr.iloc[0] > wr.iloc[1]
    assert 0.0 <= norm.min() <= norm.max() <= 1.0


def test_genre_keyword_overlap():
    score = compute_genre_keyword_overlap(
        "light-hearted sci-fi about space",
        "Adventure, Science Fiction",
        "space, future",
    )
    assert score > 0.5
    zero = compute_genre_keyword_overlap("horror", "Comedy", "slapstick")
    assert zero == 0.0


def test_filter_candidates():
    df = _sample_df()
    idx = np.array([0, 1, 2])
    sims = np.array([0.9, 0.8, 0.7], dtype=np.float32)
    kept_idx, kept_sims = filter_candidates(
        df, idx, sims, language="hi", year_range=(2000, 2015)
    )
    assert list(kept_idx) == [2]
    assert len(kept_sims) == 1


def test_rank_candidates_hybrid_score():
    df = _sample_df()
    idx = np.array([0, 1, 2])
    sims = np.array([0.85, 0.86, 0.60], dtype=np.float32)
    ranked = rank_candidates(
        df,
        idx,
        sims,
        query="sci-fi space adventure",
        weights=RankingWeights(0.6, 0.2, 0.2),
        top_n=3,
    )
    assert ranked.iloc[0]["title"] == "Interstellar"
    assert set(["sim_score", "overlap_score", "rating_score", "final_score"]).issubset(
        ranked.columns
    )
