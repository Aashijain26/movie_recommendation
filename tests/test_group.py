"""Unit tests for src/group.py."""

import faiss
import numpy as np
import pandas as pd

from src.group import rank_group_candidates


def test_rank_group_candidates_fair_mode_prefers_compromise():
    df = pd.DataFrame(
        [
            {
                "id": 1,
                "title": "Pure Sci-Fi",
                "original_language": "en",
                "release_year": 2020,
                "vote_average": 8.0,
                "vote_count": 5000,
                "genres": "Science Fiction",
            },
            {
                "id": 2,
                "title": "Balanced Sci-Fi Comedy Thriller",
                "original_language": "en",
                "release_year": 2021,
                "vote_average": 7.8,
                "vote_count": 4000,
                "genres": "Science Fiction, Comedy, Thriller",
            },
        ]
    )
    # 2D unit vectors: movie 0 is [1, 0] (great for friend A, 0 for friend B)
    # movie 1 is [0.707, 0.707] (good for both!)
    embeddings = np.array(
        [[1.0, 0.0], [0.70710677, 0.70710677]], dtype=np.float32
    )
    index = faiss.IndexFlatIP(2)
    index.add(embeddings)

    friend_queries = [
        ("Aman", "sci-fi", np.array([1.0, 0.0], dtype=np.float32)),
        ("Riya", "comedy", np.array([0.0, 1.0], dtype=np.float32)),
    ]

    ranked = rank_group_candidates(
        df, embeddings, index, friend_queries, mode="fair", top_n=2
    )
    assert ranked.iloc[0]["title"] == "Balanced Sci-Fi Comedy Thriller"
    assert set(ranked.iloc[0]["friend_scores"].keys()) == {"Aman", "Riya"}
