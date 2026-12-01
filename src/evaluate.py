"""Evaluation pipeline comparing TF-IDF, Embeddings-only, and Hybrid ranking.

Step 1 (generate labeling sheet):
    python -m src.evaluate --generate

Step 2 (after manually filling the `relevant` column with 0 or 1):
    python -m src.evaluate --score
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.data_prep import CLEAN_DATA_PATH, run_data_prep
from src.embeddings import (
    encode_query,
    load_embedding_model,
    load_embeddings_and_index,
)
from src.llm import parse_query
from src.ranking import RankingWeights, compute_weighted_ratings, rank_candidates
from src.search import blend_query_with_movie, find_movie_index, semantic_search

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
EVAL_QUERIES_PATH = OUTPUTS_DIR / "eval_queries.csv"
LABELING_SHEET_PATH = OUTPUTS_DIR / "labeling_sheet.csv"
RESULTS_CSV_PATH = OUTPUTS_DIR / "eval_results.csv"
RESULTS_CHART_PATH = OUTPUTS_DIR / "precision_at_5.png"

DIVERSE_EVAL_QUERIES = [
    {"query_id": 1, "query": "light-hearted sci-fi like Interstellar", "category": "hybrid_ref"},
    {"query_id": 2, "query": "dark sci-fi with a mind-bending twist", "category": "semantic"},
    {"query_id": 3, "query": "feel-good Hindi movie like 3 Idiots", "category": "multilingual_ref"},
    {"query_id": 4, "query": "animated family adventure about friendship", "category": "semantic"},
    {"query_id": 5, "query": "gritty crime thriller set in a big city", "category": "semantic"},
    {"query_id": 6, "query": "romantic comedy with witty dialogue", "category": "genre"},
    {"query_id": 7, "query": "epic fantasy war with dragons and magic", "category": "semantic"},
    {"query_id": 8, "query": "inspiring sports drama based on true events", "category": "semantic"},
    {"query_id": 9, "query": "psychological horror in an isolated place", "category": "semantic"},
    {"query_id": 10, "query": "heist movie like Inception", "category": "hybrid_ref"},
    {"query_id": 11, "query": "coming of age high school comedy", "category": "genre"},
    {"query_id": 12, "query": "space survival mission gone wrong", "category": "semantic"},
    {"query_id": 13, "query": "historical war drama about World War II", "category": "genre"},
    {"query_id": 14, "query": "superhero origin story with humor", "category": "semantic"},
    {"query_id": 15, "query": "mystery detective solving a serial murder", "category": "semantic"},
    {"query_id": 16, "query": "time travel romance", "category": "semantic"},
    {"query_id": 17, "query": "post apocalyptic survival father and child", "category": "semantic"},
    {"query_id": 18, "query": "रोमांटिक कॉमेडी फिल्म", "category": "hindi"},
    {"query_id": 19, "query": "अंतरिक्ष और समय यात्रा की विज्ञान कथा", "category": "hindi"},
    {"query_id": 20, "query": "musical drama about chasing dreams", "category": "semantic"},
]


def save_eval_queries(path: Path = EVAL_QUERIES_PATH) -> pd.DataFrame:
    """Create eval_queries.csv with 20 diverse queries."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(DIVERSE_EVAL_QUERIES)
    df.to_csv(path, index=False)
    return df


def _tfidf_top_k(
    vectorizer: TfidfVectorizer,
    tfidf_matrix,
    df: pd.DataFrame,
    query: str,
    top_k: int = 5,
) -> list[tuple[int, float]]:
    q_vec = vectorizer.transform([query])
    sims = cosine_similarity(q_vec, tfidf_matrix).flatten()
    top_indices = np.argsort(sims)[::-1][:top_k]
    return [(int(i), float(sims[i])) for i in top_indices]


def generate_labeling_sheet(
    queries_path: Path = EVAL_QUERIES_PATH,
    output_path: Path = LABELING_SHEET_PATH,
) -> pd.DataFrame:
    """Run all 3 methods on the 20 queries and export labeling_sheet.csv."""
    if not CLEAN_DATA_PATH.exists():
        df = run_data_prep()
    else:
        df = pd.read_csv(CLEAN_DATA_PATH)

    queries_df = save_eval_queries(queries_path)
    _, norm_ratings = compute_weighted_ratings(df)

    # Method 1: TF-IDF baseline
    vectorizer = TfidfVectorizer(stop_words="english")
    tfidf_matrix = vectorizer.fit_transform(df["combined_text"].fillna("").astype(str))

    # Method 2 & 3: Multilingual embeddings + FAISS
    model = load_embedding_model()
    embeddings, index = load_embeddings_and_index()

    rows: list[dict] = []
    for _, q_row in queries_df.iterrows():
        qid = int(q_row["query_id"])
        query = str(q_row["query"])

        # (a) TF-IDF
        for rank, (idx, score) in enumerate(
            _tfidf_top_k(vectorizer, tfidf_matrix, df, query, top_k=5), start=1
        ):
            m = df.iloc[idx]
            rows.append(
                {
                    "query_id": qid,
                    "query": query,
                    "method": "tfidf",
                    "rank": rank,
                    "movie_id": int(m["id"]),
                    "title": m["title"],
                    "genres": m["genres"],
                    "score": round(score, 4),
                    "relevant": "",
                }
            )

        # (b) Embeddings only
        q_vec = encode_query(query, model)
        cand_idx, cand_sims = semantic_search(q_vec, index, top_k=50)
        for rank, (idx, sim) in enumerate(zip(cand_idx[:5], cand_sims[:5]), start=1):
            m = df.iloc[int(idx)]
            rows.append(
                {
                    "query_id": qid,
                    "query": query,
                    "method": "embeddings_only",
                    "rank": rank,
                    "movie_id": int(m["id"]),
                    "title": m["title"],
                    "genres": m["genres"],
                    "score": round(float(sim), 4),
                    "relevant": "",
                }
            )

        # (c) Hybrid (query understanding + ref blending + hybrid ranking)
        parsed = parse_query(query)
        hyb_vec = q_vec
        if parsed.reference_movie:
            ref_idx = find_movie_index(df, parsed.reference_movie)
            if ref_idx is not None:
                hyb_vec = blend_query_with_movie(q_vec, embeddings[ref_idx])
        hyb_idx, hyb_sims = semantic_search(hyb_vec, index, top_k=50)
        ranked = rank_candidates(
            df,
            hyb_idx,
            hyb_sims,
            query=query,
            weights=RankingWeights(0.6, 0.2, 0.2),
            extra_genres=parsed.genres,
            top_n=5,
            norm_ratings=norm_ratings,
        )
        for rank, (_, m) in enumerate(ranked.iterrows(), start=1):
            rows.append(
                {
                    "query_id": qid,
                    "query": query,
                    "method": "hybrid",
                    "rank": rank,
                    "movie_id": int(m["id"]),
                    "title": m["title"],
                    "genres": m["genres"],
                    "score": float(m["final_score"]),
                    "relevant": "",
                }
            )

    sheet = pd.DataFrame(rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.to_csv(output_path, index=False)
    print(f"Generated {len(sheet)} rows in {output_path}. Please fill the 'relevant' column (0/1).")
    return sheet


def score_labeling_sheet(
    sheet_path: Path = LABELING_SHEET_PATH,
    results_csv: Path = RESULTS_CSV_PATH,
    chart_path: Path = RESULTS_CHART_PATH,
) -> pd.DataFrame:
    """Compute Precision@5 per method from manually labeled labeling_sheet.csv."""
    if not sheet_path.exists():
        raise FileNotFoundError(f"Labeling sheet not found at {sheet_path}. Run with --generate first.")

    df = pd.read_csv(sheet_path)
    labeled = df.dropna(subset=["relevant"]).copy()
    labeled = labeled[labeled["relevant"].astype(str).str.strip() != ""]
    if labeled.empty:
        raise ValueError(
            "No labels found in 'relevant' column. Fill 'relevant' with 0 or 1 in "
            f"{sheet_path} before running --score."
        )

    labeled["relevant"] = pd.to_numeric(labeled["relevant"], errors="coerce")
    labeled = labeled.dropna(subset=["relevant"])

    per_query = (
        labeled.groupby(["method", "query_id"])["relevant"]
        .mean()
        .reset_index(name="precision_at_5")
    )
    summary = (
        per_query.groupby("method")["precision_at_5"]
        .agg(["mean", "count"])
        .reset_index()
        .rename(columns={"mean": "precision_at_5", "count": "num_queries_labeled"})
    )
    order = ["tfidf", "embeddings_only", "hybrid"]
    summary["method"] = pd.Categorical(summary["method"], categories=order, ordered=True)
    summary = summary.sort_values("method").reset_index(drop=True)

    results_csv.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(results_csv, index=False)

    # Bar chart
    fig, ax = plt.subplots(figsize=(7, 4.2))
    labels = [
        {"tfidf": "TF-IDF Baseline", "embeddings_only": "Embeddings Only", "hybrid": "Hybrid (Ours)"}.get(
            str(m), str(m)
        )
        for m in summary["method"]
    ]
    colors = ["#94a3b8", "#60a5fa", "#4f46e5"]
    bars = ax.bar(labels, summary["precision_at_5"], color=colors[: len(labels)], width=0.5)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Precision@5")
    ax.set_title("Movie Recommender Evaluation (Precision@5)")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    for bar, val in zip(bars, summary["precision_at_5"]):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.02,
            f"{val:.3f}",
            ha="center",
            va="bottom",
            fontweight="bold",
        )
    plt.tight_layout()
    fig.savefig(chart_path, dpi=150)
    plt.close(fig)

    print(summary.to_string(index=False))
    print(f"\nSaved results table to {results_csv} and chart to {chart_path}.")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate movie recommender methods.")
    parser.add_argument("--generate", action="store_true", help="Generate eval_queries.csv and labeling_sheet.csv")
    parser.add_argument("--score", action="store_true", help="Compute Precision@5 from labeled labeling_sheet.csv")
    args = parser.parse_args()

    if args.score:
        score_labeling_sheet()
    else:
        generate_labeling_sheet()


if __name__ == "__main__":
    main()
