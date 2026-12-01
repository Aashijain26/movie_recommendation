"""Multilingual sentence embedding generation and FAISS index management.

Encodes all cleaned movies using `paraphrase-multilingual-MiniLM-L12-v2`
and caches normalized embeddings + a FAISS IndexFlatIP to `models/`.

Run directly:
    python -m src.embeddings
"""

from __future__ import annotations

import os
import time
from pathlib import Path

# Prevent macOS arm64 OpenMP / tokenizer deadlocks & segfaults between torch and faiss
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import faiss
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

from src.data_prep import CLEAN_DATA_PATH, run_data_prep

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
EMBEDDINGS_PATH = MODELS_DIR / "movie_embeddings.npy"
FAISS_INDEX_PATH = MODELS_DIR / "faiss_index.bin"
MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"


def load_embedding_model(model_name: str = MODEL_NAME) -> SentenceTransformer:
    """Load the SentenceTransformer model, preferring local cache first."""
    try:
        return SentenceTransformer(model_name, local_files_only=True)
    except Exception:
        return SentenceTransformer(model_name)


def build_and_save_embeddings(
    clean_data_path: Path = CLEAN_DATA_PATH,
    embeddings_path: Path = EMBEDDINGS_PATH,
    index_path: Path = FAISS_INDEX_PATH,
    model_name: str = MODEL_NAME,
    batch_size: int = 64,
) -> tuple[np.ndarray, faiss.IndexFlatIP]:
    """Compute normalized embeddings for all movies and save FAISS index to disk."""
    if not clean_data_path.exists():
        df = run_data_prep()
    else:
        df = pd.read_csv(clean_data_path)

    texts = df["combined_text"].fillna("").astype(str).tolist()
    model = load_embedding_model(model_name)

    start = time.perf_counter()
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    ).astype(np.float32)
    elapsed = time.perf_counter() - start

    # Inner product on L2-normalized vectors equals cosine similarity
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)

    embeddings_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(embeddings_path, embeddings)
    faiss.write_index(index, str(index_path))

    print(
        f"Encoded {len(texts)} movies (dim={dim}) in {elapsed:.1f}s. "
        f"Saved embeddings to {embeddings_path} and FAISS index to {index_path}."
    )
    return embeddings, index


def load_embeddings_and_index(
    embeddings_path: Path = EMBEDDINGS_PATH,
    index_path: Path = FAISS_INDEX_PATH,
) -> tuple[np.ndarray, faiss.IndexFlatIP]:
    """Load cached embeddings and FAISS index from disk (building if missing)."""
    if not embeddings_path.exists() or not index_path.exists():
        return build_and_save_embeddings(
            embeddings_path=embeddings_path, index_path=index_path
        )
    embeddings = np.load(embeddings_path).astype(np.float32)
    index = faiss.read_index(str(index_path))
    return embeddings, index


def encode_query(query: str, model: SentenceTransformer) -> np.ndarray:
    """Encode a natural-language query into a normalized float32 vector."""
    vec = model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True,
    ).astype(np.float32)
    return vec[0]


if __name__ == "__main__":
    build_and_save_embeddings()
