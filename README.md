# 🎬 Conversational Movie Recommender

A semantic, multilingual movie recommendation system built with **Sentence Transformers**, **FAISS**, **Hybrid Ranking**, **Google Gemini**, and **Streamlit**.  
Ask in **English or Hindi** (e.g., *"light-hearted sci-fi like Interstellar"*, *"feel-good Hindi movie like 3 Idiots"*, or *"रोमांटिक कॉमेडी फिल्म"*) and receive ranked recommendations with posters, score breakdowns, and grounded one-sentence explanations.

---

## ✨ Key Features

- **Multilingual Semantic Search**: Uses `paraphrase-multilingual-MiniLM-L12-v2` + FAISS (`IndexFlatIP`) to retrieve the top 50 semantic candidates across English and Hindi queries.
- **Query Understanding & Reference Blending**: Extracts optional language, genre, year range, and `"like <movie>"` references (via Gemini API or rule-based fallback), blending reference movie embeddings into the search vector.
- **Hybrid Ranking**: Combines semantic similarity, genre/keyword overlap, and IMDB-style weighted ratings (`0.6 / 0.2 / 0.2` default, adjustable via sidebar sliders).
- **Grounded LLM Explanations**: Generates a concise, factual `"Why this movie?"` explanation per recommendation using Gemini API (with a template fallback when no key is set), cached on disk.
- **TMDB Posters + Streaming Availability + "More Like This"**: Fetches and caches movie posters and regional streaming/rent providers (Netflix, Prime Video, Hotstar, etc.) via TMDB API and supports one-click item-to-item similarity.
- **Reproducible Evaluation**: `src/evaluate.py` compares **TF-IDF**, **Embeddings-only**, and **Hybrid** across 20 diverse queries using Precision@5.

---

## 🏗️ System Architecture

```mermaid
flowchart LR
    U["User Query (EN / HI)"] --> QU["Query Understanding<br/>(Gemini / Rule-based)"]
    QU --> EMB["Multilingual Encoder<br/>(MiniLM-L12-v2)"]
    QU -.->|"like <movie>"| BLEND["Reference Movie<br/>Embedding Blend"]
    EMB --> BLEND
    BLEND --> FAISS["FAISS IndexFlatIP<br/>(Top 50 Candidates)"]
    FAISS --> FILT["Metadata Filters<br/>(Language, Genre, Year)"]
    FILT --> RANK["Hybrid Ranker<br/>(0.6 Sim + 0.2 Overlap + 0.2 Rating)"]
    RANK --> LLM["Grounded Explanations<br/>(Gemini / Template)"]
    RANK --> TMDB["Poster Fetcher<br/>(TMDB API / Placeholder)"]
    LLM --> UI["Streamlit Card UI"]
    TMDB --> UI
```

---

## 📁 Project Structure

```
movie/
├── app.py                  # Streamlit web application
├── src/
│   ├── data_prep.py        # Clean & merge TMDB 5000 movies + credits
│   ├── embeddings.py       # Generate & cache MiniLM embeddings + FAISS index
│   ├── search.py           # FAISS retrieval, title lookup, embedding blending
│   ├── ranking.py          # Weighted ratings, overlap & hybrid scoring
│   ├── llm.py              # Query parsing & grounded explanations
│   ├── posters.py          # TMDB poster API + PIL placeholder fallback
│   ├── providers.py        # TMDB Watch Providers (streaming/rent by region)
│   └── evaluate.py         # 3-method Precision@5 evaluation pipeline
├── tests/                  # pytest unit tests for data_prep and ranking
├── data/                   # Raw TMDB CSVs & cleaned movies_clean.csv
├── models/                 # Cached embeddings, FAISS index, API caches
├── outputs/                # eval_queries.csv, labeling_sheet.csv, charts
├── requirements.txt
├── .env.example
└── .gitignore
```

---

## 🚀 Setup & Run Locally

1. **Create a virtual environment and install dependencies**
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   ```

2. **Configure API keys (optional — fallbacks work without keys)**
   ```bash
   cp .env.example .env
   # Add GEMINI_API_KEY and TMDB_API_KEY to .env
   ```

3. **Prepare the dataset**
   *(The TMDB 5000 CSVs are in `data/`. If missing, download `tmdb-movie-metadata` from Kaggle and place `tmdb_5000_movies.csv` and `tmdb_5000_credits.csv` in `data/`.)*
   ```bash
   python -m src.data_prep
   ```

4. **Build embeddings and FAISS index (cached to `models/`)**
   ```bash
   python -m src.embeddings
   ```

5. **Run the Streamlit app**
   ```bash
   streamlit run app.py
   ```

6. **Run unit tests**
   ```bash
   pytest -v
   ```

---

## 📸 Screenshots

> *Add your screenshots in `outputs/screenshots/` after running the app:*
> - `search_page.png` — Main search bar and example query buttons
> - `results_cards.png` — Ranked movie cards with posters, explanations, and score breakdown
> - `sidebar_weights.png` — Filters and hybrid weight sliders
> - `hindi_query.png` — Hindi natural-language query results

---

## 📊 Evaluation Method

We compare three retrieval/ranking methods across **20 diverse queries** (`outputs/eval_queries.csv`):
1. **TF-IDF Baseline** (cosine similarity on `combined_text`)
2. **Embeddings Only** (`paraphrase-multilingual-MiniLM-L12-v2` + FAISS)
3. **Hybrid (Ours)** (query understanding + reference blending + hybrid ranking)

**Steps to run:**
```bash
# 1. Generate top-5 predictions per method into outputs/labeling_sheet.csv
python -m src.evaluate --generate

# 2. Manually fill the 'relevant' column (0 or 1) in outputs/labeling_sheet.csv

# 3. Compute Precision@5, save outputs/eval_results.csv and outputs/precision_at_5.png
python -m src.evaluate --score
```

---

## ☁️ Deployment (Streamlit Community Cloud / Hugging Face Spaces)

- **Streamlit Community Cloud**: Push this repo to GitHub, add `GEMINI_API_KEY` and `TMDB_API_KEY` in **App Settings → Secrets**, and set the main file to `app.py`.
- **Hugging Face Spaces**: Create a Streamlit Space, upload the repo, and set the API keys in **Settings → Variables and secrets**.
- **Size Note**: `data/tmdb_5000_credits.csv` is ~40 MB and `models/` (`movie_embeddings.npy` + `faiss_index.bin`) is ~15 MB total — both fit comfortably within GitHub's 100 MB file limit. Alternatively, you can omit `tmdb_5000_credits.csv` once `data/movies_clean.csv` (~4 MB) is generated.

---

## ⚠️ Limitations & Future Work

- **Dataset Coverage**: Limited to the TMDB 5000 dataset (predominantly Hollywood films up to 2017, with a small set of Hindi titles).
- **No Personalization History**: Stateless per-query recommendations without user watch history.
- **Future Work**:
  - Expand with a larger Indian/regional cinema dataset and streaming availability (JustWatch/TMDB watch providers).
  - Add voice query input using Whisper.
  - Add thumbs-up/down feedback to personalize hybrid weights per user.
