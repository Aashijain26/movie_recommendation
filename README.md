# 🎬 Movie Recommendation

A semantic, multilingual movie recommendation system built with **Sentence Transformers**, **FAISS**, **Hybrid Ranking**, **Google Gemini**, **TMDB API**, and **Streamlit**.  
Search across **6,051 movies** (English + Hindi, up to 2026) using natural-language queries, vague plot memories, or group preferences — complete with posters, regional streaming availability, score breakdowns, and grounded explanations.

---

##  Key Features

- ** Movie Recommendation (English & Hindi)**:
  - Uses `paraphrase-multilingual-MiniLM-L12-v2` + FAISS (`IndexFlatIP`) to understand natural-language queries in English and Hindi (including Devanagari script like *"रोमांटिक कॉमेडी फिल्म"*).
  - **Query Understanding & Reference Blending**: Extracts optional language, genre, year range, and `"like <movie>"` references (via Gemini API or rule-based fallback), blending reference movie embeddings into the search vector.
  - **Hybrid Ranking**: Combines Story & Vibe Match (semantic similarity), Genre & Tag Match (overlap), and Audience Rating (IMDB-style weighted rating), all adjustable via plain-English sidebar sliders.
- ** Tip-of-the-Tongue (Plot Memory)**:
  - Dedicated mode for vague scene memories (e.g., *"a guy wakes up every day in the same day and relives it"*), using plot-first weights (`85%` plot similarity) and full plot overviews.
- ** Group Movie Night Mode**:
  - Lets 2–4 friends enter what they want to watch and finds the best compromise movie using **Fair Compromise** (maximizing the worst-case match so nobody is left out) or **Average Vibe**, with per-friend match percentages and a group compromise explanation.
- ** Posters, Streaming Availability & "More Like This"**:
  - Fetches and caches movie posters (with title/year search fallback and PIL placeholders) and regional streaming/rent providers (`IN`, `US`, `GB`, `CA`, `AU`) via TMDB Watch Providers API.
  - Supports one-click **"More like this"** item-to-item similarity and parallel API fetching for fast responses.
- ** Reproducible Evaluation**:
  - `src/evaluate.py` compares **TF-IDF**, **Embeddings-only**, and **Hybrid** across 20 diverse queries using Precision@5.

---

##  System Architecture

```mermaid
flowchart LR
    U["User Query (EN / HI)<br/>or Group Preferences"] --> QU["Query Understanding<br/>(Gemini / Rule-based)"]
    QU --> EMB["Multilingual Encoder<br/>(MiniLM-L12-v2)"]
    QU -.->|"like <movie>"| BLEND["Reference Movie<br/>Embedding Blend"]
    EMB --> BLEND
    BLEND --> FAISS["FAISS IndexFlatIP<br/>(6,051 Movies)"]
    FAISS --> FILT["Metadata Filters<br/>(Language, Genre, Year)"]
    FILT --> RANK["Hybrid / Group Ranker"]
    RANK --> LLM["Grounded Explanations<br/>(Gemini / Template)"]
    RANK --> TMDB["TMDB Posters &<br/>Watch Providers"]
    LLM --> UI["Streamlit Card UI"]
    TMDB --> UI
```

---

## 📁 Project Structure

```
movie/
├── app.py                     # Streamlit web application (3 modes)
├── src/
│   ├── data_prep.py           # Clean & merge TMDB 5000 + extra/Kaggle CSVs
│   ├── fetch_extra_movies.py  # Fetch Hindi & recent (2018+) movies via TMDB API
│   ├── embeddings.py          # Generate & cache MiniLM embeddings + FAISS index
│   ├── search.py              # FAISS retrieval, title lookup, embedding blending
│   ├── ranking.py             # Weighted ratings, overlap & hybrid scoring
│   ├── group.py               # Group Movie Night minimax & average ranking
│   ├── llm.py                 # Query parsing & grounded single/group explanations
│   ├── posters.py             # TMDB poster API + title fallback + PIL placeholder
│   ├── providers.py           # TMDB Watch Providers (streaming/rent by region)
│   └── evaluate.py            # 3-method Precision@5 evaluation pipeline
├── tests/                     # pytest unit tests (data_prep, ranking, group, providers)
├── data/                      # TMDB 5000 CSVs, tmdb_extra_movies.csv, movies_clean.csv
├── models/                    # Cached embeddings, FAISS index, API caches
├── outputs/                   # eval_queries.csv, labeling_sheet.csv, charts
├── .streamlit/config.toml
├── requirements.txt
├── .env.example
└── .gitignore
```

---

## Setup & Run Locally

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

3. **Prepare the dataset (and optionally fetch extra Hindi/recent movies)**
   ```bash
   python -m src.fetch_extra_movies   # optional: requires TMDB_API_KEY
   python -m src.data_prep            # merges TMDB 5000 + any extra/Kaggle CSVs in data/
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

##  Limitations & Future Work

- **Dataset Coverage**: Covers 6,051 movies (TMDB 5000 + 1,270 Hindi and post-2017 English films); regional non-Hindi Indian cinema can be expanded further by dropping any Kaggle CSV into `data/` and re-running `data_prep` + `embeddings`.
- **Stateless Sessions**: Recommendations do not persist a long-term user watch history across sessions.
- **Future Work**:
  - Add a **Movie Taste Profile** dashboard powered by user feedback (like/dislike) and persistent user embeddings.
  - Add **voice query input** using Whisper.
```
