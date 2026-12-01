"""Streamlit UI for the Conversational Movie Recommender."""

from __future__ import annotations

import os

# Prevent macOS arm64 OpenMP / tokenizer conflicts between PyTorch and FAISS
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from src.data_prep import CLEAN_DATA_PATH, run_data_prep
from src.embeddings import (
    encode_query,
    load_embedding_model,
    load_embeddings_and_index,
)
from src.llm import TMDB_GENRES, explain_recommendation, parse_query
from src.posters import get_poster_url, make_placeholder_poster
from src.ranking import (
    RankingWeights,
    compute_weighted_ratings,
    filter_candidates,
    rank_candidates,
)
from src.search import (
    blend_query_with_movie,
    find_movie_index,
    semantic_search,
    similar_movies_by_index,
)

load_dotenv()

st.set_page_config(
    page_title="Conversational Movie Recommender",
    page_icon="🎬",
    layout="wide",
)

EXAMPLE_QUERIES = [
    "light-hearted sci-fi like Interstellar",
    "feel-good Hindi movie like 3 Idiots",
    "dark sci-fi with a mind-bending twist",
    "animated family adventure about friendship",
    "रोमांटिक कॉमेडी फिल्म",
]


@st.cache_data(show_spinner=False)
def get_movies_df() -> tuple[pd.DataFrame, pd.Series]:
    """Load cleaned movie metadata and precomputed normalized ratings."""
    if not CLEAN_DATA_PATH.exists():
        df = run_data_prep()
    else:
        df = pd.read_csv(CLEAN_DATA_PATH)
    _, norm_ratings = compute_weighted_ratings(df)
    return df, norm_ratings


@st.cache_resource(show_spinner="Loading multilingual embedding model & FAISS index...")
def get_search_resources():
    """Load SentenceTransformer model, movie embeddings, and FAISS index."""
    model = load_embedding_model()
    embeddings, index = load_embeddings_and_index()
    return model, embeddings, index


def render_movie_card(row: pd.Series, query: str, idx_pos: int) -> None:
    """Render a single movie recommendation card with poster and explanation."""
    with st.container(border=True):
        col_poster, col_info = st.columns([1, 3.2], gap="medium")

        movie_id = int(row["id"])
        title = str(row["title"])
        year = int(row.get("release_year") or 0)
        year_display = f" ({year})" if year > 0 else ""
        genres = str(row.get("genres", ""))

        with col_poster:
            poster_url = get_poster_url(movie_id)
            if poster_url:
                st.image(poster_url, width="stretch")
            else:
                placeholder = make_placeholder_poster(title, year or "", genres)
                st.image(placeholder, width="stretch")

        with col_info:
            st.subheader(f"{idx_pos}. {title}{year_display}")
            rating = float(row.get("vote_average") or 0.0)
            votes = int(row.get("vote_count") or 0)
            lang = str(row.get("original_language", "en")).upper()
            st.caption(
                f"⭐ **{rating:.1f}/10** ({votes:,} votes)  •  🌐 {lang}  •  🎭 {genres or 'N/A'}"
            )

            director = str(row.get("director", "")).strip()
            cast = str(row.get("cast", "")).strip()
            credits_parts = []
            if director:
                credits_parts.append(f"**Director:** {director}")
            if cast:
                credits_parts.append(f"**Cast:** {cast}")
            if credits_parts:
                st.markdown(" | ".join(credits_parts))

            overview = str(row.get("overview", ""))
            snippet = overview[:240] + "..." if len(overview) > 240 else overview
            st.write(snippet)

            explanation = explain_recommendation(query, row.to_dict())
            st.info(f"**Why this movie?** {explanation}")

            c1, c2, c3, c4, c5 = st.columns([1, 1, 1, 1, 1.3])
            c1.metric("Final", f"{row['final_score']:.2f}")
            c2.metric("Semantic", f"{row['sim_score']:.2f}")
            c3.metric("Overlap", f"{row['overlap_score']:.2f}")
            c4.metric("Rating", f"{row['rating_score']:.2f}")
            with c5:
                st.write("")
                if st.button(
                    "More like this",
                    key=f"more_like_{movie_id}_{idx_pos}",
                    width="stretch",
                ):
                    st.session_state["more_like_idx"] = int(row["df_index"])
                    st.session_state["more_like_title"] = title
                    st.rerun()


def main() -> None:
    st.title("🎬 Conversational Movie Recommender")
    st.markdown(
        "Ask in **English or Hindi** — describe a mood, plot, or say *\"like Interstellar\"* "
        "to get semantically ranked movies with grounded explanations."
    )

    try:
        df, norm_ratings = get_movies_df()
        model, embeddings, index = get_search_resources()
    except Exception as exc:
        st.error(f"Failed to initialize dataset or search index: {exc}")
        st.stop()

    # Sidebar: Filters & Hybrid Weights
    with st.sidebar:
        st.header("🎛️ Filters & Weights")

        lang_options = ["All", "en", "hi", "fr", "es", "ja", "ko", "zh", "de"]
        selected_lang = st.selectbox("Language", options=lang_options, index=0)

        selected_genres = st.multiselect("Genres", options=TMDB_GENRES, default=[])

        valid_years = df[df["release_year"] > 0]["release_year"]
        min_yr = int(valid_years.min()) if not valid_years.empty else 1920
        max_yr = int(valid_years.max()) if not valid_years.empty else 2017
        selected_years = st.slider(
            "Release Year Range",
            min_value=min_yr,
            max_value=max_yr,
            value=(min_yr, max_yr),
        )

        st.divider()
        st.subheader("Hybrid Ranking Weights")
        w_sim = st.slider("Semantic Similarity", 0.0, 1.0, 0.60, 0.05)
        w_ov = st.slider("Genre / Keyword Overlap", 0.0, 1.0, 0.20, 0.05)
        w_rat = st.slider("Weighted Rating", 0.0, 1.0, 0.20, 0.05)

        st.divider()
        st.caption(
            f"LLM Explanations: {'✅ Gemini API' if os.getenv('GEMINI_API_KEY') else '📝 Template fallback'}"
        )
        st.caption(
            f"Posters: {'✅ TMDB API' if os.getenv('TMDB_API_KEY') else '🖼️ Placeholder fallback'}"
        )

    # Session state initialization
    if "query_text" not in st.session_state:
        st.session_state["query_text"] = ""
    if "more_like_idx" not in st.session_state:
        st.session_state["more_like_idx"] = None

    # Example query buttons
    st.caption("Try an example:")
    ex_cols = st.columns(len(EXAMPLE_QUERIES))
    for i, ex in enumerate(EXAMPLE_QUERIES):
        if ex_cols[i].button(ex, key=f"ex_{i}", width="stretch"):
            st.session_state["query_text"] = ex
            st.session_state["more_like_idx"] = None
            st.rerun()

    # Search bar
    with st.form("search_form", clear_on_submit=False):
        q_col, btn_col = st.columns([5, 1])
        query_input = q_col.text_input(
            "What are you in the mood to watch?",
            value=st.session_state["query_text"],
            placeholder="e.g., feel-good Hindi movie like 3 Idiots, or dark sci-fi with a twist",
            label_visibility="collapsed",
        )
        submitted = btn_col.form_submit_button("Recommend", type="primary", width="stretch")

    if submitted:
        st.session_state["query_text"] = query_input.strip()
        st.session_state["more_like_idx"] = None

    weights = RankingWeights(similarity=w_sim, overlap=w_ov, rating=w_rat)

    # Mode A: Item-to-item "More like this"
    if st.session_state.get("more_like_idx") is not None:
        ref_idx = int(st.session_state["more_like_idx"])
        ref_title = st.session_state.get("more_like_title", df.iloc[ref_idx]["title"])
        st.subheader(f"Movies similar to: {ref_title}")
        if st.button("← Back to text search"):
            st.session_state["more_like_idx"] = None
            st.rerun()

        with st.spinner("Finding similar movies..."):
            cand_idx, cand_sims = similar_movies_by_index(ref_idx, embeddings, index, top_k=50)
            cand_idx, cand_sims = filter_candidates(
                df,
                cand_idx,
                cand_sims,
                language=None if selected_lang == "All" else selected_lang,
                genres=selected_genres or None,
                year_range=selected_years,
            )
            results = rank_candidates(
                df,
                cand_idx,
                cand_sims,
                query=f"movies like {ref_title}",
                weights=weights,
                top_n=5,
                norm_ratings=norm_ratings,
            )

        if results.empty:
            st.warning("No movies matched your current sidebar filters. Try relaxing them.")
        else:
            for pos, (_, row) in enumerate(results.iterrows(), start=1):
                render_movie_card(row, f"movies like {ref_title}", pos)
        return

    # Mode B: Natural-language query search
    active_query = st.session_state.get("query_text", "").strip()
    if not active_query:
        st.info("Enter a movie description above or click one of the example queries to begin.")
        return

    with st.spinner("Understanding query and searching 4,799 movies..."):
        parsed = parse_query(active_query)
        q_vec = encode_query(parsed.semantic_query or active_query, model)

        ref_note = None
        if parsed.reference_movie:
            ref_idx = find_movie_index(df, parsed.reference_movie)
            if ref_idx is not None:
                q_vec = blend_query_with_movie(q_vec, embeddings[ref_idx], movie_weight=0.35)
                ref_note = str(df.iloc[ref_idx]["title"])

        cand_idx, cand_sims = semantic_search(q_vec, index, top_k=50)

        # Combine sidebar filters with query-extracted filters (sidebar takes precedence)
        eff_lang = None if selected_lang != "All" else parsed.language
        eff_genres = selected_genres if selected_genres else parsed.genres
        eff_years = selected_years if selected_years != (min_yr, max_yr) else parsed.year_range

        filtered_idx, filtered_sims = filter_candidates(
            df,
            cand_idx,
            cand_sims,
            language=eff_lang,
            genres=eff_genres or None,
            year_range=eff_years,
        )

        # Graceful fallback if strict auto-extracted filters return too few results
        fallback_used = False
        if len(filtered_idx) < 5 and selected_lang == "All" and not selected_genres and selected_years == (min_yr, max_yr):
            filtered_idx, filtered_sims = cand_idx, cand_sims
            fallback_used = True

        results = rank_candidates(
            df,
            filtered_idx,
            filtered_sims,
            query=active_query,
            weights=weights,
            extra_genres=parsed.genres,
            top_n=5,
            norm_ratings=norm_ratings,
        )

    # Show extracted query understanding badges
    badges = []
    if parsed.language:
        badges.append(f"Language: `{parsed.language}`")
    if parsed.genres:
        badges.append(f"Genres: `{', '.join(parsed.genres)}`")
    if parsed.year_range:
        badges.append(f"Years: `{parsed.year_range[0]}–{parsed.year_range[1]}`")
    if ref_note:
        badges.append(f"Blended with: `{ref_note}`")
    if badges:
        st.caption("Query understanding → " + "  |  ".join(badges))
    if fallback_used:
        st.caption("ℹ️ Few exact filter matches in TMDB 5000; showing top semantic matches.")

    if results.empty:
        st.warning("No movies matched your filters. Try broadening your sidebar filters.")
    else:
        for pos, (_, row) in enumerate(results.iterrows(), start=1):
            render_movie_card(row, active_query, pos)


if __name__ == "__main__":
    main()
