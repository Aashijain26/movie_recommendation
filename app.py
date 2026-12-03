"""Streamlit UI for the Conversational Movie Recommender."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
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
from src.group import rank_group_candidates
from src.llm import (
    TMDB_GENRES,
    explain_group_compromise,
    explain_recommendation,
    parse_query,
)
from src.posters import get_poster_url, make_placeholder_poster
from src.providers import SUPPORTED_REGIONS, get_watch_providers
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
    "gritty crime thriller like Inception",
    "inspiring Hindi sports drama",
    "cozy 90s romantic comedy",
]

TOT_EXAMPLE_QUERIES = [
    "a guy wakes up every day in the same day and relives it",
    "a man lives inside a fake TV show town without knowing everyone is an actor",
    "three engineering college friends and one runs away to become a photographer",
    "a thief enters people's dreams to plant an idea in someone's mind",
    "a boy discovers a hidden magical school and plays a flying broomstick sport",
    "a shipwrecked boy survives on a lifeboat in the ocean with a Bengal tiger",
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


def _enrich_results(
    results: pd.DataFrame,
    query: str,
    watch_region: str,
    group_requests: list[tuple[str, str]] | None = None,
) -> list[dict]:
    """Fetch posters, watch providers, and explanations in parallel."""
    if results.empty:
        return []

    rows = [row.to_dict() for _, row in results.iterrows()]

    def _fetch_one(row: dict) -> dict:
        movie_id = int(row["id"])
        title = str(row["title"])
        year = int(row.get("release_year") or 0)
        preset_poster = str(row.get("poster_url") or "").strip()
        if preset_poster.lower() == "nan":
            preset_poster = ""
        with ThreadPoolExecutor(max_workers=3) as inner:
            f_poster = (
                None
                if preset_poster
                else inner.submit(get_poster_url, movie_id, title, year or "")
            )
            f_prov = inner.submit(get_watch_providers, movie_id, watch_region)
            if group_requests:
                f_exp = inner.submit(explain_group_compromise, group_requests, row)
            else:
                f_exp = inner.submit(explain_recommendation, query, row)
            return {
                "poster_url": preset_poster or f_poster.result(),
                "providers": f_prov.result(),
                "explanation": f_exp.result(),
            }

    with ThreadPoolExecutor(max_workers=min(5, len(rows))) as outer:
        return list(outer.map(_fetch_one, rows))


def render_movie_card(
    row: pd.Series,
    idx_pos: int,
    watch_region: str = "IN",
    enriched: dict | None = None,
    key_prefix: str = "search",
    full_overview: bool = False,
) -> None:
    """Render a single movie recommendation card with poster and explanation."""
    with st.container(border=True):
        col_poster, col_info = st.columns([1, 3.2], gap="medium")

        movie_id = int(row["id"])
        title = str(row["title"])
        year = int(row.get("release_year") or 0)
        year_display = f" ({year})" if year > 0 else ""
        genres = str(row.get("genres", ""))

        poster_url = (
            enriched["poster_url"]
            if enriched is not None
            else get_poster_url(movie_id, title=title, year=year or "")
        )
        providers = (
            enriched["providers"]
            if enriched is not None
            else get_watch_providers(movie_id, region=watch_region)
        )
        explanation = (
            enriched["explanation"]
            if enriched is not None
            else explain_recommendation(title, row.to_dict())
        )

        with col_poster:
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
            snippet = (
                overview
                if full_overview or len(overview) <= 240
                else overview[:240] + "..."
            )
            st.write(snippet)

            if providers["flatrate"]:
                stream_list = " • ".join(providers["flatrate"][:4])
                link_part = f" ([Where to watch]({providers['link']}))" if providers.get("link") else ""
                st.markdown(f"📺 **Stream ({watch_region}):** {stream_list}{link_part}")
            elif providers["rent"]:
                rent_list = " • ".join(providers["rent"][:4])
                link_part = f" ([Where to watch]({providers['link']}))" if providers.get("link") else ""
                st.markdown(f"🎟️ **Rent/Buy ({watch_region}):** {rent_list}{link_part}")

            st.info(f"**Why this movie?** {explanation}")

            friend_scores = row.get("friend_scores")
            if isinstance(friend_scores, dict) and friend_scores:
                cols = st.columns(len(friend_scores) + 2)
                cols[0].metric("Group Match", f"{row['group_score'] * 100:.0f}%")
                for i, (fname, fscore) in enumerate(friend_scores.items(), start=1):
                    cols[i].metric(f"{fname} Match", f"{fscore * 100:.0f}%")
                with cols[-1]:
                    st.write("")
                    if st.button(
                        "More like this",
                        key=f"more_like_{key_prefix}_{movie_id}_{idx_pos}",
                        width="stretch",
                    ):
                        st.session_state["more_like_idx"] = int(row["df_index"])
                        st.session_state["more_like_title"] = title
                        st.rerun()
            else:
                c1, c2, c3, c4, c5 = st.columns([1.15, 1.15, 1.15, 1.15, 1.2])
                c1.metric("Overall Match (Combined)", f"{row['final_score'] * 100:.0f}%")
                c2.metric("Story & Vibe (Plot fit)", f"{row['sim_score'] * 100:.0f}%")
                c3.metric("Genre & Tags (Exact hits)", f"{row['overlap_score'] * 100:.0f}%")
                c4.metric("Audience Score (Ratings)", f"{row['rating_score'] * 100:.0f}%")
                with c5:
                    st.write("")
                    if st.button(
                        "More like this",
                        key=f"more_like_{key_prefix}_{movie_id}_{idx_pos}",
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
        watch_region = st.selectbox(
            "Streaming Region", options=SUPPORTED_REGIONS, index=0
        )
        num_results = st.slider(
            "Number of Results", min_value=3, max_value=15, value=5, step=1
        )

        st.divider()
        st.subheader("Ranking Priorities (What matters most?)")
        w_sim = st.slider(
            "Story & Vibe Match (how well plot fits)", 0.0, 1.0, 0.60, 0.05
        )
        w_ov = st.slider(
            "Genre & Tag Match (exact genre/topic hits)", 0.0, 1.0, 0.20, 0.05
        )
        w_rat = st.slider(
            "Audience Rating (popular & well-reviewed)", 0.0, 1.0, 0.20, 0.05
        )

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
    if "tot_query_text" not in st.session_state:
        st.session_state["tot_query_text"] = ""
    if "more_like_idx" not in st.session_state:
        st.session_state["more_like_idx"] = None

    weights = RankingWeights(similarity=w_sim, overlap=w_ov, rating=w_rat)

    # Mode A: Item-to-item "More like this" (works across both tabs)
    if st.session_state.get("more_like_idx") is not None:
        ref_idx = int(st.session_state["more_like_idx"])
        ref_title = st.session_state.get("more_like_title", df.iloc[ref_idx]["title"])
        st.subheader(f"Movies similar to: {ref_title}")
        if st.button("← Back to search"):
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
                top_n=num_results,
                norm_ratings=norm_ratings,
            )

        if results.empty:
            st.warning("No movies matched your current sidebar filters. Try relaxing them.")
        else:
            with st.spinner("Loading posters, streaming info, and explanations..."):
                enriched_list = _enrich_results(
                    results, f"movies like {ref_title}", watch_region
                )
            for pos, ((_, row), enr) in enumerate(
                zip(results.iterrows(), enriched_list), start=1
            ):
                render_movie_card(
                    row, pos, watch_region=watch_region, enriched=enr, key_prefix="sim"
                )
        return

    tab_search, tab_tot, tab_group = st.tabs(
        [
            "🔍 Conversational Search",
            "🧠 Tip-of-the-Tongue (Plot Memory)",
            "🍿 Group Movie Night",
        ]
    )

    with tab_search:
        # Example query buttons (4 per row)
        st.caption("Try an example:")
        for row_start in range(0, len(EXAMPLE_QUERIES), 4):
            row_items = EXAMPLE_QUERIES[row_start : row_start + 4]
            ex_cols = st.columns(len(row_items))
            for offset, ex in enumerate(row_items):
                idx_ex = row_start + offset
                if ex_cols[offset].button(ex, key=f"ex_{idx_ex}", width="stretch"):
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

        active_query = st.session_state.get("query_text", "").strip()
        if not active_query:
            st.info("Enter a movie description above or click one of the example queries to begin.")
        else:
            with st.spinner(f"Understanding query and searching {len(df):,} movies..."):
                parsed = parse_query(active_query)
                q_vec = encode_query(parsed.semantic_query or active_query, model)

                ref_note = None
                if parsed.reference_movie:
                    ref_idx = find_movie_index(df, parsed.reference_movie)
                    if ref_idx is not None:
                        q_vec = blend_query_with_movie(q_vec, embeddings[ref_idx], movie_weight=0.35)
                        ref_note = str(df.iloc[ref_idx]["title"])

                # Combine sidebar filters with query-extracted filters (sidebar takes precedence)
                eff_lang = selected_lang if selected_lang != "All" else parsed.language
                eff_genres = selected_genres if selected_genres else parsed.genres
                eff_years = selected_years if selected_years != (min_yr, max_yr) else parsed.year_range

                # Retrieve full pool when filtering by language so smaller languages (e.g. hi) are never starved
                pool_k = len(df) if eff_lang else (400 if (eff_genres or eff_years) else 50)
                cand_idx, cand_sims = semantic_search(q_vec, index, top_k=pool_k)

                filtered_idx, filtered_sims = filter_candidates(
                    df,
                    cand_idx,
                    cand_sims,
                    language=eff_lang,
                    genres=eff_genres or None,
                    year_range=eff_years,
                )

                # Keep top 50 filtered candidates for hybrid ranking
                filtered_idx, filtered_sims = filtered_idx[:50], filtered_sims[:50]

                # Graceful fallback if strict auto-extracted filters return too few results
                fallback_used = False
                if len(filtered_idx) < num_results and selected_lang == "All" and not selected_genres and selected_years == (min_yr, max_yr):
                    filtered_idx, filtered_sims = cand_idx[:50], cand_sims[:50]
                    fallback_used = True

                results = rank_candidates(
                    df,
                    filtered_idx,
                    filtered_sims,
                    query=active_query,
                    weights=weights,
                    extra_genres=parsed.genres,
                    top_n=num_results,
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
                st.caption("What we understood from your search → " + "  |  ".join(badges))
            if fallback_used:
                st.caption("ℹ️ Few exact filter matches; showing top meaning matches.")

            if results.empty:
                st.warning("No movies matched your filters. Try broadening your sidebar filters.")
            else:
                with st.spinner("Loading posters, streaming info, and explanations..."):
                    enriched_list = _enrich_results(results, active_query, watch_region)
                for pos, ((_, row), enr) in enumerate(
                    zip(results.iterrows(), enriched_list), start=1
                ):
                    render_movie_card(
                        row, pos, watch_region=watch_region, enriched=enr, key_prefix="search"
                    )

    with tab_tot:
        st.markdown(
            "Forgot a movie's name? Describe a **scene, plot twist, or vague memory** "
            "and we'll search movie plots directly to find the title."
        )
        st.caption("Try a vague memory:")
        for row_start in range(0, len(TOT_EXAMPLE_QUERIES), 3):
            row_items = TOT_EXAMPLE_QUERIES[row_start : row_start + 3]
            tot_cols = st.columns(len(row_items))
            for offset, ex in enumerate(row_items):
                idx_tot = row_start + offset
                if tot_cols[offset].button(ex, key=f"tot_ex_{idx_tot}", width="stretch"):
                    st.session_state["tot_query_text"] = ex
                    st.rerun()

        with st.form("tot_form", clear_on_submit=False):
            tot_col, tot_btn_col = st.columns([5, 1])
            tot_input = tot_col.text_input(
                "Describe what you remember from the movie",
                value=st.session_state["tot_query_text"],
                placeholder="e.g., a guy wakes up every day in the same day and relives it",
                label_visibility="collapsed",
            )
            tot_submitted = tot_btn_col.form_submit_button(
                "Find Movie", type="primary", width="stretch"
            )

        if tot_submitted:
            st.session_state["tot_query_text"] = tot_input.strip()

        active_tot = st.session_state.get("tot_query_text", "").strip()
        if not active_tot:
            st.info("Describe any scene or plot detail above (or click an example) to identify the movie.")
        else:
            with st.spinner("Searching movie plots for your memory..."):
                tot_vec = encode_query(active_tot, model)
                has_sidebar_filter = (
                    selected_lang != "All"
                    or bool(selected_genres)
                    or selected_years != (min_yr, max_yr)
                )
                pool_k = len(df) if selected_lang != "All" else (400 if has_sidebar_filter else 50)
                cand_idx, cand_sims = semantic_search(tot_vec, index, top_k=pool_k)

                if has_sidebar_filter:
                    cand_idx, cand_sims = filter_candidates(
                        df,
                        cand_idx,
                        cand_sims,
                        language=None if selected_lang == "All" else selected_lang,
                        genres=selected_genres or None,
                        year_range=selected_years,
                    )

                # Prioritize plot similarity heavily for Tip-of-the-Tongue matching
                plot_weights = RankingWeights(similarity=0.85, overlap=0.05, rating=0.10)
                tot_results = rank_candidates(
                    df,
                    cand_idx[:50],
                    cand_sims[:50],
                    query=active_tot,
                    weights=plot_weights,
                    top_n=num_results,
                    norm_ratings=norm_ratings,
                )

            if tot_results.empty:
                st.warning("No matching plots found with current sidebar filters.")
            else:
                st.success("Top plot matches — could it be one of these?")
                with st.spinner("Loading posters, streaming info, and plot explanations..."):
                    tot_enriched = _enrich_results(tot_results, active_tot, watch_region)
                for pos, ((_, row), enr) in enumerate(
                    zip(tot_results.iterrows(), tot_enriched), start=1
                ):
                    render_movie_card(
                        row,
                        pos,
                        watch_region=watch_region,
                        enriched=enr,
                        key_prefix="tot",
                        full_overview=True,
                    )

    with tab_group:
        st.markdown(
            "Watching together? Each friend types what they feel like watching, "
            "and we'll find the **best compromise movie** that keeps everyone happy."
        )

        demo_defaults = [
            ("Aman", "sci-fi space adventure"),
            ("Riya", "funny feel-good comedy"),
            ("Kunal", "mind-bending suspense thriller"),
            ("Neha", "emotional family drama"),
        ]
        if "group_submitted" not in st.session_state:
            st.session_state["group_submitted"] = False

        top_c1, top_c2, top_c3 = st.columns([1.2, 2.2, 1.2])
        num_friends = top_c1.selectbox("Friends watching", [2, 3, 4], index=1)
        group_mode_label = top_c2.radio(
            "Compromise Strategy",
            [
                "Fair Compromise (Best worst-case — nobody hates it)",
                "Average Vibe (Blend everyone's tastes equally)",
            ],
            horizontal=True,
        )
        group_mode = "fair" if group_mode_label.startswith("Fair") else "average"

        if top_c3.button("Load Demo Group", key="load_demo_group", width="stretch"):
            for i in range(4):
                st.session_state[f"grp_name_{i}"] = demo_defaults[i][0]
                st.session_state[f"grp_query_{i}"] = demo_defaults[i][1]
            st.session_state["group_submitted"] = True
            st.rerun()

        with st.form("group_form", clear_on_submit=False):
            friend_inputs: list[tuple[str, str]] = []
            for i in range(num_friends):
                nc, qc = st.columns([1, 3])
                fname = nc.text_input(
                    f"Friend {i + 1} Name",
                    value=st.session_state.get(f"grp_name_{i}", demo_defaults[i][0]),
                    key=f"grp_name_in_{i}",
                )
                fquery = qc.text_input(
                    f"What {fname or f'Friend {i + 1}'} wants to watch",
                    value=st.session_state.get(f"grp_query_{i}", ""),
                    placeholder=f"e.g., {demo_defaults[i][1]}",
                    key=f"grp_query_in_{i}",
                )
                friend_inputs.append((fname.strip() or f"Friend {i + 1}", fquery.strip()))

            grp_submit = st.form_submit_button(
                "Find Group Movie", type="primary", width="stretch"
            )

        if grp_submit:
            for i, (fname, fquery) in enumerate(friend_inputs):
                st.session_state[f"grp_name_{i}"] = fname
                st.session_state[f"grp_query_{i}"] = fquery
            st.session_state["group_submitted"] = True

        active_friends = [
            (
                st.session_state.get(f"grp_name_{i}", demo_defaults[i][0]),
                st.session_state.get(f"grp_query_{i}", "").strip(),
            )
            for i in range(num_friends)
        ]
        active_friends = [(n, q) for n, q in active_friends if q]

        if not st.session_state.get("group_submitted") or len(active_friends) < 2:
            st.info("Enter preferences for at least **2 friends** above (or click **Load Demo Group**) to find a movie everyone enjoys.")
        else:
            with st.spinner("Finding the best compromise movie for the group..."):
                friend_vecs = [
                    (name, q, encode_query(q, model)) for name, q in active_friends
                ]
                has_sidebar_filter = (
                    selected_lang != "All"
                    or bool(selected_genres)
                    or selected_years != (min_yr, max_yr)
                )
                grp_results = rank_group_candidates(
                    df,
                    embeddings,
                    index,
                    friend_queries=friend_vecs,
                    mode=group_mode,
                    language=None if selected_lang == "All" else selected_lang,
                    genres=selected_genres or None if has_sidebar_filter else None,
                    year_range=selected_years if has_sidebar_filter else None,
                    top_n=num_results,
                    norm_ratings=norm_ratings,
                )

            if grp_results.empty:
                st.warning("No group matches found with current sidebar filters. Try relaxing them.")
            else:
                st.success(
                    f"Best group picks for **{', '.join(n for n, _ in active_friends)}**:"
                )
                with st.spinner("Loading posters, streaming info, and compromise explanations..."):
                    grp_enriched = _enrich_results(
                        grp_results,
                        "",
                        watch_region,
                        group_requests=active_friends,
                    )
                for pos, ((_, row), enr) in enumerate(
                    zip(grp_results.iterrows(), grp_enriched), start=1
                ):
                    render_movie_card(
                        row,
                        pos,
                        watch_region=watch_region,
                        enriched=enr,
                        key_prefix="group",
                    )


if __name__ == "__main__":
    main()
