"""
Hybrid Movie Recommender — Dynamic AI Movie Discovery & Recommendation Platform
Supports:
  1. Existing trained dataset Hybrid Engine (TF-IDF + Cosine Similarity + Biased SVD)
  2. Live TMDB search & dynamic Content-Based Fallback for ANY unseen movie (e.g. Dhurandhar)
"""

import os
from collections import Counter
from pathlib import Path
from urllib.parse import quote_plus

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from ml.recommender import HybridRecommenderEngine, get_adaptive_weights
from services.tmdb_client import TMDBClient, TMDBConfigError, TMDBRequestError

# ---------------------------------------------------------------------------
# Page Configuration & Premium Cinematic Dark Theme (#080B16)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Hybrid Movie Recommender",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Bridge Streamlit Cloud Secrets to backend env vars without exposing to UI
for _secret_key in ("TMDB_API_KEY", "TMDB_BEARER_TOKEN"):
    try:
        if _secret_key in st.secrets and _secret_key not in os.environ:
            os.environ[_secret_key] = str(st.secrets[_secret_key])
    except Exception:
        pass

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        color: #F8FAFC;
    }

    .stApp, [data-testid="stAppViewContainer"] {
        background-color: #080B16;
        background-image:
            radial-gradient(ellipse 80% 50% at 20% -10%, rgba(56, 189, 248, 0.09), transparent),
            radial-gradient(ellipse 60% 45% at 85% 0%, rgba(167, 139, 250, 0.09), transparent);
    }
    [data-testid="stHeader"] {
        background-color: rgba(8, 11, 22, 0.75);
        backdrop-filter: blur(12px);
    }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0C1224 0%, #080B16 100%);
        border-right: 1px solid rgba(148, 163, 184, 0.12);
    }

    /* Hero Banner */
    .ai-hero {
        position: relative;
        overflow: hidden;
        background:
            radial-gradient(circle at 90% 15%, rgba(56, 189, 248, 0.16), transparent 42%),
            radial-gradient(circle at 10% 85%, rgba(167, 139, 250, 0.16), transparent 42%),
            linear-gradient(135deg, rgba(21, 28, 46, 0.94) 0%, rgba(15, 23, 42, 0.96) 100%);
        border: 1px solid rgba(56, 189, 248, 0.22);
        border-radius: 20px;
        padding: 28px 34px;
        margin-bottom: 22px;
        box-shadow: 0 18px 45px rgba(0, 0, 0, 0.45), inset 0 1px 0 rgba(255, 255, 255, 0.06);
    }
    .ai-hero-top {
        display: flex;
        align-items: center;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 10px;
        margin-bottom: 12px;
    }
    .ai-hero-badge {
        display: inline-flex;
        align-items: center;
        gap: 8px;
        background: linear-gradient(90deg, rgba(56, 189, 248, 0.14), rgba(167, 139, 250, 0.14));
        border: 1px solid rgba(56, 189, 248, 0.4);
        color: #38BDF8;
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.11em;
        text-transform: uppercase;
        padding: 5px 14px;
        border-radius: 999px;
    }
    .ai-live-pill {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        font-size: 0.74rem;
        font-weight: 600;
        color: #A78BFA;
        background: rgba(167, 139, 250, 0.12);
        border: 1px solid rgba(167, 139, 250, 0.32);
        padding: 4px 12px;
        border-radius: 999px;
    }
    .ai-hero-title {
        font-size: 2.3rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        background: linear-gradient(95deg, #F8FAFC 0%, #38BDF8 52%, #A78BFA 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0 0 8px 0;
        line-height: 1.15;
    }
    .ai-hero-sub {
        color: #94A3B8;
        font-size: 1rem;
        margin: 0;
    }

    /* Glassmorphic Statistics Cards */
    .metric-card {
        background: linear-gradient(155deg, rgba(21, 28, 46, 0.9) 0%, rgba(13, 18, 33, 0.94) 100%);
        backdrop-filter: blur(14px);
        border: 1px solid rgba(56, 189, 248, 0.18);
        border-radius: 16px;
        padding: 18px 20px;
        color: #F8FAFC;
        margin-bottom: 14px;
        box-shadow: 0 10px 28px rgba(0, 0, 0, 0.3);
        transition: transform 0.25s cubic-bezier(0.4, 0, 0.2, 1), border-color 0.25s ease;
    }
    .metric-card:hover {
        transform: translateY(-3px);
        border-color: rgba(56, 189, 248, 0.5);
    }
    .metric-header {
        display: flex;
        align-items: center;
        justify-content: space-between;
        margin-bottom: 8px;
    }
    .metric-label {
        font-size: 0.76rem;
        text-transform: uppercase;
        letter-spacing: 0.07em;
        color: #94A3B8;
        font-weight: 600;
    }
    .metric-icon {
        font-size: 1.05rem;
        background: linear-gradient(135deg, rgba(56, 189, 248, 0.16), rgba(167, 139, 250, 0.18));
        border: 1px solid rgba(56, 189, 248, 0.25);
        border-radius: 10px;
        width: 32px;
        height: 32px;
        display: inline-flex;
        align-items: center;
        justify-content: center;
    }
    .metric-value {
        font-size: 1.55rem;
        font-weight: 800;
        background: linear-gradient(90deg, #38BDF8 0%, #A78BFA 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        line-height: 1.2;
    }

    /* Navigation Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background: rgba(21, 28, 46, 0.75);
        padding: 6px;
        border-radius: 14px;
        border: 1px solid rgba(148, 163, 184, 0.14);
        margin-bottom: 16px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 42px;
        border-radius: 10px;
        padding: 0 18px;
        color: #94A3B8;
        font-weight: 600;
        font-size: 0.9rem;
        background: transparent;
        transition: all 0.2s ease;
    }
    .stTabs [data-baseweb="tab"]:hover {
        color: #F8FAFC;
        background: rgba(56, 189, 248, 0.08);
    }
    .stTabs [aria-selected="true"] {
        color: #F8FAFC !important;
        background: linear-gradient(90deg, rgba(56, 189, 248, 0.22), rgba(167, 139, 250, 0.22)) !important;
        border: 1px solid rgba(56, 189, 248, 0.45) !important;
        box-shadow: 0 4px 14px rgba(56, 189, 248, 0.16);
    }
    .stTabs [data-baseweb="tab-highlight"] {
        display: none;
    }

    /* Premium Movie Recommendation Cards */
    .rec-card {
        background: linear-gradient(165deg, rgba(21, 28, 46, 0.92) 0%, rgba(11, 16, 30, 0.96) 100%);
        backdrop-filter: blur(12px);
        border: 1px solid rgba(167, 139, 250, 0.25);
        border-radius: 18px;
        padding: 20px;
        height: 345px;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
        box-shadow: 0 12px 30px rgba(0, 0, 0, 0.35);
        transition: transform 0.25s cubic-bezier(0.4, 0, 0.2, 1), border-color 0.25s ease;
    }
    .rec-card:hover {
        transform: translateY(-4px);
        border-color: rgba(56, 189, 248, 0.55);
    }
    .rec-top-row {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 8px;
        margin-bottom: 10px;
    }
    .rec-rank {
        display: inline-block;
        background: linear-gradient(90deg, #38BDF8, #A78BFA);
        color: #080B16;
        font-size: 0.74rem;
        font-weight: 800;
        padding: 4px 11px;
        border-radius: 999px;
    }
    .rec-match {
        font-size: 0.78rem;
        font-weight: 700;
        color: #38BDF8;
        background: rgba(56, 189, 248, 0.12);
        border: 1px solid rgba(56, 189, 248, 0.3);
        padding: 3px 10px;
        border-radius: 999px;
    }
    .rec-title {
        font-size: 1.12rem;
        font-weight: 700;
        color: #F8FAFC;
        margin-bottom: 8px;
        line-height: 1.3;
        min-height: 2.9rem;
        display: -webkit-box;
        -webkit-line-clamp: 2;
        -webkit-box-orient: vertical;
        overflow: hidden;
    }
    .rec-title a {
        color: #F8FAFC;
        text-decoration: none;
    }
    .rec-title a:hover {
        color: #38BDF8;
        text-decoration: underline;
    }
    .rec-ratings {
        display: flex;
        gap: 10px;
        font-size: 0.82rem;
        color: #CBD5E1;
        margin-bottom: 10px;
    }
    .rec-genres {
        display: flex;
        flex-wrap: wrap;
        gap: 6px;
        margin-bottom: 8px;
    }
    .genre-pill {
        font-size: 0.72rem;
        font-weight: 600;
        color: #A78BFA;
        background: rgba(167, 139, 250, 0.12);
        border: 1px solid rgba(167, 139, 250, 0.25);
        padding: 2px 9px;
        border-radius: 999px;
    }
    .rec-director {
        font-size: 0.8rem;
        color: #94A3B8;
        margin-bottom: 10px;
    }
    .rec-why {
        font-size: 0.8rem;
        color: #E2E8F0;
        background: rgba(56, 189, 248, 0.08);
        border-left: 3px solid #38BDF8;
        padding: 8px 10px;
        border-radius: 8px;
        line-height: 1.35;
    }
    .rec-actions {
        display: flex;
        gap: 8px;
        margin-top: 10px;
    }
    .rec-btn {
        flex: 1;
        text-align: center;
        font-size: 0.76rem;
        font-weight: 600;
        padding: 6px 10px;
        border-radius: 8px;
        text-decoration: none;
        transition: all 0.2s ease;
    }
    .rec-btn-yt {
        background: rgba(239, 68, 68, 0.14);
        border: 1px solid rgba(239, 68, 68, 0.38);
        color: #FCA5A5 !important;
    }
    .rec-btn-tmdb {
        background: rgba(56, 189, 248, 0.12);
        border: 1px solid rgba(56, 189, 248, 0.35);
        color: #7DD3FC !important;
    }

    /* Status & Path Badges */
    .badge-cold, .badge-warm, .badge-active, .badge-fallback {
        color: #F8FAFC;
        padding: 4px 12px;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 600;
        display: inline-block;
    }
    .badge-cold { background: linear-gradient(90deg, #0284C7, #38BDF8); }
    .badge-warm { background: linear-gradient(90deg, #D97706, #F59E0B); }
    .badge-active { background: linear-gradient(90deg, #059669, #10B981); }
    .badge-fallback { background: linear-gradient(90deg, #7C3AED, #A78BFA); }
    </style>
    """,
    unsafe_allow_html=True,
)

ARTIFACTS_DIR = Path(__file__).parent / "artifacts"


@st.cache_resource(show_spinner="Initializing Hybrid Movie Recommender engine...")
def get_engine() -> HybridRecommenderEngine:
    return HybridRecommenderEngine(ARTIFACTS_DIR)


@st.cache_resource
def get_tmdb_client() -> TMDBClient:
    return TMDBClient()


engine = get_engine()
tmdb = get_tmdb_client()
sf = engine.selected_features
ratings_df = engine.user_movie_ratings


def render_top3_cards(df: pd.DataFrame, is_unseen_fallback: bool) -> None:
    top3 = df.head(3)
    card_cols = st.columns(len(top3))
    for i, (_, row) in enumerate(top3.iterrows()):
        raw_genres = [g.title() for g in str(row.get("genres_text", "")).split() if g][:3]
        genre_pills = "".join(f'<span class="genre-pill">{g}</span>' for g in raw_genres) or '<span class="genre-pill">Cinema</span>'
        director_str = str(row.get("director_text", "")).title() or "N/A"
        why_text = str(row.get("Explanation", "Matched via TF-IDF feature similarity."))
        pred_txt = f"{float(row['Predicted Rating']):.2f}★" if pd.notna(row.get("Predicted Rating")) else "N/A (Fallback)"
        yt_url = f"https://www.youtube.com/results?search_query={quote_plus(str(row['title']) + ' movie')}"
        details_url = f"https://www.imdb.com/find/?q={quote_plus(str(row['title']))}&s=tt&ttype=ft"

        with card_cols[i]:
            st.markdown(
                f"""
                <div class="rec-card">
                    <div>
                        <div class="rec-top-row">
                            <span class="rec-rank">#{i + 1} Recommended</span>
                            <span class="rec-match">{row['Hybrid Score']:.1%} AI Match</span>
                        </div>
                        <div class="rec-title"><a href="{yt_url}" target="_blank" rel="noopener noreferrer">{row['title']} ↗</a></div>
                        <div class="rec-ratings">
                            <span>⭐ Pred: <b>{pred_txt}</b></span>
                            <span>•</span>
                            <span>🎞️ TMDB: <b>{row.get('vote_average', 'N/A')}</b></span>
                        </div>
                        <div class="rec-genres">{genre_pills}</div>
                        <div class="rec-director">🎬 Director: <b>{director_str}</b></div>
                    </div>
                    <div>
                        <div class="rec-why"><b>Why AI picked this:</b> {why_text}</div>
                        <div class="rec-actions">
                            <a class="rec-btn rec-btn-yt" href="{yt_url}" target="_blank" rel="noopener noreferrer">▶ Watch Now</a>
                            <a class="rec-btn rec-btn-tmdb" href="{details_url}" target="_blank" rel="noopener noreferrer">✦ Movie Details</a>
                        </div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )


# ---------------------------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------------------------
st.sidebar.markdown("## 🎬 Hybrid Movie Recommender")
if engine.is_demo:
    st.sidebar.warning("Demo Mode active. Place exported `artifacts/` next to `app.py` for full dataset.")
else:
    st.sidebar.success("Connected to **Full Trained Colab Model**")

if tmdb.is_configured():
    st.sidebar.info("TMDB Live Search: **Enabled**")
else:
    st.sidebar.caption("Tip: Set `TMDB_API_KEY` in `.env` or Streamlit Secrets to unlock live global search for unseen releases like *Dhurandhar*.")

st.sidebar.markdown("---")
movie_titles = sorted(sf["title"].dropna().unique().tolist())
default_movie_idx = movie_titles.index("Avatar") if "Avatar" in movie_titles else 0
selected_movie = st.sidebar.selectbox("🎥 Catalog Reference Movie", movie_titles, index=default_movie_idx)

available_users = sorted(list(engine.final_user_to_idx.keys()))
selected_user = st.sidebar.selectbox("👤 Target User ID", available_users, index=0)

mode = st.sidebar.radio(
    "⚡ AI Fusion Mode",
    ["Adaptive Hybrid", "Equal Hybrid (0.5 / 0.5)", "Content-Based Only", "Collaborative Filtering Only"],
)
top_n = st.sidebar.slider("🎯 Top-N Recommendations", min_value=5, max_value=min(20, len(sf) - 1), value=min(10, len(sf) - 1))
exclude_watched = st.sidebar.checkbox("Exclude Already Watched Movies", value=True)
use_custom_weights = st.sidebar.checkbox("Manual Weight Override", value=False)
custom_cw = st.sidebar.slider("Content Weight (α)", 0.0, 1.0, 0.50, 0.05) if use_custom_weights else None

# Hero Banner
st.markdown(
    """
    <div class="ai-hero">
        <div class="ai-hero-top">
            <div class="ai-hero-badge">✦ TF-IDF • COSINE SIMILARITY • BIASED SVD</div>
            <div class="ai-live-pill">⚡ Dynamic AI Discovery Platform</div>
        </div>
        <h1 class="ai-hero-title">Hybrid Movie Recommender</h1>
        <p class="ai-hero-sub">
            An AI-Powered Personalized Movie Recommendation System
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# KPI Row
user_rating_count = len(ratings_df[ratings_df["userId"] == selected_user])
cw, colw, profile_state = get_adaptive_weights(user_rating_count)
if mode == "Equal Hybrid (0.5 / 0.5)":
    cw, colw = 0.5, 0.5
elif custom_cw is not None:
    cw, colw = custom_cw, 1.0 - custom_cw

c1, c2, c3, c4 = st.columns(4)
with c1:
    st.markdown(f'<div class="metric-card"><div class="metric-header"><span class="metric-label">Indexed Movies</span><span class="metric-icon">🎬</span></div><div class="metric-value">{len(sf):,}</div></div>', unsafe_allow_html=True)
with c2:
    st.markdown(f'<div class="metric-card"><div class="metric-header"><span class="metric-label">User Profiles</span><span class="metric-icon">👥</span></div><div class="metric-value">{len(available_users):,}</div></div>', unsafe_allow_html=True)
with c3:
    st.markdown(f'<div class="metric-card"><div class="metric-header"><span class="metric-label">Model Error (RMSE / MAE)</span><span class="metric-icon">📉</span></div><div class="metric-value">{engine.rmse:.4f} / {engine.mae:.4f}</div></div>', unsafe_allow_html=True)
with c4:
    st.markdown(f'<div class="metric-card"><div class="metric-header"><span class="metric-label">Fusion Weights (CB / CF)</span><span class="metric-icon">⚖️</span></div><div class="metric-value">{cw:.2f} / {colw:.2f}</div></div>', unsafe_allow_html=True)

# Navigation Tabs
tab_discover, tab1, tab2, tab3, tab4 = st.tabs(
    ["🌍 Discover Any Movie", "✨ AI Recommendations", "🔍 Movie Intelligence", "📊 Model Evaluation", "🧬 User DNA"]
)

# ---------------------------------------------------------------------------
# TAB 0: Dynamic Global Search & Unseen Movie Discovery
# ---------------------------------------------------------------------------
with tab_discover:
    st.subheader("Discover Your Next Movie")
    search_col, btn_col = st.columns([5, 1])
    with search_col:
        search_query = st.text_input(
            "Search any movie",
            placeholder="Search any movie... e.g. Dhurandhar, Inception, Interstellar",
            label_visibility="collapsed",
        )
    with btn_col:
        search_clicked = st.button("🔍 Search", width="stretch")

    if search_query.strip():
        if tmdb.is_configured():
            try:
                search_results = tmdb.search_movies(search_query.strip(), limit=8)
            except (TMDBConfigError, TMDBRequestError) as exc:
                st.error(f"TMDB Search Error: {exc}")
                search_results = []
        else:
            st.warning(
                "TMDB API key is not configured (`TMDB_API_KEY`). Searching local catalog only — add `TMDB_API_KEY` to `.env` or Streamlit Secrets to search newly released movies like *Dhurandhar*."
            )
            local_matches = sf[sf["title"].str.lower().str.contains(search_query.strip().lower(), na=False)].head(8)
            search_results = [
                {
                    "tmdbId": int(r["tmdbId"]),
                    "title": r["title"],
                    "release_year": str(int(r["release_year"])) if "release_year" in r and pd.notna(r["release_year"]) else "N/A",
                    "original_language": "EN",
                    "vote_average": float(r.get("vote_average", 0.0)),
                    "poster_url": None,
                }
                for _, r in local_matches.iterrows()
            ]

        if not search_results:
            st.info(f"No movies found matching '{search_query}'. Try another title or check spelling.")
        else:
            st.markdown("#### Live Search Results")
            res_cols = st.columns(4)
            for idx, item in enumerate(search_results):
                in_ds = engine.is_in_trained_dataset(item["tmdbId"])
                ds_label = "✅ In Dataset" if in_ds else "🆕 Unseen Release"
                with res_cols[idx % 4]:
                    if item.get("poster_url"):
                        st.image(item["poster_url"], width="stretch")
                    st.markdown(f"**{item['title']}** ({item['release_year']})")
                    st.caption(f"Lang: {item['original_language']} • ⭐ {item['vote_average']} • {ds_label}")
                    if st.button("Select Movie", key=f"sel_{item['tmdbId']}", width="stretch"):
                        st.session_state["selected_dynamic_id"] = item["tmdbId"]

    selected_dyn_id = st.session_state.get("selected_dynamic_id")
    if selected_dyn_id is not None:
        st.divider()
        try:
            if tmdb.is_configured():
                details = tmdb.get_movie_details(selected_dyn_id)
            else:
                row_m = sf[sf["tmdbId"] == selected_dyn_id].iloc[0]
                details = {
                    "tmdbId": int(row_m["tmdbId"]),
                    "title": row_m["title"],
                    "overview": row_m.get("overview", ""),
                    "genres": str(row_m.get("genres_text", "")).split(),
                    "cast": str(row_m.get("cast_text", "")).split(),
                    "directors": str(row_m.get("director_text", "")).split(),
                    "writers": [],
                    "keywords": [],
                    "original_language": "EN",
                    "release_date": "",
                    "release_year": "N/A",
                    "runtime": None,
                    "vote_average": float(row_m.get("vote_average", 0.0)),
                    "popularity": float(row_m.get("popularity", 0.0)),
                    "poster_url": None,
                }
        except Exception as exc:
            st.error(f"Could not load movie details: {exc}")
            details = None

        if details:
            d_col1, d_col2 = st.columns([1, 3])
            with d_col1:
                if details.get("poster_url"):
                    st.image(details["poster_url"], width="stretch")
                else:
                    st.info("No poster available")
            with d_col2:
                in_ds = engine.is_in_trained_dataset(details["tmdbId"])
                path_badge = (
                    '<span class="badge-active">Trained Dataset • Hybrid Model Ready</span>'
                    if in_ds
                    else '<span class="badge-fallback">Unseen Movie • Dynamic Content-Based Fallback</span>'
                )
                st.markdown(f"### {details['title']} ({details.get('release_year', 'N/A')}) &nbsp; {path_badge}", unsafe_allow_html=True)
                st.write(details.get("overview") or "No overview available.")
                st.write(
                    f"**Genres:** {', '.join(details.get('genres', [])) or 'N/A'} &nbsp;|&nbsp; "
                    f"**Language:** {details.get('original_language', 'N/A')} &nbsp;|&nbsp; "
                    f"**Runtime:** {details.get('runtime') or 'N/A'} min &nbsp;|&nbsp; "
                    f"**TMDB Rating:** ⭐ {details.get('vote_average', 0.0)}"
                )
                st.write(
                    f"**Director:** {', '.join(details.get('directors', [])) or 'N/A'} &nbsp;|&nbsp; "
                    f"**Cast:** {', '.join(details.get('cast', [])[:5]) or 'N/A'}"
                )
                if st.button("✨ Find Similar Movies", type="primary"):
                    st.session_state["run_dynamic_recs_for"] = details["tmdbId"]

            if st.session_state.get("run_dynamic_recs_for") == details["tmdbId"]:
                dyn_recs, dyn_meta = engine.recommend_dynamic(
                    movie_details=details,
                    user_id=selected_user,
                    mode=mode,
                    top_n=20,
                    exclude_watched=exclude_watched,
                    custom_cw=custom_cw,
                )
                st.markdown(f"#### Top Recommendations — `{dyn_meta['path']}`")
                if dyn_meta["is_unseen_fallback"]:
                    st.info(
                        "This movie is not in the original training dataset. Using **Dynamic Content-Based Fallback** (TF-IDF `.transform()` + Cosine Similarity) — no fabricated collaborative scores are generated."
                    )

                # Filters & Sorting
                f1, f2, f3 = st.columns(3)
                with f1:
                    all_genres = sorted({g.title() for gs in dyn_recs["genres_text"].dropna() for g in str(gs).split() if g})
                    genre_filter = st.multiselect("Filter by Genre", all_genres)
                with f2:
                    min_rating = st.slider("Minimum TMDB Rating", 0.0, 9.0, 0.0, 0.5)
                with f3:
                    sort_by = st.selectbox("Sort Results By", ["Highest AI Match", "Highest Rating", "Newest Releases"])

                filtered = dyn_recs.copy()
                if genre_filter:
                    req = {g.lower() for g in genre_filter}
                    filtered = filtered[
                        filtered["genres_text"].fillna("").apply(lambda s: bool(req.intersection(set(s.lower().split()))))
                    ]
                if "vote_average" in filtered.columns:
                    filtered = filtered[filtered["vote_average"].fillna(0) >= min_rating]

                if sort_by == "Highest Rating" and "vote_average" in filtered.columns:
                    filtered = filtered.sort_values("vote_average", ascending=False)
                elif sort_by == "Newest Releases" and "release_year" in filtered.columns:
                    filtered = filtered.sort_values("release_year", ascending=False)
                else:
                    filtered = filtered.sort_values("Hybrid Score", ascending=False)

                filtered = filtered.head(10).reset_index(drop=True)
                filtered.index = filtered.index + 1

                if filtered.empty:
                    st.warning("No recommendations match your active filters.")
                else:
                    render_top3_cards(filtered, dyn_meta["is_unseen_fallback"])
                    st.markdown("<br/>", unsafe_allow_html=True)
                    cols = [c for c in ["title", "genres_text", "director_text", "vote_average", "Content Score", "Predicted Rating", "Hybrid Score", "Explanation"] if c in filtered.columns]
                    st.dataframe(filtered[cols], width="stretch")

# ---------------------------------------------------------------------------
# TAB 1: Catalog Hybrid Recommendations (Preserved)
# ---------------------------------------------------------------------------
with tab1:
    badge_cls = "badge-cold" if user_rating_count < 10 else ("badge-active" if user_rating_count > 100 else "badge-warm")
    st.markdown(
        f'### Top {top_n} Personalized Picks for User `{selected_user}` &nbsp; '
        f'<span class="{badge_cls}">{profile_state}</span> &nbsp; '
        f'<span style="color:#94A3B8;font-size:0.9rem;">Seed: <b>{selected_movie}</b> • Mode: <b>{mode}</b></span>',
        unsafe_allow_html=True,
    )

    seed_id = int(sf[sf["title"] == selected_movie].iloc[0]["tmdbId"])
    recs, rec_meta = engine.recommend_existing_movie(
        tmdb_id=seed_id,
        user_id=selected_user,
        mode=mode,
        top_n=top_n,
        exclude_watched=exclude_watched,
        custom_cw=custom_cw,
    )
    if recs.empty:
        st.info("No recommendations found with current filters.")
    else:
        render_top3_cards(recs, False)
        st.markdown("<br/>", unsafe_allow_html=True)
        display_cols = [c for c in ["title", "genres_text", "director_text", "vote_average", "Predicted Rating", "Content Score", "Collaborative Score", "Hybrid Score", "Explanation"] if c in recs.columns]
        st.dataframe(recs[display_cols], width="stretch")

        fig = go.Figure()
        fig.add_trace(go.Bar(name="Content Score", x=recs["title"], y=recs["Content Score"], marker_color="#38BDF8"))
        fig.add_trace(go.Bar(name="Collaborative Score", x=recs["title"], y=recs["Collaborative Score"], marker_color="#34D399"))
        fig.add_trace(go.Scatter(name="Hybrid Score", x=recs["title"], y=recs["Hybrid Score"], mode="lines+markers", line=dict(color="#A78BFA", width=3)))
        fig.update_layout(
            barmode="group",
            title="AI Score Decomposition (Content vs. Collaborative vs. Hybrid)",
            xaxis_title="Recommended Movie",
            yaxis_title="Normalized Score",
            height=420,
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(15,23,42,0.5)",
        )
        st.plotly_chart(fig, width="stretch")

# ---------------------------------------------------------------------------
# TAB 2: Movie Intelligence
# ---------------------------------------------------------------------------
with tab2:
    movie_row = sf[sf["title"] == selected_movie].iloc[0]
    st.subheader(f"🎥 {movie_row['title']}")
    col_a, col_b = st.columns([2, 1])
    with col_a:
        if "overview" in movie_row and pd.notna(movie_row["overview"]):
            st.write("**Plot Overview:**", movie_row["overview"])
        if "genres_text" in movie_row:
            st.write("**Genres:**", str(movie_row["genres_text"]).title())
        if "director_text" in movie_row:
            st.write("**Director:**", str(movie_row["director_text"]).title())
        if "cast_text" in movie_row:
            st.write("**Top Cast:**", str(movie_row["cast_text"]).title())
    with col_b:
        st.metric("TMDB Rating", f"{movie_row.get('vote_average', 'N/A')} ★")
        st.metric("Popularity Index", f"{round(float(movie_row.get('popularity', 0)), 2)}")

    st.divider()
    st.subheader(f"Semantic Nearest Neighbors for *{selected_movie}*")
    cb_recs, _ = engine.recommend_existing_movie(seed_id, selected_user, "Content-Based Only", top_n, False, None)
    st.dataframe(cb_recs[[c for c in ["title", "genres_text", "director_text", "Content Score", "Explanation"] if c in cb_recs.columns]], width="stretch")

# ---------------------------------------------------------------------------
# TAB 3: Model Evaluation
# ---------------------------------------------------------------------------
with tab3:
    st.subheader("📈 Comparative Model Evaluation (Unified Test Cohort)")
    eval_df = engine.all_metrics_df
    k_choice = st.selectbox("Evaluation Cutoff (K)", sorted(eval_df["K"].unique().tolist()), index=1 if 10 in eval_df["K"].values else 0)
    k_df = eval_df[eval_df["K"] == k_choice].drop(columns=["K"]).reset_index(drop=True)
    st.dataframe(k_df.style.highlight_max(axis=0, subset=[c for c in k_df.columns if c != "Model"], color="#065F46"), width="stretch")

    col_p1, col_p2 = st.columns(2)
    with col_p1:
        melted = k_df.melt(id_vars="Model", value_vars=["Precision@K", "Recall@K", "F1@K", "NDCG@K", "MAP@K"], var_name="Metric", value_name="Score")
        fig_bar = px.bar(
            melted, x="Metric", y="Score", color="Model", barmode="group",
            title=f"Ranking Metrics Comparison (K = {k_choice})",
            template="plotly_dark",
            color_discrete_sequence=["#38BDF8", "#34D399", "#A78BFA"],
        )
        fig_bar.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(15,23,42,0.5)")
        st.plotly_chart(fig_bar, width="stretch")

    with col_p2:
        fig_k = px.line(
            eval_df, x="K", y="NDCG@K", color="Model", markers=True,
            title="NDCG@K Across Cutoff Values",
            template="plotly_dark",
            color_discrete_sequence=["#38BDF8", "#34D399", "#A78BFA"],
        )
        fig_k.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(15,23,42,0.5)")
        st.plotly_chart(fig_k, width="stretch")

# ---------------------------------------------------------------------------
# TAB 4: User DNA
# ---------------------------------------------------------------------------
with tab4:
    st.subheader(f"🧬 User `{selected_user}` Preference DNA")
    u_hist = ratings_df[ratings_df["userId"] == selected_user].merge(
        sf[[c for c in ["tmdbId", "title", "genres_text"] if c in sf.columns]].drop_duplicates("tmdbId"),
        on="tmdbId",
        how="left",
    ).sort_values("rating", ascending=False)

    if u_hist.empty:
        st.info("No rating history available for this user.")
    else:
        m1, m2, m3 = st.columns(3)
        m1.metric("Total Ratings", len(u_hist))
        m2.metric("Average Rating Given", f"{u_hist['rating'].mean():.2f} ★")
        m3.metric("Profile Type", profile_state)

        uc1, uc2 = st.columns(2)
        with uc1:
            if "genres_text" in u_hist.columns:
                genre_tokens = []
                for g in u_hist["genres_text"].dropna():
                    genre_tokens.extend(str(g).split())
                if genre_tokens:
                    gdf = pd.DataFrame(Counter(genre_tokens).most_common(10), columns=["Genre", "Count"])
                    fig_g = px.bar(gdf, x="Count", y="Genre", orientation="h", title="Top Watched Genres", template="plotly_dark", color_discrete_sequence=["#38BDF8"])
                    fig_g.update_layout(yaxis=dict(autorange="reversed"), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(15,23,42,0.5)")
                    st.plotly_chart(fig_g, width="stretch")
        with uc2:
            r_counts = u_hist["rating"].value_counts().sort_index().reset_index()
            r_counts.columns = ["Rating", "Count"]
            fig_r = px.bar(r_counts, x="Rating", y="Count", title="User Rating Distribution", template="plotly_dark", color_discrete_sequence=["#A78BFA"])
            fig_r.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(15,23,42,0.5)")
            st.plotly_chart(fig_r, width="stretch")

        st.dataframe(u_hist[[c for c in ["title", "genres_text", "rating"] if c in u_hist.columns]].head(25), width="stretch")
