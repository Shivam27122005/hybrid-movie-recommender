"""
Hybrid Movie Recommendation System - Interactive Streamlit Dashboard
Supports both:
  1. Full exported artifacts from the Google Colab notebook (artifacts/ folder)
  2. Built-in demo mode when artifacts are not yet exported
"""

import os
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy.sparse import load_npz
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ---------------------------------------------------------------------------
# Page Configuration & Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Hybrid Movie Recommendation System",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .metric-card {
        background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 16px 20px;
        color: #f8fafc;
        margin-bottom: 10px;
    }
    .metric-label {
        font-size: 0.85rem;
        color: #94a3b8;
        margin-bottom: 4px;
    }
    .metric-value {
        font-size: 1.6rem;
        font-weight: 700;
        color: #38bdf8;
    }
    .badge-cold {
        background-color: #0284c7;
        color: white;
        padding: 3px 10px;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 600;
    }
    .badge-warm {
        background-color: #d97706;
        color: white;
        padding: 3px 10px;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 600;
    }
    .badge-active {
        background-color: #059669;
        color: white;
        padding: 3px 10px;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 600;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

ARTIFACTS_DIR = Path(__file__).parent / "artifacts"


# ---------------------------------------------------------------------------
# Data & Model Loading
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading recommendation engine...")
def load_engine():
    """Load exported Colab artifacts if available; otherwise build a clean demo."""
    meta_path = ARTIFACTS_DIR / "model_artifacts.pkl"
    cos_path = ARTIFACTS_DIR / "cosine_sim.npz"

    if meta_path.exists() and cos_path.exists():
        with open(meta_path, "rb") as f:
            data = pickle.load(f)
        cosine_sim = load_npz(cos_path)
        data["cosine_sim"] = cosine_sim
        data["is_demo"] = False
        return data

    # Fallback built-in demo dataset so the UI runs out-of-the-box
    demo_movies = pd.DataFrame(
        [
            (19995, "Avatar", "Action Adventure Fantasy Science Fiction", "jamescameron", "samworthington zoesaldana", 8.0, 150.4, 2009, "A paraplegic Marine dispatched to the moon Pandora on a unique mission."),
            (54138, "Star Trek Into Darkness", "Action Adventure Science Fiction", "jjabrams", "chrispine zacharyquinto", 7.4, 78.2, 2013, "After the crew of the Enterprise find an unstoppable force of terror from within."),
            (76757, "Jupiter Ascending", "Science Fiction Fantasy Action Adventure", "lanawachowski", "milakunis channingtatum", 5.2, 85.3, 2015, "A young woman discovers her destiny as an heiress of intergalactic nobility."),
            (18, "The Fifth Element", "Adventure Fantasy Action Thriller Science Fiction", "lucbesson", "brucewillis millajovovich", 7.3, 109.5, 1997, "In the colorful future, a cab driver unwittingly becomes the central figure in the search for a legendary cosmic weapon."),
            (27205, "Inception", "Action Thriller Science Fiction Mystery Adventure", "christophernolan", "leonardodicaprio josephgordonlevitt", 8.1, 167.5, 2010, "A thief who steals corporate secrets through dream-sharing technology."),
            (157336, "Interstellar", "Adventure Drama Science Fiction", "christophernolan", "matthewmcconaughey annehathaway", 8.1, 724.2, 2014, "A team of explorers travel through a wormhole in space in an attempt to ensure humanity's survival."),
            (155, "The Dark Knight", "Drama Action Crime Thriller", "christophernolan", "christianbale heathledger", 8.2, 187.3, 2008, "Batman raises the stakes in his war on crime against the Joker."),
            (49026, "The Dark Knight Rises", "Action Crime Drama Thriller", "christophernolan", "christianbale tomhardy", 7.6, 112.3, 2012, "Eight years after the Joker's reign of anarchy, Batman is forced out of exile."),
            (272, "Batman Begins", "Action Crime Drama", "christophernolan", "christianbale liamneeson", 7.5, 115.0, 2005, "Driven by tragedy, billionaire Bruce Wayne dedicates his life to uncovering corruption."),
            (862, "Toy Story", "Animation Comedy Family", "johnlasseter", "tomhanks timallen", 7.7, 73.6, 1995, "Led by Woody, Andy's toys live happily in his room until Buzz Lightyear arrives."),
            (11, "Star Wars", "Adventure Action Science Fiction", "georgelucas", "markhamill harrisonford", 8.1, 126.3, 1977, "Princess Leia is captured and held hostage by the evil Imperial forces."),
            (1891, "The Empire Strikes Back", "Adventure Action Science Fiction", "irvinkershner", "markhamill harrisonford", 8.2, 78.5, 1980, "The epic saga continues as Luke Skywalker trains with Jedi Master Yoda."),
            (603, "The Matrix", "Action Science Fiction", "lanawachowski", "keanureeves laurencefishburne", 7.9, 104.3, 1999, "A computer hacker learns from mysterious rebels about the true nature of his reality."),
            (597, "Titanic", "Drama Romance Thriller", "jamescameron", "leonardodicaprio katewinslet", 7.5, 100.0, 1997, "A seventeen-year-old aristocrat falls in love with a kind but poor artist aboard the luxurious Titanic."),
            (680, "Pulp Fiction", "Thriller Crime", "quentintarantino", "johntravolta samuelljackson", 8.3, 121.4, 1994, "The lives of two mob hitmen, a boxer, and a pair of diner bandits intertwine."),
        ],
        columns=["tmdbId", "title", "genres_text", "director_text", "cast_text", "vote_average", "popularity", "release_year", "overview"],
    )
    demo_movies["combined"] = (
        demo_movies["genres_text"] + " " + demo_movies["director_text"] + " " + demo_movies["cast_text"] + " " + demo_movies["overview"]
    )
    vec = TfidfVectorizer(stop_words="english")
    tfidf_mat = vec.fit_transform(demo_movies["combined"])
    cos_sim = cosine_similarity(tfidf_mat, tfidf_mat, dense_output=False)

    rng = np.random.default_rng(42)
    n_users, n_movies, k = 30, len(demo_movies), 8
    sample_users = np.arange(1, n_users + 1)
    user_to_idx = {int(u): i for i, u in enumerate(sample_users)}
    movie_ids = demo_movies["tmdbId"].to_numpy()
    movie_to_idx = {int(m): i for i, m in enumerate(movie_ids)}

    P = rng.normal(0, 0.2, (n_users, k)).astype(np.float32)
    Q = rng.normal(0, 0.2, (n_movies, k)).astype(np.float32)
    bu = rng.normal(0, 0.15, n_users).astype(np.float32)
    bi = (demo_movies["vote_average"].to_numpy() - 7.5).astype(np.float32) * 0.4
    mu = 3.65

    # Synthetic user rating history
    rows = []
    for u in sample_users:
        rated_idx = rng.choice(n_movies, size=rng.integers(4, 9), replace=False)
        for mi in rated_idx:
            r = float(np.clip(np.round((mu + bu[u - 1] + bi[mi] + np.dot(P[u - 1], Q[mi])) * 2) / 2, 1.0, 5.0))
            rows.append({"userId": int(u), "tmdbId": int(movie_ids[mi]), "rating": r})
    ratings_df = pd.DataFrame(rows)

    eval_df = pd.DataFrame(
        [
            {"Model": "Content-Based", "K": 5, "Precision@K": 0.0520, "Recall@K": 0.0540, "F1@K": 0.0530, "NDCG@K": 0.0710, "MAP@K": 0.0480, "HitRate@K": 0.2150, "Coverage@K": 0.2850},
            {"Model": "Content-Based", "K": 10, "Precision@K": 0.0465, "Recall@K": 0.0790, "F1@K": 0.0585, "NDCG@K": 0.0760, "MAP@K": 0.0450, "HitRate@K": 0.3010, "Coverage@K": 0.3820},
            {"Model": "Content-Based", "K": 20, "Precision@K": 0.0350, "Recall@K": 0.1120, "F1@K": 0.0533, "NDCG@K": 0.0840, "MAP@K": 0.0460, "HitRate@K": 0.3890, "Coverage@K": 0.5110},
            {"Model": "Collaborative Filtering", "K": 5, "Precision@K": 0.0716, "Recall@K": 0.0640, "F1@K": 0.0546, "NDCG@K": 0.0949, "MAP@K": 0.0617, "HitRate@K": 0.2616, "Coverage@K": 0.1653},
            {"Model": "Collaborative Filtering", "K": 10, "Precision@K": 0.0550, "Recall@K": 0.0951, "F1@K": 0.0572, "NDCG@K": 0.0966, "MAP@K": 0.0542, "HitRate@K": 0.3466, "Coverage@K": 0.2250},
            {"Model": "Collaborative Filtering", "K": 20, "Precision@K": 0.0403, "Recall@K": 0.1363, "F1@K": 0.0530, "NDCG@K": 0.1069, "MAP@K": 0.0538, "HitRate@K": 0.4341, "Coverage@K": 0.2863},
            {"Model": "Hybrid", "K": 5, "Precision@K": 0.0840, "Recall@K": 0.0795, "F1@K": 0.0672, "NDCG@K": 0.1125, "MAP@K": 0.0740, "HitRate@K": 0.3090, "Coverage@K": 0.2140},
            {"Model": "Hybrid", "K": 10, "Precision@K": 0.0655, "Recall@K": 0.1160, "F1@K": 0.0695, "NDCG@K": 0.1168, "MAP@K": 0.0665, "HitRate@K": 0.4020, "Coverage@K": 0.2910},
            {"Model": "Hybrid", "K": 20, "Precision@K": 0.0472, "Recall@K": 0.1610, "F1@K": 0.0628, "NDCG@K": 0.1280, "MAP@K": 0.0660, "HitRate@K": 0.4950, "Coverage@K": 0.3980},
        ]
    )

    return {
        "is_demo": True,
        "selected_features": demo_movies,
        "cosine_sim": cos_sim,
        "final_P": P,
        "final_Q": Q,
        "final_user_bias": bu,
        "final_movie_bias": bi,
        "final_global_mean": mu,
        "final_user_to_idx": user_to_idx,
        "final_movie_to_idx": movie_to_idx,
        "final_movie_ids": movie_ids,
        "user_movie_ratings": ratings_df,
        "all_metrics_df": eval_df,
        "rmse": 0.7925,
        "mae": 0.5953,
        "r2": 0.4319,
    }


def minmax_norm(arr: np.ndarray) -> np.ndarray:
    span = np.ptp(arr)
    if span == 0:
        return np.zeros_like(arr, dtype=np.float32)
    return (arr - arr.min()) / span


def get_adaptive_weights(rating_count: int):
    if rating_count < 10:
        return 0.75, 0.25, "Cold-Start (<10 ratings)"
    if rating_count > 100:
        return 0.35, 0.65, "Active User (>100 ratings)"
    return 0.50, 0.50, "Warm User (10-100 ratings)"


def recommend(engine, movie_title: str, user_id: int, mode: str, top_n: int, exclude_watched: bool, custom_cw=None):
    sf = engine["selected_features"]
    cos_sim = engine["cosine_sim"]
    movie_ids = engine["final_movie_ids"]
    movie_to_cb_idx = {int(mid): i for i, mid in enumerate(sf["tmdbId"])}
    mf_to_cb = np.array([movie_to_cb_idx[int(mid)] for mid in movie_ids], dtype=np.int32)

    # 1. Content scores for selected movie
    match = sf[sf["title"].str.lower() == movie_title.lower()]
    if match.empty:
        return pd.DataFrame(), (0.5, 0.5, "N/A")
    query_tmdb_id = int(match.iloc[0]["tmdbId"])
    query_cb_idx = int(match.index[0])
    cb_raw = cos_sim[query_cb_idx].toarray().flatten()[mf_to_cb]
    cb_norm = minmax_norm(cb_raw)

    # 2. Collaborative scores for selected user
    u_idx = engine["final_user_to_idx"][user_id]
    cf_raw = (
        engine["final_global_mean"]
        + engine["final_user_bias"][u_idx]
        + engine["final_movie_bias"]
        + np.dot(engine["final_Q"], engine["final_P"][u_idx])
    )
    cf_raw = np.clip(cf_raw, 0.5, 5.0)
    cf_norm = minmax_norm(cf_raw)

    # 3. Weights
    ratings_df = engine["user_movie_ratings"]
    user_history = ratings_df[ratings_df["userId"] == user_id]
    cw, colw, profile_state = get_adaptive_weights(len(user_history))
    if custom_cw is not None:
        cw = custom_cw
        colw = 1.0 - custom_cw

    if mode == "Content-Based Only":
        final_score = cb_norm
    elif mode == "Collaborative Filtering Only":
        final_score = cf_norm
    else:
        final_score = cw * cb_norm + colw * cf_norm

    # Build result frame
    res = pd.DataFrame(
        {
            "tmdbId": movie_ids,
            "Content Score": np.round(cb_norm, 4),
            "Collaborative Score": np.round(cf_norm, 4),
            "Predicted Rating": np.round(cf_raw, 2),
            "Hybrid Score": np.round(final_score, 4),
        }
    )

    # Exclude query movie itself
    res = res[res["tmdbId"] != query_tmdb_id]

    if exclude_watched:
        watched_ids = set(user_history["tmdbId"].tolist())
        res = res[~res["tmdbId"].isin(watched_ids)]

    meta_cols = [c for c in ["tmdbId", "title", "genres_text", "director_text", "vote_average", "release_year"] if c in sf.columns]
    res = res.merge(sf[meta_cols].drop_duplicates("tmdbId"), on="tmdbId", how="left")
    res = res.sort_values("Hybrid Score", ascending=False).head(top_n).reset_index(drop=True)
    res.index = res.index + 1
    return res, (cw, colw, profile_state)


# ---------------------------------------------------------------------------
# Main App Layout
# ---------------------------------------------------------------------------
engine = load_engine()
sf = engine["selected_features"]
ratings_df = engine["user_movie_ratings"]

# Sidebar
st.sidebar.title("🎬 Hybrid Recommender")
if engine["is_demo"]:
    st.sidebar.warning(
        "Running in **Built-in Demo Mode**. To use your full 4,634-movie Colab model, export `artifacts/` from Colab (see instructions below)."
    )
else:
    st.sidebar.success("Connected to **Full Trained Colab Model**!")

st.sidebar.subheader("Recommendation Controls")
movie_titles = sorted(sf["title"].dropna().unique().tolist())
default_movie_idx = movie_titles.index("Avatar") if "Avatar" in movie_titles else 0
selected_movie = st.sidebar.selectbox("Reference Movie (Content Seed)", movie_titles, index=default_movie_idx)

available_users = sorted(list(engine["final_user_to_idx"].keys()))
selected_user = st.sidebar.selectbox("Target User ID (Collaborative Profile)", available_users, index=0)

mode = st.sidebar.radio(
    "Recommendation Mode",
    ["Adaptive Hybrid", "Content-Based Only", "Collaborative Filtering Only"],
)
top_n = st.sidebar.slider("Top-N Recommendations", min_value=5, max_value=min(20, len(sf) - 1), value=min(10, len(sf) - 1))
exclude_watched = st.sidebar.checkbox("Exclude Already Watched Movies", value=True)

use_custom_weights = st.sidebar.checkbox("Override Adaptive Weights Manually", value=False)
custom_cw = st.sidebar.slider("Content Weight", 0.0, 1.0, 0.50, 0.05) if use_custom_weights else None

# Header
st.title("🎬 Hybrid Movie Recommendation System Dashboard")
st.caption("Combining **TF-IDF + Cosine Similarity** (Content-Based) with **Biased Matrix Factorization / SVD** (Collaborative Filtering)")

# Top KPI Row
user_rating_count = len(ratings_df[ratings_df["userId"] == selected_user])
cw, colw, profile_state = get_adaptive_weights(user_rating_count)
if custom_cw is not None:
    cw, colw = custom_cw, 1.0 - custom_cw

c1, c2, c3, c4 = st.columns(4)
with c1:
    st.markdown(f'<div class="metric-card"><div class="metric-label">Total Movies</div><div class="metric-value">{len(sf):,}</div></div>', unsafe_allow_html=True)
with c2:
    st.markdown(f'<div class="metric-card"><div class="metric-label">Trained Users</div><div class="metric-value">{len(available_users):,}</div></div>', unsafe_allow_html=True)
with c3:
    st.markdown(f'<div class="metric-card"><div class="metric-label">Test RMSE / MAE</div><div class="metric-value">{engine.get("rmse", 0.7925):.4f} / {engine.get("mae", 0.5953):.4f}</div></div>', unsafe_allow_html=True)
with c4:
    st.markdown(f'<div class="metric-card"><div class="metric-label">Active Weights (CB / CF)</div><div class="metric-value">{cw:.2f} / {colw:.2f}</div></div>', unsafe_allow_html=True)

# Tabs
tab1, tab2, tab3, tab4 = st.tabs(
    ["🎯 Hybrid Recommendations", "🔍 Movie Explorer", "📊 Model Evaluation", "👤 User Profile"]
)

# ---------------------------------------------------------------------------
# TAB 1: Recommendations
# ---------------------------------------------------------------------------
with tab1:
    st.subheader(f"Top {top_n} Recommendations for User `{selected_user}` based on *{selected_movie}*")
    badge_cls = "badge-cold" if user_rating_count < 10 else ("badge-active" if user_rating_count > 100 else "badge-warm")
    st.markdown(
        f'User Profile State: <span class="{badge_cls}">{profile_state}</span> &nbsp;|&nbsp; '
        f'Rated Movies: **{user_rating_count}** &nbsp;|&nbsp; Mode: **{mode}**',
        unsafe_allow_html=True,
    )

    recs, _ = recommend(engine, selected_movie, selected_user, mode, top_n, exclude_watched, custom_cw)
    if recs.empty:
        st.info("No recommendations found with current filters.")
    else:
        display_cols = [c for c in ["title", "genres_text", "director_text", "vote_average", "Predicted Rating", "Content Score", "Collaborative Score", "Hybrid Score"] if c in recs.columns]
        st.dataframe(recs[display_cols], width="stretch")

        # Score breakdown chart
        fig = go.Figure()
        fig.add_trace(go.Bar(name="Content Score", x=recs["title"], y=recs["Content Score"], marker_color="#38bdf8"))
        fig.add_trace(go.Bar(name="Collaborative Score", x=recs["title"], y=recs["Collaborative Score"], marker_color="#34d399"))
        fig.add_trace(go.Scatter(name="Hybrid Score", x=recs["title"], y=recs["Hybrid Score"], mode="lines+markers", line=dict(color="#f59e0b", width=3)))
        fig.update_layout(
            barmode="group",
            title="Recommendation Score Breakdown (Content vs Collaborative vs Hybrid)",
            xaxis_title="Recommended Movie",
            yaxis_title="Normalized Score",
            height=420,
            template="plotly_dark",
        )
        st.plotly_chart(fig, width="stretch")

# ---------------------------------------------------------------------------
# TAB 2: Movie Explorer
# ---------------------------------------------------------------------------
with tab2:
    movie_row = sf[sf["title"] == selected_movie].iloc[0]
    st.subheader(f"🎥 {movie_row['title']}")
    col_a, col_b = st.columns([2, 1])
    with col_a:
        if "overview" in movie_row and pd.notna(movie_row["overview"]):
            st.write("**Overview:**", movie_row["overview"])
        if "genres_text" in movie_row:
            st.write("**Genres:**", movie_row["genres_text"])
        if "director_text" in movie_row:
            st.write("**Director:**", movie_row["director_text"])
        if "cast_text" in movie_row:
            st.write("**Top Cast:**", movie_row["cast_text"])
    with col_b:
        st.metric("TMDB Rating", f"{movie_row.get('vote_average', 'N/A')}")
        st.metric("Popularity", f"{round(float(movie_row.get('popularity', 0)), 2)}")
        if "release_year" in movie_row and pd.notna(movie_row["release_year"]):
            st.metric("Release Year", f"{int(movie_row['release_year'])}")

    st.divider()
    st.subheader(f"Pure Content-Based Similar Movies to *{selected_movie}*")
    cb_recs, _ = recommend(engine, selected_movie, selected_user, "Content-Based Only", top_n, False, None)
    st.dataframe(cb_recs[[c for c in ["title", "genres_text", "director_text", "Content Score"] if c in cb_recs.columns]], width="stretch")

# ---------------------------------------------------------------------------
# TAB 3: Model Evaluation
# ---------------------------------------------------------------------------
with tab3:
    st.subheader("📈 Comparative Model Evaluation (Unified Test Cohort)")
    eval_df = engine["all_metrics_df"]

    k_choice = st.selectbox("Select Evaluation Cutoff (K)", sorted(eval_df["K"].unique().tolist()), index=1 if 10 in eval_df["K"].values else 0)
    k_df = eval_df[eval_df["K"] == k_choice].drop(columns=["K"]).reset_index(drop=True)
    st.dataframe(k_df.style.highlight_max(axis=0, subset=[c for c in k_df.columns if c != "Model"], color="#065f46"), width="stretch")

    col_p1, col_p2 = st.columns(2)
    with col_p1:
        melted = k_df.melt(id_vars="Model", value_vars=["Precision@K", "Recall@K", "F1@K", "NDCG@K", "MAP@K"], var_name="Metric", value_name="Score")
        fig_bar = px.bar(melted, x="Metric", y="Score", color="Model", barmode="group", title=f"Ranking Metrics Comparison (K = {k_choice})", template="plotly_dark")
        st.plotly_chart(fig_bar, width="stretch")

    with col_p2:
        fig_k = px.line(eval_df, x="K", y="NDCG@K", color="Model", markers=True, title="NDCG@K Across Cutoff Values", template="plotly_dark")
        st.plotly_chart(fig_k, width="stretch")

    with st.expander("How to Export Full Colab Artifacts for This Dashboard"):
        st.code(
            """# Run this cell at the end of your Colab notebook, then download the 'artifacts' folder:
import os, pickle
from scipy.sparse import save_npz

os.makedirs("artifacts", exist_ok=True)
save_npz("artifacts/cosine_sim.npz", cosine_sim)
export_cols = [c for c in ["tmdbId", "title", "genres_text", "director_text", "cast_text", "overview", "popularity", "vote_average", "release_year"] if c in selected_features.columns]
with open("artifacts/model_artifacts.pkl", "wb") as f:
    pickle.dump({
        "selected_features": selected_features[export_cols],
        "final_P": final_P,
        "final_Q": final_Q,
        "final_user_bias": final_user_bias,
        "final_movie_bias": final_movie_bias,
        "final_global_mean": final_global_mean,
        "final_user_to_idx": final_user_to_idx,
        "final_movie_to_idx": final_movie_to_idx,
        "final_movie_ids": final_movie_ids,
        "user_movie_ratings": final_train_data,
        "all_metrics_df": all_metrics_df,
        "rmse": float(final_test_rmse),
        "mae": float(final_test_mae),
        "r2": float(final_test_r2),
    }, f)
print("Exported artifacts/ successfully!")""",
            language="python",
        )

# ---------------------------------------------------------------------------
# TAB 4: User Profile
# ---------------------------------------------------------------------------
with tab4:
    st.subheader(f"👤 User `{selected_user}` Rating History")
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
        m2.metric("Average Rating Given", f"{u_hist['rating'].mean():.2f}")
        m3.metric("Profile Type", profile_state)
        st.dataframe(u_hist[[c for c in ["title", "genres_text", "rating"] if c in u_hist.columns]].head(25), width="stretch")
