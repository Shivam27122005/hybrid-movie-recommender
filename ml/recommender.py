"""
Core Hybrid & Dynamic Movie Recommendation Engine.
Preserves:
  - Existing trained TF-IDF / Cosine Similarity + Biased SVD Hybrid model
  - Dynamic Content-Based Fallback for unseen movies (no fake collaborative scores)
  - Metadata-grounded AI explanations (no hallucinated facts)
"""

from __future__ import annotations

import pickle
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import load_npz
from sklearn.metrics.pairwise import cosine_similarity

from ml.feature_pipeline import MovieFeaturePipeline

STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "into", "their", "about",
    "after", "when", "where", "which", "while", "being", "have", "will", "they",
    "them", "then", "than", "also", "over", "under", "through", "movie", "film",
    "story", "who", "his", "her", "she", "him", "are", "was", "were", "has", "had",
}


def minmax_norm(arr: np.ndarray) -> np.ndarray:
    span = np.ptp(arr)
    if span == 0:
        return np.zeros_like(arr, dtype=np.float32)
    return (arr - arr.min()) / span


def get_adaptive_weights(rating_count: int) -> tuple[float, float, str]:
    if rating_count < 10:
        return 0.75, 0.25, "Cold-Start (<10 ratings)"
    if rating_count > 100:
        return 0.35, 0.65, "Active User (>100 ratings)"
    return 0.50, 0.50, "Warm User (10-100 ratings)"


def _extract_theme_words(text: str) -> set[str]:
    words = re.findall(r"[a-z]{4,}", (text or "").lower())
    return {w for w in words if w not in STOPWORDS}


class HybridRecommenderEngine:
    """Unified recommendation engine for both trained and unseen movies."""

    def __init__(self, artifacts_dir: Path) -> None:
        self.artifacts_dir = artifacts_dir
        self.pipeline = MovieFeaturePipeline()
        self.is_demo = True

        self.selected_features: pd.DataFrame = pd.DataFrame()
        self.cosine_sim = None
        self.final_P = None
        self.final_Q = None
        self.final_user_bias = None
        self.final_movie_bias = None
        self.final_global_mean = 3.5
        self.final_user_to_idx: dict[int, int] = {}
        self.final_movie_to_idx: dict[int, int] = {}
        self.final_movie_ids: np.ndarray = np.array([], dtype=np.int64)
        self.user_movie_ratings: pd.DataFrame = pd.DataFrame()
        self.all_metrics_df: pd.DataFrame = pd.DataFrame()
        self.rmse = 0.7925
        self.mae = 0.5953
        self.r2 = 0.4319

        self._cb_id_to_idx: dict[int, int] = {}
        self._load()

    def _load(self) -> None:
        meta_path = self.artifacts_dir / "model_artifacts.pkl"
        cos_path = self.artifacts_dir / "cosine_sim.npz"

        if meta_path.exists() and cos_path.exists():
            with open(meta_path, "rb") as f:
                data = pickle.load(f)
            self.selected_features = data["selected_features"].reset_index(drop=True)
            self.cosine_sim = load_npz(cos_path)
            self.final_P = data["final_P"]
            self.final_Q = data["final_Q"]
            self.final_user_bias = data["final_user_bias"]
            self.final_movie_bias = data["final_movie_bias"]
            self.final_global_mean = float(data["final_global_mean"])
            self.final_user_to_idx = {int(k): int(v) for k, v in data["final_user_to_idx"].items()}
            self.final_movie_to_idx = {int(k): int(v) for k, v in data["final_movie_to_idx"].items()}
            self.final_movie_ids = np.asarray(data["final_movie_ids"], dtype=np.int64)
            self.user_movie_ratings = data["user_movie_ratings"]
            self.all_metrics_df = data["all_metrics_df"]
            self.rmse = float(data.get("rmse", 0.7925))
            self.mae = float(data.get("mae", 0.5953))
            self.r2 = float(data.get("r2", 0.4319))
            self.is_demo = False
        else:
            self._load_demo_fallback()

        self._cb_id_to_idx = {int(mid): i for i, mid in enumerate(self.selected_features["tmdbId"])}
        self.pipeline.fit(self.selected_features)

    def _load_demo_fallback(self) -> None:
        demo_movies = pd.DataFrame(
            [
                (19995, "Avatar", "action adventure fantasy sciencefiction", "jamescameron", "samworthington zoesaldana", 8.0, 150.4, 2009, "A paraplegic Marine dispatched to the moon Pandora on a unique mission."),
                (54138, "Star Trek Into Darkness", "action adventure sciencefiction", "jjabrams", "chrispine zacharyquinto", 7.4, 78.2, 2013, "After the crew of the Enterprise find an unstoppable force of terror from within."),
                (76757, "Jupiter Ascending", "sciencefiction fantasy action adventure", "lanawachowski", "milakunis channingtatum", 5.2, 85.3, 2015, "A young woman discovers her destiny as an heiress of intergalactic nobility."),
                (18, "The Fifth Element", "adventure fantasy action thriller sciencefiction", "lucbesson", "brucewillis millajovovich", 7.3, 109.5, 1997, "In the colorful future, a cab driver unwittingly becomes the central figure in the search for a legendary cosmic weapon."),
                (27205, "Inception", "action thriller sciencefiction mystery adventure", "christophernolan", "leonardodicaprio josephgordonlevitt", 8.1, 167.5, 2010, "A thief who steals corporate secrets through dream-sharing technology."),
                (157336, "Interstellar", "adventure drama sciencefiction", "christophernolan", "matthewmcconaughey annehathaway", 8.1, 724.2, 2014, "A team of explorers travel through a wormhole in space in an attempt to ensure humanity's survival."),
                (155, "The Dark Knight", "drama action crime thriller", "christophernolan", "christianbale heathledger", 8.2, 187.3, 2008, "Batman raises the stakes in his war on crime against the Joker."),
                (49026, "The Dark Knight Rises", "action crime drama thriller", "christophernolan", "christianbale tomhardy", 7.6, 112.3, 2012, "Eight years after the Joker's reign of anarchy, Batman is forced out of exile."),
                (272, "Batman Begins", "action crime drama", "christophernolan", "christianbale liamneeson", 7.5, 115.0, 2005, "Driven by tragedy, billionaire Bruce Wayne dedicates his life to uncovering corruption."),
                (862, "Toy Story", "animation comedy family", "johnlasseter", "tomhanks timallen", 7.7, 73.6, 1995, "Led by Woody, Andy's toys live happily in his room until Buzz Lightyear arrives."),
                (11, "Star Wars", "adventure action sciencefiction", "georgelucas", "markhamill harrisonford", 8.1, 126.3, 1977, "Princess Leia is captured and held hostage by the evil Imperial forces."),
                (1891, "The Empire Strikes Back", "adventure action sciencefiction", "irvinkershner", "markhamill harrisonford", 8.2, 78.5, 1980, "The epic saga continues as Luke Skywalker trains with Jedi Master Yoda."),
                (603, "The Matrix", "action sciencefiction", "lanawachowski", "keanureeves laurencefishburne", 7.9, 104.3, 1999, "A computer hacker learns from mysterious rebels about the true nature of his reality."),
                (597, "Titanic", "drama romance thriller", "jamescameron", "leonardodicaprio katewinslet", 7.5, 100.0, 1997, "A seventeen-year-old aristocrat falls in love with a kind but poor artist aboard the luxurious Titanic."),
                (680, "Pulp Fiction", "thriller crime", "quentintarantino", "johntravolta samuelljackson", 8.3, 121.4, 1994, "The lives of two mob hitmen, a boxer, and a pair of diner bandits intertwine."),
            ],
            columns=["tmdbId", "title", "genres_text", "director_text", "cast_text", "vote_average", "popularity", "release_year", "overview"],
        )
        self.selected_features = demo_movies
        rng = np.random.default_rng(42)
        n_users, n_movies, k = 30, len(demo_movies), 8
        sample_users = np.arange(1, n_users + 1)
        self.final_user_to_idx = {int(u): i for i, u in enumerate(sample_users)}
        self.final_movie_ids = demo_movies["tmdbId"].to_numpy(dtype=np.int64)
        self.final_movie_to_idx = {int(m): i for i, m in enumerate(self.final_movie_ids)}
        self.final_P = rng.normal(0, 0.2, (n_users, k)).astype(np.float32)
        self.final_Q = rng.normal(0, 0.2, (n_movies, k)).astype(np.float32)
        self.final_user_bias = rng.normal(0, 0.15, n_users).astype(np.float32)
        self.final_movie_bias = (demo_movies["vote_average"].to_numpy() - 7.5).astype(np.float32) * 0.4
        self.final_global_mean = 3.65

        rows = []
        for u in sample_users:
            for mi in rng.choice(n_movies, size=rng.integers(4, 9), replace=False):
                r = float(np.clip(np.round((self.final_global_mean + self.final_user_bias[u - 1] + self.final_movie_bias[mi] + np.dot(self.final_P[u - 1], self.final_Q[mi])) * 2) / 2, 1.0, 5.0))
                rows.append({"userId": int(u), "tmdbId": int(self.final_movie_ids[mi]), "rating": r})
        self.user_movie_ratings = pd.DataFrame(rows)
        self.all_metrics_df = pd.DataFrame(
            [
                {"Model": "Content-Based", "K": 10, "Precision@K": 0.0465, "Recall@K": 0.0790, "F1@K": 0.0585, "NDCG@K": 0.0760, "MAP@K": 0.0450, "HitRate@K": 0.3010, "Coverage@K": 0.3820},
                {"Model": "Collaborative Filtering", "K": 10, "Precision@K": 0.0550, "Recall@K": 0.0951, "F1@K": 0.0572, "NDCG@K": 0.0966, "MAP@K": 0.0542, "HitRate@K": 0.3466, "Coverage@K": 0.2250},
                {"Model": "Hybrid", "K": 10, "Precision@K": 0.0655, "Recall@K": 0.1160, "F1@K": 0.0695, "NDCG@K": 0.1168, "MAP@K": 0.0665, "HitRate@K": 0.4020, "Coverage@K": 0.2910},
            ]
        )
        self.cosine_sim = cosine_similarity(self.pipeline.fit(self.selected_features), dense_output=False)
        self.is_demo = True

    def is_in_trained_dataset(self, tmdb_id: int) -> bool:
        return int(tmdb_id) in self._cb_id_to_idx and int(tmdb_id) in self.final_movie_to_idx

    @staticmethod
    def build_metadata_explanation(seed_meta: dict[str, Any], rec_row: pd.Series, is_hybrid: bool) -> str:
        """Generate a factual explanation strictly from actual overlapping metadata."""
        seed_genres = {g.lower().replace(" ", "") for g in seed_meta.get("genres", [])}
        rec_genres = {g.lower() for g in str(rec_row.get("genres_text", "")).split() if g}
        shared_genres = sorted(seed_genres.intersection(rec_genres))

        seed_dirs = {d.lower().replace(" ", "") for d in seed_meta.get("directors", [])}
        rec_dirs = {d.lower() for d in str(rec_row.get("director_text", "")).split() if d}
        shared_dirs = seed_dirs.intersection(rec_dirs)

        seed_cast = {c.lower().replace(" ", "") for c in seed_meta.get("cast", [])}
        rec_cast = {c.lower() for c in str(rec_row.get("cast_text", "")).split() if c}
        shared_cast = seed_cast.intersection(rec_cast)

        seed_themes = _extract_theme_words(seed_meta.get("overview", ""))
        rec_themes = _extract_theme_words(str(rec_row.get("overview", "")))
        shared_themes = sorted(seed_themes.intersection(rec_themes))[:3]

        reasons = []
        if shared_genres:
            reasons.append(f"shared genres ({', '.join(g.title() for g in shared_genres[:3])})")
        if shared_dirs:
            reasons.append("same director")
        if shared_cast:
            reasons.append("overlapping cast")
        if shared_themes:
            reasons.append(f"similar story themes ({', '.join(shared_themes)})")

        if reasons:
            base = "Recommended because it features " + ", ".join(reasons) + "."
        else:
            base = "Recommended based on overall TF-IDF semantic similarity in plot and metadata."

        if is_hybrid and pd.notna(rec_row.get("Predicted Rating")):
            base += f" Collaborative SVD also predicts a {float(rec_row['Predicted Rating']):.2f}★ user rating."
        return base

    def recommend_existing_movie(
        self,
        tmdb_id: int,
        user_id: int,
        mode: str = "Adaptive Hybrid",
        top_n: int = 10,
        exclude_watched: bool = True,
        custom_cw: float | None = None,
    ) -> tuple[pd.DataFrame, dict[str, Any]]:
        """Path A: Preserved Hybrid (Content + Biased SVD) for movies in the trained dataset."""
        sf = self.selected_features
        mf_to_cb = np.array([self._cb_id_to_idx[int(mid)] for mid in self.final_movie_ids], dtype=np.int32)
        query_cb_idx = self._cb_id_to_idx[int(tmdb_id)]

        cb_raw = self.cosine_sim[query_cb_idx].toarray().flatten()[mf_to_cb]
        cb_norm = minmax_norm(cb_raw)

        if user_id not in self.final_user_to_idx:
            user_id = next(iter(self.final_user_to_idx.keys()))
        u_idx = self.final_user_to_idx[user_id]

        cf_raw = (
            self.final_global_mean
            + self.final_user_bias[u_idx]
            + self.final_movie_bias
            + np.dot(self.final_Q, self.final_P[u_idx])
        )
        cf_raw = np.clip(cf_raw, 0.5, 5.0)
        cf_norm = minmax_norm(cf_raw)

        user_history = self.user_movie_ratings[self.user_movie_ratings["userId"] == user_id]
        cw, colw, profile_state = get_adaptive_weights(len(user_history))
        if custom_cw is not None:
            cw, colw = custom_cw, 1.0 - custom_cw

        if mode == "Content-Based Only":
            final_score = cb_norm
        elif mode == "Collaborative Filtering Only":
            final_score = cf_norm
        elif mode == "Equal Hybrid (0.5 / 0.5)":
            cw, colw = 0.5, 0.5
            final_score = 0.5 * cb_norm + 0.5 * cf_norm
        else:
            final_score = cw * cb_norm + colw * cf_norm

        res = pd.DataFrame(
            {
                "tmdbId": self.final_movie_ids,
                "Content Score": np.round(cb_norm, 4),
                "Collaborative Score": np.round(cf_norm, 4),
                "Predicted Rating": np.round(cf_raw, 2),
                "Hybrid Score": np.round(final_score, 4),
            }
        )
        res = res[res["tmdbId"] != int(tmdb_id)]
        if exclude_watched:
            watched_ids = set(user_history["tmdbId"].tolist())
            res = res[~res["tmdbId"].isin(watched_ids)]

        meta_cols = [c for c in ["tmdbId", "title", "genres_text", "director_text", "cast_text", "overview", "vote_average", "release_year"] if c in sf.columns]
        res = res.merge(sf[meta_cols].drop_duplicates("tmdbId"), on="tmdbId", how="left")
        res = res.sort_values("Hybrid Score", ascending=False).head(top_n).reset_index(drop=True)

        seed_row = sf.iloc[query_cb_idx]
        seed_meta = {
            "genres": str(seed_row.get("genres_text", "")).split(),
            "directors": str(seed_row.get("director_text", "")).split(),
            "cast": str(seed_row.get("cast_text", "")).split(),
            "overview": str(seed_row.get("overview", "")),
        }
        res["Explanation"] = res.apply(
            lambda r: self.build_metadata_explanation(seed_meta, r, is_hybrid=(mode != "Content-Based Only")),
            axis=1,
        )
        res.index = res.index + 1
        return res, {
            "path": "Existing Dataset • Hybrid (Content + Biased SVD)",
            "is_unseen_fallback": False,
            "content_weight": cw,
            "collab_weight": colw,
            "profile_state": profile_state,
        }

    def recommend_unseen_movie(self, movie_details: dict[str, Any], top_n: int = 10) -> tuple[pd.DataFrame, dict[str, Any]]:
        """
        Path B: Dynamic Content-Based Fallback for unseen movies (e.g. Dhurandhar).
        Transforms metadata into the trained TF-IDF space and computes cosine similarity
        against existing catalog vectors without fabricating collaborative scores.
        """
        query_vec = self.pipeline.transform_dynamic_movie(movie_details)
        sim_scores = cosine_similarity(query_vec, self.pipeline.content_matrix).flatten()

        sf = self.selected_features.copy()
        sf["Content Score"] = np.round(sim_scores, 4)
        sf["Hybrid Score"] = np.round(minmax_norm(sim_scores), 4)
        sf["Collaborative Score"] = np.nan
        sf["Predicted Rating"] = np.nan

        sf = sf[sf["tmdbId"] != int(movie_details["tmdbId"])]
        sf = sf.sort_values("Content Score", ascending=False).head(top_n).reset_index(drop=True)
        sf["Explanation"] = sf.apply(
            lambda r: self.build_metadata_explanation(movie_details, r, is_hybrid=False),
            axis=1,
        )
        sf.index = sf.index + 1
        return sf, {
            "path": "Unseen Movie • Dynamic Content-Based Fallback (TF-IDF + Cosine Similarity)",
            "is_unseen_fallback": True,
            "content_weight": 1.0,
            "collab_weight": 0.0,
            "profile_state": "Content-Based Only (No Collaborative Factors for Unseen Item)",
        }

    def recommend_dynamic(
        self,
        movie_details: dict[str, Any],
        user_id: int | None = None,
        mode: str = "Adaptive Hybrid",
        top_n: int = 10,
        exclude_watched: bool = True,
        custom_cw: float | None = None,
    ) -> tuple[pd.DataFrame, dict[str, Any]]:
        """Route automatically between Existing Hybrid Path and Unseen Content-Based Fallback."""
        tmdb_id = int(movie_details["tmdbId"])
        if self.is_in_trained_dataset(tmdb_id):
            uid = user_id if user_id is not None else next(iter(self.final_user_to_idx.keys()))
            return self.recommend_existing_movie(
                tmdb_id=tmdb_id,
                user_id=uid,
                mode=mode,
                top_n=top_n,
                exclude_watched=exclude_watched,
                custom_cw=custom_cw,
            )
        return self.recommend_unseen_movie(movie_details=movie_details, top_n=top_n)
