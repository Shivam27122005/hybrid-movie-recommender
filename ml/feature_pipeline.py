"""
Feature extraction & TF-IDF transformation pipeline matching the trained Colab model.
Fits once on the base dataset at startup and transforms unseen dynamic movies
into the exact same L2-normalized sparse feature space without refitting.
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MinMaxScaler, normalize

FEATURE_WEIGHTS = {
    "genres": 0.30,
    "keywords": 0.35,
    "cast": 0.12,
    "director": 0.13,
    "overview": 0.10,
}


def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def clean_entity_token(text: str) -> str:
    """Collapse multi-word names/tags into single tokens (e.g., 'tom hanks' -> 'tomhanks')."""
    return clean_text(text).replace(" ", "")


class MovieFeaturePipeline:
    """Preserves the exact TF-IDF + numeric metadata space of the trained model."""

    def __init__(self) -> None:
        self.vectorizers: dict[str, TfidfVectorizer] = {}
        self.scaler = MinMaxScaler()
        self.content_matrix: csr_matrix | None = None
        self.is_fitted = False

    def fit(self, selected_features: pd.DataFrame) -> csr_matrix:
        """Fit vectorizers and scaler once on the training movie catalog."""
        df = selected_features.copy()
        n_rows = len(df)
        min_df_val = 1 if n_rows < 200 else 2
        max_df_val = 1.0 if n_rows < 200 else 0.80

        # Use keywords_text if present; otherwise fallback safely to empty string
        if "keywords_text" not in df.columns:
            df["keywords_text"] = ""

        feature_cols = {
            "genres": "genres_text",
            "keywords": "keywords_text",
            "cast": "cast_text",
            "director": "director_text",
            "overview": "overview",
        }

        self.vectorizers = {
            "genres": TfidfVectorizer(ngram_range=(1, 2)),
            "keywords": TfidfVectorizer(max_features=6000, min_df=min_df_val, sublinear_tf=True),
            "cast": TfidfVectorizer(ngram_range=(1, 2)),
            "director": TfidfVectorizer(),
            "overview": TfidfVectorizer(
                max_features=12000,
                stop_words="english",
                ngram_range=(1, 2),
                min_df=min_df_val,
                max_df=max_df_val,
                sublinear_tf=True,
            ),
        }

        weighted_matrices = []
        active_vectorizers: dict[str, TfidfVectorizer] = {}
        for key, col in feature_cols.items():
            series = df[col].fillna("").astype(str) if col in df.columns else pd.Series([""] * n_rows)
            if key == "overview":
                series = series.apply(clean_text)
            if not series.str.strip().any():
                continue
            vec = self.vectorizers[key]
            mat = vec.fit_transform(series)
            active_vectorizers[key] = vec
            weighted_matrices.append(mat * FEATURE_WEIGHTS[key])
        self.vectorizers = active_vectorizers

        pop_vals = df["popularity"].fillna(0.0).clip(lower=0.0) if "popularity" in df.columns else pd.Series([0.0] * n_rows)
        vote_vals = df["vote_average"].fillna(0.0) if "vote_average" in df.columns else pd.Series([0.0] * n_rows)
        numeric_df = pd.DataFrame(
            {
                "log_popularity": np.log1p(pop_vals.to_numpy(dtype=np.float32)),
                "vote_average": vote_vals.to_numpy(dtype=np.float32),
            }
        )
        numeric_scaled = self.scaler.fit_transform(numeric_df)
        weighted_matrices.append(csr_matrix(numeric_scaled) * 0.15)

        self.content_matrix = normalize(hstack(weighted_matrices, format="csr"), norm="l2")
        self.is_fitted = True
        return self.content_matrix

    @staticmethod
    def _tokens_to_text(items: list[str]) -> str:
        tokens = [clean_entity_token(x) for x in items if x]
        return " ".join(dict.fromkeys([t for t in tokens if t]))

    def transform_dynamic_movie(self, movie_details: dict[str, Any]) -> csr_matrix:
        """
        Transform a dynamically fetched TMDB movie into the existing TF-IDF + numeric space
        without refitting any vectorizer.
        """
        if not self.is_fitted:
            raise RuntimeError("MovieFeaturePipeline must be fitted before calling transform_dynamic_movie().")

        genres_text = self._tokens_to_text(movie_details.get("genres", []))
        keywords_text = self._tokens_to_text(movie_details.get("keywords", []))
        cast_text = self._tokens_to_text(movie_details.get("cast", [])[:4])
        director_text = self._tokens_to_text(movie_details.get("directors", []))
        overview_text = clean_text(movie_details.get("overview", ""))

        # If keywords are sparse on a new release, blend genres into keywords slot for stability
        if not keywords_text and genres_text:
            keywords_text = genres_text

        inputs = {
            "genres": genres_text,
            "keywords": keywords_text,
            "cast": cast_text,
            "director": director_text,
            "overview": overview_text,
        }

        weighted_parts = []
        for key, vec in self.vectorizers.items():
            text = inputs.get(key, "")
            mat = vec.transform([text])
            weighted_parts.append(mat * FEATURE_WEIGHTS[key])

        pop = max(0.0, float(movie_details.get("popularity") or 0.0))
        vote = float(movie_details.get("vote_average") or 0.0)
        numeric_df = pd.DataFrame({"log_popularity": [np.log1p(pop)], "vote_average": [vote]})
        numeric_scaled = self.scaler.transform(numeric_df)
        weighted_parts.append(csr_matrix(numeric_scaled) * 0.15)

        return normalize(hstack(weighted_parts, format="csr"), norm="l2")
