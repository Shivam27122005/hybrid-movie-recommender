"""
Dedicated Content-Based Recommendation Pipeline for Anime & TV Shows / Web Series.
Completely isolated from the trained Movie TF-IDF + Biased SVD model so incompatible
feature spaces are never mixed.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from ml.feature_pipeline import clean_text


class AnimeTVRecommender:
    """Separate TF-IDF + Cosine Similarity pipeline for Anime and TV/Web Series."""

    @staticmethod
    def _build_text_doc(item: dict[str, Any]) -> str:
        genres = " ".join(str(g).lower().replace(" ", "") for g in (item.get("genres") or []))
        directors = " ".join(str(d).lower().replace(" ", "") for d in (item.get("directors") or []))
        keywords = " ".join(str(k).lower().replace(" ", "") for k in (item.get("keywords") or []))
        overview = clean_text(item.get("overview") or "")
        title = clean_text(item.get("title") or "")
        return f"{genres} {genres} {directors} {keywords} {overview} {title}".strip()

    @staticmethod
    def _build_explanation(seed: dict[str, Any], cand: dict[str, Any]) -> str:
        seed_g = {g.lower() for g in (seed.get("genres") or [])}
        cand_g = {g.lower() for g in (cand.get("genres") or [])}
        shared_g = sorted(seed_g.intersection(cand_g))
        if shared_g:
            return f"Recommended because it shares {', '.join(g.title() for g in shared_g[:3])} genres and similar narrative themes."
        return "Recommended based on TF-IDF semantic similarity in synopsis, studio/creator, and themes."

    def recommend(self, seed_details: dict[str, Any], candidates: list[dict[str, Any]], top_n: int = 10) -> tuple[pd.DataFrame, dict[str, Any]]:
        filtered = [c for c in candidates if int(c["id"]) != int(seed_details["id"])]
        if not filtered:
            return pd.DataFrame(), {
                "path": f"Separate {seed_details.get('category', 'Series')} Content-Based Pipeline",
                "is_unseen_fallback": True,
            }

        seed_doc = self._build_text_doc(seed_details)
        cand_docs = [self._build_text_doc(c) for c in filtered]
        corpus = [seed_doc] + cand_docs

        vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
        mat = vec.fit_transform(corpus)
        sims = cosine_similarity(mat[0:1], mat[1:]).flatten()

        # Blend TF-IDF similarity with normalized rating signal if similarity ties occur
        max_s = float(sims.max()) if len(sims) else 1.0
        norm_sims = (sims / max_s) if max_s > 0 else sims

        rows = []
        for idx, cand in enumerate(filtered):
            rows.append(
                {
                    "tmdbId": int(cand["id"]),
                    "title": cand["title"],
                    "category": cand.get("category", seed_details.get("category", "Series")),
                    "genres_text": " ".join(g.lower().replace(" ", "") for g in (cand.get("genres") or [])),
                    "director_text": " ".join(d.lower().replace(" ", "") for d in (cand.get("directors") or [])),
                    "vote_average": float(cand.get("vote_average") or 0.0),
                    "release_year": cand.get("release_year", "N/A"),
                    "original_language": cand.get("original_language", "N/A"),
                    "poster_url": cand.get("poster_url"),
                    "Content Score": round(float(sims[idx]), 4),
                    "Hybrid Score": round(float(norm_sims[idx]), 4),
                    "Predicted Rating": np.nan,
                    "Explanation": self._build_explanation(seed_details, cand),
                }
            )

        df = pd.DataFrame(rows).sort_values(["Content Score", "vote_average"], ascending=[False, False]).head(top_n).reset_index(drop=True)
        df.index = df.index + 1
        return df, {
            "path": f"Dedicated {seed_details.get('category', 'Anime/TV')} TF-IDF Content Pipeline (Isolated from Movie SVD)",
            "is_unseen_fallback": True,
        }
