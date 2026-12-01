"""
Intelligent, typo-tolerant global entertainment search engine.
Combines:
  - RapidFuzz (Levenshtein / WRatio / QRatio) fuzzy matching
  - Algorithmic query repair (letter deduplication + prefix fallback, zero hardcoding)
  - TMDB /search/multi (Movies, TV Shows, Documentaries, Anime)
  - Jikan v4 API (comprehensive Anime coverage, no API key required)
  - Local 4,634-movie catalog index
  - Multi-signal ranking & "Did you mean?" detection
"""

from __future__ import annotations

import math
import re
import time
from typing import Any

import pandas as pd
from rapidfuzz import fuzz, process

from services.jikan_client import JikanClient, JikanRequestError
from services.tmdb_client import TMDBClient, TMDBConfigError, TMDBRequestError


def normalize_query(text: str) -> str:
    text = (text or "").strip().lower()
    text = re.sub(r"\s+", " ", text)
    return text


def _alnum_norm(text: str) -> str:
    return re.sub(r"[^a-z0-9\s]", "", normalize_query(text)).strip()


def _collapse_repeats(text: str) -> str:
    """Collapse repeated characters (e.g. 'narutoo' -> 'naruto')."""
    return re.sub(r"(.)\1+", r"\1", text)


class SmartSearchEngine:
    """Typo-tolerant multi-category search across Movies, Anime, TV Shows & Documentaries."""

    def __init__(
        self,
        catalog_df: pd.DataFrame,
        tmdb_client: TMDBClient,
        jikan_client: JikanClient,
        cache_ttl_seconds: int = 900,
    ) -> None:
        self.catalog_df = catalog_df
        self.tmdb = tmdb_client
        self.jikan = jikan_client
        self.cache_ttl = cache_ttl_seconds
        self._cache: dict[str, tuple[float, dict[str, Any]]] = {}

        # Precompute local title index for instant fuzzy matching
        self._local_titles: list[str] = catalog_df["title"].fillna("").astype(str).tolist()
        self._local_norm_map: dict[int, dict[str, Any]] = {}
        for idx, row in catalog_df.iterrows():
            self._local_norm_map[idx] = {
                "id": int(row["tmdbId"]),
                "tmdbId": int(row["tmdbId"]),
                "source": "local",
                "media_type": "movie",
                "category": "Movies",
                "title": str(row["title"]),
                "overview": str(row.get("overview", "")),
                "genres": str(row.get("genres_text", "")).split(),
                "directors": str(row.get("director_text", "")).split(),
                "genre_ids": [],
                "original_language": "EN",
                "release_date": "",
                "release_year": str(int(row["release_year"])) if "release_year" in row and pd.notna(row["release_year"]) else "N/A",
                "vote_average": round(float(row.get("vote_average") or 0.0), 1),
                "popularity": float(row.get("popularity") or 0.0),
                "poster_url": None,
                "in_trained_dataset": True,
            }

    def _get_cached(self, key: str) -> dict[str, Any] | None:
        entry = self._cache.get(key)
        if entry is None:
            return None
        ts, val = entry
        if time.time() - ts > self.cache_ttl:
            self._cache.pop(key, None)
            return None
        return val

    def _set_cached(self, key: str, value: dict[str, Any]) -> None:
        self._cache[key] = (time.time(), value)

    def _build_repair_queries(self, norm_q: str) -> list[str]:
        """Generate algorithmic fallback queries for typo recovery (no hardcoded titles)."""
        candidates = []
        collapsed = _collapse_repeats(norm_q)
        if collapsed != norm_q and len(collapsed) >= 3:
            candidates.append(collapsed)

        # Check local catalog fuzzy matches to recover known titles before hitting APIs
        local_hits = process.extract(norm_q, self._local_titles, scorer=fuzz.WRatio, limit=2)
        for title, score, _ in local_hits:
            if score >= 75:
                candidates.append(title)

        # Prefix fallback for missing/swapped middle characters (e.g. 'dhurndar' -> 'dhur')
        first_word = norm_q.split()[0] if norm_q.split() else norm_q
        if len(first_word) >= 5:
            candidates.append(first_word[:4])

        # Deduplicate preserving order
        seen = {norm_q}
        unique = []
        for c in candidates:
            cn = normalize_query(c)
            if cn and cn not in seen:
                seen.add(cn)
                unique.append(c)
        return unique[:2]

    def _score_candidate(self, norm_q: str, item: dict[str, Any]) -> tuple[float, float]:
        title_norm = _alnum_norm(item.get("title", ""))
        q_alnum = _alnum_norm(norm_q)
        if not title_norm or not q_alnum:
            return 0.0, 0.0

        q_ratio = fuzz.QRatio(q_alnum, title_norm)
        ts_ratio = fuzz.token_sort_ratio(q_alnum, title_norm)
        # Use partial_ratio only when query is a real multi-char prefix/substring of a longer title
        partial = fuzz.partial_ratio(q_alnum, title_norm) if (len(q_alnum) >= 4 and len(title_norm) > len(q_alnum) + 3 and q_alnum[:3] in title_norm) else q_ratio
        fuzzy_score = 0.55 * q_ratio + 0.30 * ts_ratio + 0.15 * partial

        exact_bonus = 45.0 if q_alnum == title_norm else 0.0
        prefix_bonus = 15.0 if title_norm.startswith(q_alnum) and q_alnum != title_norm else 0.0
        contains_bonus = 10.0 if (len(q_alnum) >= 4 and q_alnum in title_norm and not title_norm.startswith(q_alnum)) else 0.0
        pop_bonus = min(math.log1p(max(0.0, float(item.get("popularity") or 0.0))) * 2.5, 12.0)

        total_score = fuzzy_score + exact_bonus + prefix_bonus + contains_bonus + pop_bonus
        return total_score, fuzzy_score

    def search(
        self,
        query: str,
        category: str = "All",
        limit: int = 12,
        include_anime_api: bool = True,
    ) -> dict[str, Any]:
        norm_q = normalize_query(query)
        if len(norm_q) < 2:
            return {"query": query, "results": [], "did_you_mean": None, "errors": []}

        cache_key = f"smart:{norm_q}:{category}:{limit}:{include_anime_api}"
        cached = self._get_cached(cache_key)
        if cached is not None:
            return cached

        errors: list[str] = []
        pool: dict[tuple[str, int], dict[str, Any]] = {}

        def _add_items(items: list[dict[str, Any]]) -> None:
            for it in items:
                key = (it.get("category", "Movies"), int(it["id"]))
                # Prefer TMDB/Jikan metadata with poster over bare local entry
                existing = pool.get(key)
                if existing is None or (not existing.get("poster_url") and it.get("poster_url")):
                    pool[key] = it

        # 1. Local catalog fuzzy search (instant, always available)
        if category in ("All", "Movies"):
            local_matches = process.extract(norm_q, self._local_titles, scorer=fuzz.QRatio, limit=10)
            for _, score, idx in local_matches:
                if score >= 58:
                    _add_items([dict(self._local_norm_map[idx])])

        # 2. TMDB multi-search (Movies, TV Shows, Documentaries, TMDB Anime)
        if category in ("All", "Movies", "TV Shows", "Documentaries", "Anime") and self.tmdb.is_configured():
            try:
                tmdb_hits = self.tmdb.search_multi(norm_q, limit=12)
                _add_items(tmdb_hits)
                if len(tmdb_hits) < 3:
                    for rq in self._build_repair_queries(norm_q):
                        _add_items(self.tmdb.search_multi(rq, limit=8))
            except (TMDBConfigError, TMDBRequestError) as exc:
                errors.append(f"TMDB: {exc}")

        # 3. Jikan API for comprehensive Anime coverage (free, no key needed)
        if include_anime_api and category in ("All", "Anime"):
            try:
                anime_hits = self.jikan.search_anime(norm_q, limit=8)
                _add_items(anime_hits)
                if len(anime_hits) < 2:
                    for rq in self._build_repair_queries(norm_q):
                        _add_items(self.jikan.search_anime(rq, limit=6))
            except JikanRequestError as exc:
                errors.append(f"Jikan: {exc}")

        # Filter by category & score all candidates
        scored: list[tuple[float, float, dict[str, Any]]] = []
        q_alnum = _alnum_norm(norm_q)
        for item in pool.values():
            if category != "All" and item.get("category") != category:
                continue
            total_s, fuzzy_s = self._score_candidate(norm_q, item)
            title_alnum = _alnum_norm(item.get("title", ""))
            # Reject unrelated low-similarity noise
            if fuzzy_s < 60.0 and not (len(q_alnum) >= 4 and q_alnum in title_alnum):
                continue
            item["search_score"] = round(total_s, 2)
            item["fuzzy_similarity"] = round(fuzzy_s, 1)
            scored.append((total_s, fuzzy_s, item))

        scored.sort(key=lambda x: x[0], reverse=True)
        ranked_results = [x[2] for x in scored[:limit]]

        # "Did you mean?" detection (never silently alters user input)
        did_you_mean = None
        if ranked_results:
            top_item = ranked_results[0]
            top_alnum = _alnum_norm(top_item["title"])
            top_fuzzy = float(top_item.get("fuzzy_similarity", 0.0))
            if top_alnum != q_alnum and not top_alnum.startswith(q_alnum) and top_fuzzy >= 58.0:
                did_you_mean = top_item["title"]

        payload = {
            "query": query,
            "results": ranked_results,
            "did_you_mean": did_you_mean,
            "errors": errors,
        }
        self._set_cached(cache_key, payload)
        return payload
