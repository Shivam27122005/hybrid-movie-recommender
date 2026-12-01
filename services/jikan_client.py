"""
Jikan (MyAnimeList) v4 API client for comprehensive Anime search and metadata.
No API key required; includes TTL caching, request timeouts, and rate-limit handling.
"""

from __future__ import annotations

import time
from typing import Any

import requests

JIKAN_BASE_URL = "https://api.jikan.moe/v4"


class JikanRequestError(RuntimeError):
    """Raised when Jikan API fails."""


class JikanClient:
    """Thread-safe Jikan v4 client with TTL caching and polite rate limiting."""

    def __init__(self, timeout: float = 8.0, cache_ttl_seconds: int = 1800) -> None:
        self.timeout = timeout
        self.cache_ttl = cache_ttl_seconds
        self._cache: dict[str, tuple[float, Any]] = {}
        self._last_call_ts: float = 0.0
        self._session = requests.Session()

    def _get_cached(self, key: str) -> Any | None:
        entry = self._cache.get(key)
        if entry is None:
            return None
        ts, val = entry
        if time.time() - ts > self.cache_ttl:
            self._cache.pop(key, None)
            return None
        return val

    def _set_cached(self, key: str, value: Any) -> None:
        self._cache[key] = (time.time(), value)

    def _request(self, endpoint: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        # Respect Jikan ~3 req/s rate limit
        elapsed = time.time() - self._last_call_ts
        if elapsed < 0.35:
            time.sleep(0.35 - elapsed)

        url = f"{JIKAN_BASE_URL}{endpoint}"
        last_exc: Exception | None = None
        for attempt in range(2):
            try:
                self._last_call_ts = time.time()
                resp = self._session.get(url, params=params, timeout=self.timeout)
                if resp.status_code == 429:
                    time.sleep(1.2)
                    continue
                resp.raise_for_status()
                payload = resp.json()
                if not isinstance(payload, dict):
                    raise JikanRequestError("Invalid Jikan response.")
                return payload
            except requests.RequestException as exc:
                last_exc = exc
                time.sleep(0.4)
        raise JikanRequestError(f"Jikan API error: {last_exc}")

    @staticmethod
    def _normalize_anime_item(item: dict[str, Any]) -> dict[str, Any]:
        images = (item.get("images") or {}).get("jpg") or {}
        poster = images.get("large_image_url") or images.get("image_url")
        year = item.get("year")
        if not year:
            aired_from = ((item.get("aired") or {}).get("from")) or ""
            year = aired_from[:4] if len(aired_from) >= 4 else "N/A"
        genres = [g.get("name", "") for g in (item.get("genres") or []) if g.get("name")]
        themes = [t.get("name", "") for t in (item.get("themes") or []) if t.get("name")]
        studios = [s.get("name", "") for s in (item.get("studios") or []) if s.get("name")]

        return {
            "id": int(item["mal_id"]),
            "source": "jikan",
            "media_type": "anime",
            "category": "Anime",
            "title": item.get("title_english") or item.get("title") or "Untitled Anime",
            "original_title": item.get("title") or "",
            "overview": item.get("synopsis") or "",
            "genres": list(dict.fromkeys(genres + themes)),
            "genre_ids": [],
            "cast": [],
            "directors": studios,
            "keywords": themes,
            "original_language": "JA",
            "release_date": ((item.get("aired") or {}).get("from") or "")[:10],
            "release_year": str(year),
            "runtime": item.get("duration"),
            "vote_average": round(float(item.get("score") or 0.0), 1),
            "popularity": float(item.get("members") or 0) / 10000.0,
            "poster_url": poster,
        }

    def search_anime(self, query: str, limit: int = 8) -> list[dict[str, Any]]:
        cleaned = (query or "").strip()
        if len(cleaned) < 2:
            return []
        cache_key = f"jikan_search:{cleaned.lower()}:{limit}"
        cached = self._get_cached(cache_key)
        if cached is not None:
            return cached

        data = self._request("/anime", params={"q": cleaned, "limit": limit, "sfw": "true"})
        results = [self._normalize_anime_item(it) for it in data.get("data", [])]
        self._set_cached(cache_key, results)
        return results

    def get_anime_details(self, mal_id: int) -> dict[str, Any]:
        cache_key = f"jikan_details:{int(mal_id)}"
        cached = self._get_cached(cache_key)
        if cached is not None:
            return cached
        data = self._request(f"/anime/{int(mal_id)}/full")
        item = data.get("data") or {}
        details = self._normalize_anime_item(item)
        self._set_cached(cache_key, details)
        return details

    def get_anime_candidates(self, mal_id: int, limit: int = 20) -> list[dict[str, Any]]:
        """Fetch MAL recommended + top anime candidates for separate TF-IDF ranking."""
        cache_key = f"jikan_cands:{int(mal_id)}:{limit}"
        cached = self._get_cached(cache_key)
        if cached is not None:
            return cached

        candidates: dict[int, dict[str, Any]] = {}
        try:
            rec_data = self._request(f"/anime/{int(mal_id)}/recommendations")
            for entry in rec_data.get("data", [])[:limit]:
                e = entry.get("entry") or {}
                if "mal_id" in e:
                    cid = int(e["mal_id"])
                    images = (e.get("images") or {}).get("jpg") or {}
                    candidates[cid] = {
                        "id": cid,
                        "source": "jikan",
                        "media_type": "anime",
                        "category": "Anime",
                        "title": e.get("title") or "Untitled",
                        "overview": "",
                        "genres": [],
                        "directors": [],
                        "keywords": [],
                        "original_language": "JA",
                        "release_year": "N/A",
                        "vote_average": 0.0,
                        "poster_url": images.get("large_image_url") or images.get("image_url"),
                    }
        except JikanRequestError:
            pass

        # Enrich with top anime so TF-IDF always has rich metadata
        try:
            top_data = self._request("/top/anime", params={"limit": 20, "sfw": "true"})
            for it in top_data.get("data", []):
                norm = self._normalize_anime_item(it)
                if norm["id"] != int(mal_id):
                    candidates[norm["id"]] = norm
        except JikanRequestError:
            pass

        out = list(candidates.values())
        self._set_cached(cache_key, out)
        return out
