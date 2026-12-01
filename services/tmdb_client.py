"""
Reusable TMDB API v3/v4 client with environment-based credentials,
TTL caching, request timeouts, rate-limit handling, and response validation.
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import requests

TMDB_BASE_URL = "https://api.themoviedb.org/3"
TMDB_IMAGE_BASE = "https://image.tmdb.org/t/p"


def _load_dotenv_if_present() -> None:
    """Load key=value pairs from a local .env file without extra dependencies."""
    env_path = Path(__file__).resolve().parent.parent / ".env"
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val


class TMDBConfigError(RuntimeError):
    """Raised when TMDB API credentials are missing."""


class TMDBRequestError(RuntimeError):
    """Raised when a TMDB API request fails or returns invalid data."""


class TMDBClient:
    """Thread-safe TMDB client with in-memory TTL caching."""

    def __init__(self, timeout: float = 8.0, cache_ttl_seconds: int = 1800) -> None:
        _load_dotenv_if_present()
        self.api_key = os.getenv("TMDB_API_KEY", "").strip()
        self.bearer_token = os.getenv("TMDB_BEARER_TOKEN", "").strip()
        self.timeout = timeout
        self.cache_ttl = cache_ttl_seconds
        self._cache: dict[str, tuple[float, Any]] = {}
        self._session = requests.Session()

    def is_configured(self) -> bool:
        return bool(self.api_key or self.bearer_token)

    def _get_cached(self, key: str) -> Any | None:
        entry = self._cache.get(key)
        if entry is None:
            return None
        ts, value = entry
        if time.time() - ts > self.cache_ttl:
            self._cache.pop(key, None)
            return None
        return value

    def _set_cached(self, key: str, value: Any) -> None:
        self._cache[key] = (time.time(), value)

    def _request(self, endpoint: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        if not self.is_configured():
            raise TMDBConfigError(
                "TMDB API key not configured. Set TMDB_API_KEY (or TMDB_BEARER_TOKEN) in your environment or .env file."
            )

        query = dict(params or {})
        headers = {"Accept": "application/json"}
        if self.bearer_token:
            headers["Authorization"] = f"Bearer {self.bearer_token}"
        elif self.api_key:
            query["api_key"] = self.api_key

        url = f"{TMDB_BASE_URL}{endpoint}"
        last_exc: Exception | None = None

        for attempt in range(3):
            try:
                resp = self._session.get(url, params=query, headers=headers, timeout=self.timeout)
                if resp.status_code == 429:
                    retry_after = float(resp.headers.get("Retry-After", "1.5"))
                    time.sleep(min(retry_after, 4.0))
                    continue
                if resp.status_code == 401:
                    raise TMDBConfigError("TMDB API authentication failed (401). Check your TMDB_API_KEY.")
                if resp.status_code == 404:
                    raise TMDBRequestError(f"TMDB resource not found: {endpoint}")
                resp.raise_for_status()
                payload = resp.json()
                if not isinstance(payload, dict):
                    raise TMDBRequestError("Invalid JSON response from TMDB.")
                return payload
            except TMDBConfigError:
                raise
            except requests.RequestException as exc:
                last_exc = exc
                time.sleep(0.5 * (attempt + 1))

        raise TMDBRequestError(f"TMDB request failed after retries: {last_exc}")

    @staticmethod
    def poster_url(path: str | None, size: str = "w342") -> str | None:
        if not path:
            return None
        return f"{TMDB_IMAGE_BASE}/{size}{path}"

    def search_movies(self, query: str, include_adult: bool = False, limit: int = 12) -> list[dict[str, Any]]:
        cleaned = (query or "").strip()
        if not cleaned:
            return []

        cache_key = f"search:{cleaned.lower()}:{include_adult}:{limit}"
        cached = self._get_cached(cache_key)
        if cached is not None:
            return cached

        data = self._request(
            "/search/movie",
            params={
                "query": cleaned,
                "include_adult": str(include_adult).lower(),
                "language": "en-US",
                "page": 1,
            },
        )
        results = []
        for item in data.get("results", [])[:limit]:
            release_date = item.get("release_date") or ""
            release_year = release_date[:4] if len(release_date) >= 4 else "N/A"
            results.append(
                {
                    "tmdbId": int(item["id"]),
                    "title": item.get("title") or item.get("original_title") or "Untitled",
                    "original_title": item.get("original_title") or "",
                    "overview": item.get("overview") or "",
                    "original_language": (item.get("original_language") or "en").upper(),
                    "release_date": release_date,
                    "release_year": release_year,
                    "vote_average": round(float(item.get("vote_average") or 0.0), 1),
                    "popularity": float(item.get("popularity") or 0.0),
                    "poster_url": self.poster_url(item.get("poster_path"), "w342"),
                    "backdrop_url": self.poster_url(item.get("backdrop_path"), "w780"),
                }
            )

        self._set_cached(cache_key, results)
        return results

    def get_movie_details(self, tmdb_id: int) -> dict[str, Any]:
        cache_key = f"details:{int(tmdb_id)}"
        cached = self._get_cached(cache_key)
        if cached is not None:
            return cached

        data = self._request(
            f"/movie/{int(tmdb_id)}",
            params={"append_to_response": "credits,keywords", "language": "en-US"},
        )
        genres = [g.get("name", "") for g in data.get("genres", []) if g.get("name")]
        credits = data.get("credits") or {}
        cast = [c.get("name", "") for c in credits.get("cast", [])[:6] if c.get("name")]
        crew = credits.get("crew", [])
        directors = [c.get("name", "") for c in crew if c.get("job") == "Director" and c.get("name")]
        writers = [
            c.get("name", "")
            for c in crew
            if c.get("job") in ("Writer", "Screenplay", "Story") and c.get("name")
        ]
        kw_block = data.get("keywords") or {}
        keywords = [k.get("name", "") for k in kw_block.get("keywords", []) if k.get("name")]

        release_date = data.get("release_date") or ""
        release_year = release_date[:4] if len(release_date) >= 4 else "N/A"

        details = {
            "tmdbId": int(data["id"]),
            "title": data.get("title") or data.get("original_title") or "Untitled",
            "original_title": data.get("original_title") or "",
            "overview": data.get("overview") or "",
            "genres": genres,
            "cast": list(dict.fromkeys(cast)),
            "directors": list(dict.fromkeys(directors)),
            "writers": list(dict.fromkeys(writers)),
            "keywords": list(dict.fromkeys(keywords)),
            "original_language": (data.get("original_language") or "en").upper(),
            "release_date": release_date,
            "release_year": release_year,
            "runtime": data.get("runtime"),
            "vote_average": round(float(data.get("vote_average") or 0.0), 1),
            "popularity": float(data.get("popularity") or 0.0),
            "poster_url": self.poster_url(data.get("poster_path"), "w500"),
            "backdrop_url": self.poster_url(data.get("backdrop_path"), "w1280"),
        }

        self._set_cached(cache_key, details)
        return details

    @staticmethod
    def _classify_tmdb_category(media_type: str, genre_ids: list[int], orig_lang: str) -> str:
        if 99 in genre_ids:
            return "Documentaries"
        if 16 in genre_ids and orig_lang.upper() == "JA":
            return "Anime"
        if media_type == "tv":
            return "TV Shows"
        return "Movies"

    def search_multi(self, query: str, include_adult: bool = False, limit: int = 12) -> list[dict[str, Any]]:
        """Search movies, TV shows, documentaries, and anime via TMDB /search/multi."""
        cleaned = (query or "").strip()
        if len(cleaned) < 2:
            return []

        cache_key = f"multi:{cleaned.lower()}:{include_adult}:{limit}"
        cached = self._get_cached(cache_key)
        if cached is not None:
            return cached

        data = self._request(
            "/search/multi",
            params={
                "query": cleaned,
                "include_adult": str(include_adult).lower(),
                "language": "en-US",
                "page": 1,
            },
        )
        results = []
        for item in data.get("results", []):
            mtype = item.get("media_type")
            if mtype not in ("movie", "tv"):
                continue
            date_str = item.get("release_date") or item.get("first_air_date") or ""
            year = date_str[:4] if len(date_str) >= 4 else "N/A"
            orig_lang = (item.get("original_language") or "en").upper()
            genre_ids = [int(g) for g in (item.get("genre_ids") or [])]
            category = self._classify_tmdb_category(mtype, genre_ids, orig_lang)
            title = item.get("title") or item.get("name") or item.get("original_title") or item.get("original_name") or "Untitled"

            results.append(
                {
                    "id": int(item["id"]),
                    "tmdbId": int(item["id"]),
                    "source": "tmdb",
                    "media_type": mtype,
                    "category": category,
                    "title": title,
                    "original_title": item.get("original_title") or item.get("original_name") or "",
                    "overview": item.get("overview") or "",
                    "genre_ids": genre_ids,
                    "original_language": orig_lang,
                    "release_date": date_str,
                    "release_year": year,
                    "vote_average": round(float(item.get("vote_average") or 0.0), 1),
                    "popularity": float(item.get("popularity") or 0.0),
                    "poster_url": self.poster_url(item.get("poster_path"), "w342"),
                    "backdrop_url": self.poster_url(item.get("backdrop_path"), "w780"),
                }
            )
            if len(results) >= limit:
                break

        self._set_cached(cache_key, results)
        return results

    def get_tv_details(self, tv_id: int) -> dict[str, Any]:
        cache_key = f"tv_details:{int(tv_id)}"
        cached = self._get_cached(cache_key)
        if cached is not None:
            return cached

        data = self._request(
            f"/tv/{int(tv_id)}",
            params={"append_to_response": "credits,keywords", "language": "en-US"},
        )
        genres = [g.get("name", "") for g in data.get("genres", []) if g.get("name")]
        credits = data.get("credits") or {}
        cast = [c.get("name", "") for c in credits.get("cast", [])[:6] if c.get("name")]
        creators = [c.get("name", "") for c in (data.get("created_by") or []) if c.get("name")]
        kw_block = data.get("keywords") or {}
        keywords = [k.get("name", "") for k in kw_block.get("results", []) if k.get("name")]
        date_str = data.get("first_air_date") or ""
        year = date_str[:4] if len(date_str) >= 4 else "N/A"
        orig_lang = (data.get("original_language") or "en").upper()
        genre_ids = [int(g["id"]) for g in data.get("genres", []) if "id" in g]

        details = {
            "id": int(data["id"]),
            "tmdbId": int(data["id"]),
            "source": "tmdb",
            "media_type": "tv",
            "category": self._classify_tmdb_category("tv", genre_ids, orig_lang),
            "title": data.get("name") or data.get("original_name") or "Untitled Series",
            "original_title": data.get("original_name") or "",
            "overview": data.get("overview") or "",
            "genres": genres,
            "cast": list(dict.fromkeys(cast)),
            "directors": list(dict.fromkeys(creators)),
            "writers": list(dict.fromkeys(creators)),
            "keywords": list(dict.fromkeys(keywords)),
            "original_language": orig_lang,
            "release_date": date_str,
            "release_year": year,
            "runtime": (data.get("episode_run_time") or [None])[0],
            "vote_average": round(float(data.get("vote_average") or 0.0), 1),
            "popularity": float(data.get("popularity") or 0.0),
            "poster_url": self.poster_url(data.get("poster_path"), "w500"),
            "backdrop_url": self.poster_url(data.get("backdrop_path"), "w1280"),
        }
        self._set_cached(cache_key, details)
        return details

    def get_tv_candidates(self, tv_id: int, limit: int = 20) -> list[dict[str, Any]]:
        cache_key = f"tv_cands:{int(tv_id)}:{limit}"
        cached = self._get_cached(cache_key)
        if cached is not None:
            return cached

        data = self._request(f"/tv/{int(tv_id)}/recommendations", params={"language": "en-US", "page": 1})
        out = []
        for item in data.get("results", [])[:limit]:
            date_str = item.get("first_air_date") or ""
            year = date_str[:4] if len(date_str) >= 4 else "N/A"
            orig_lang = (item.get("original_language") or "en").upper()
            genre_ids = [int(g) for g in (item.get("genre_ids") or [])]
            out.append(
                {
                    "id": int(item["id"]),
                    "source": "tmdb",
                    "media_type": "tv",
                    "category": self._classify_tmdb_category("tv", genre_ids, orig_lang),
                    "title": item.get("name") or item.get("original_name") or "Untitled",
                    "overview": item.get("overview") or "",
                    "genres": [],
                    "directors": [],
                    "keywords": [],
                    "original_language": orig_lang,
                    "release_year": year,
                    "vote_average": round(float(item.get("vote_average") or 0.0), 1),
                    "poster_url": self.poster_url(item.get("poster_path"), "w342"),
                }
            )
        self._set_cached(cache_key, out)
        return out
