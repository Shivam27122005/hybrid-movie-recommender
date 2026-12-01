"""
Backend REST API Service (Starlette + Uvicorn, zero extra dependencies beyond Streamlit's stack).
Run with:
    python -m uvicorn backend.api:app --host 0.0.0.0 --port 8000

Endpoints:
    GET /api/movies/search?query=dhurandhar
    GET /api/movies/{movie_id}/details
    GET /api/movies/{movie_id}/recommendations
    GET /api/movies/{movie_id}/similar
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from ml.recommender import HybridRecommenderEngine
from services.tmdb_client import TMDBClient, TMDBConfigError, TMDBRequestError

ARTIFACTS_DIR = Path(__file__).resolve().parent.parent / "artifacts"

_engine: HybridRecommenderEngine | None = None
_tmdb: TMDBClient | None = None


def get_engine() -> HybridRecommenderEngine:
    global _engine
    if _engine is None:
        _engine = HybridRecommenderEngine(ARTIFACTS_DIR)
    return _engine


def get_tmdb() -> TMDBClient:
    global _tmdb
    if _tmdb is None:
        _tmdb = TMDBClient()
    return _tmdb


def _df_to_records(df: Any) -> list[dict[str, Any]]:
    records = []
    for rank, (_, row) in enumerate(df.iterrows(), start=1):
        item = {"rank": rank}
        for col, val in row.items():
            if hasattr(val, "item"):
                val = val.item()
            if val != val:  # NaN check
                val = None
            item[col] = val
        records.append(item)
    return records


async def search_movies(request: Request) -> JSONResponse:
    query = request.query_params.get("query", "").strip()
    if not query:
        return JSONResponse({"error": "Missing required query parameter 'query'."}, status_code=400)

    tmdb = get_tmdb()
    engine = get_engine()

    # Search TMDB dynamically if configured; also allow local catalog lookup
    try:
        results = tmdb.search_movies(query) if tmdb.is_configured() else []
    except TMDBConfigError as exc:
        return JSONResponse({"error": str(exc)}, status_code=503)
    except TMDBRequestError as exc:
        return JSONResponse({"error": str(exc)}, status_code=502)

    if not results:
        matches = engine.selected_features[
            engine.selected_features["title"].str.lower().str.contains(query.lower(), na=False)
        ].head(10)
        results = [
            {
                "tmdbId": int(r["tmdbId"]),
                "title": r["title"],
                "release_year": str(int(r["release_year"])) if "release_year" in r and r["release_year"] == r["release_year"] else "N/A",
                "vote_average": float(r.get("vote_average", 0.0)),
                "original_language": "EN",
                "poster_url": None,
                "in_trained_dataset": engine.is_in_trained_dataset(int(r["tmdbId"])),
            }
            for _, r in matches.iterrows()
        ]
    else:
        for item in results:
            item["in_trained_dataset"] = engine.is_in_trained_dataset(item["tmdbId"])

    return JSONResponse({"query": query, "count": len(results), "results": results})


async def movie_details(request: Request) -> JSONResponse:
    movie_id = int(request.path_params["movie_id"])
    tmdb = get_tmdb()
    engine = get_engine()

    if tmdb.is_configured():
        try:
            details = tmdb.get_movie_details(movie_id)
            details["in_trained_dataset"] = engine.is_in_trained_dataset(movie_id)
            return JSONResponse(details)
        except TMDBRequestError as exc:
            return JSONResponse({"error": str(exc)}, status_code=404)

    # Local fallback if TMDB key not configured
    row_df = engine.selected_features[engine.selected_features["tmdbId"] == movie_id]
    if row_df.empty:
        return JSONResponse({"error": "Movie not found locally and TMDB_API_KEY is not configured."}, status_code=404)
    r = row_df.iloc[0]
    return JSONResponse(
        {
            "tmdbId": int(r["tmdbId"]),
            "title": r["title"],
            "overview": r.get("overview", ""),
            "genres": str(r.get("genres_text", "")).split(),
            "cast": str(r.get("cast_text", "")).split(),
            "directors": str(r.get("director_text", "")).split(),
            "vote_average": float(r.get("vote_average", 0.0)),
            "popularity": float(r.get("popularity", 0.0)),
            "in_trained_dataset": engine.is_in_trained_dataset(movie_id),
        }
    )


async def movie_recommendations(request: Request) -> JSONResponse:
    movie_id = int(request.path_params["movie_id"])
    user_id = request.query_params.get("user_id")
    top_n = min(max(int(request.query_params.get("top_n", "10")), 1), 30)
    mode = request.query_params.get("mode", "Adaptive Hybrid")

    tmdb = get_tmdb()
    engine = get_engine()

    if engine.is_in_trained_dataset(movie_id):
        uid = int(user_id) if user_id is not None else next(iter(engine.final_user_to_idx.keys()))
        df, meta = engine.recommend_existing_movie(tmdb_id=movie_id, user_id=uid, mode=mode, top_n=top_n)
        return JSONResponse({"movie_id": movie_id, "meta": meta, "recommendations": _df_to_records(df)})

    try:
        details = tmdb.get_movie_details(movie_id)
    except (TMDBConfigError, TMDBRequestError) as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)

    df, meta = engine.recommend_unseen_movie(details, top_n=top_n)
    return JSONResponse({"movie_id": movie_id, "meta": meta, "recommendations": _df_to_records(df)})


async def movie_similar(request: Request) -> JSONResponse:
    movie_id = int(request.path_params["movie_id"])
    top_n = min(max(int(request.query_params.get("top_n", "10")), 1), 30)
    tmdb = get_tmdb()
    engine = get_engine()

    if engine.is_in_trained_dataset(movie_id):
        uid = next(iter(engine.final_user_to_idx.keys()))
        df, meta = engine.recommend_existing_movie(
            tmdb_id=movie_id, user_id=uid, mode="Content-Based Only", top_n=top_n, exclude_watched=False
        )
        return JSONResponse({"movie_id": movie_id, "meta": meta, "similar": _df_to_records(df)})

    try:
        details = tmdb.get_movie_details(movie_id)
    except (TMDBConfigError, TMDBRequestError) as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)

    df, meta = engine.recommend_unseen_movie(details, top_n=top_n)
    return JSONResponse({"movie_id": movie_id, "meta": meta, "similar": _df_to_records(df)})


app = Starlette(
    routes=[
        Route("/api/movies/search", search_movies, methods=["GET"]),
        Route("/api/movies/{movie_id:int}/details", movie_details, methods=["GET"]),
        Route("/api/movies/{movie_id:int}/recommendations", movie_recommendations, methods=["GET"]),
        Route("/api/movies/{movie_id:int}/similar", movie_similar, methods=["GET"]),
    ]
)
