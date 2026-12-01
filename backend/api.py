"""
FastAPI Backend for Hybrid Movie Recommender — Dynamic AI Movie Discovery Platform.
Run with:
    python -m uvicorn backend.api:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from ml.media_recommender import AnimeTVRecommender
from ml.recommender import HybridRecommenderEngine, get_adaptive_weights
from services.jikan_client import JikanClient, JikanRequestError
from services.smart_search import SmartSearchEngine
from services.tmdb_client import TMDBClient, TMDBConfigError, TMDBRequestError

ARTIFACTS_DIR = Path(__file__).resolve().parent.parent / "artifacts"

app = FastAPI(
    title="Hybrid Movie Recommender API",
    version="2.0.0",
    description="TF-IDF + Cosine Similarity + Biased SVD + Dynamic TMDB/Jikan Discovery",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_engine: HybridRecommenderEngine | None = None
_tmdb: TMDBClient | None = None
_jikan: JikanClient | None = None
_smart_search: SmartSearchEngine | None = None
_media_rec: AnimeTVRecommender | None = None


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


def get_jikan() -> JikanClient:
    global _jikan
    if _jikan is None:
        _jikan = JikanClient()
    return _jikan


def get_smart_search() -> SmartSearchEngine:
    global _smart_search
    if _smart_search is None:
        _smart_search = SmartSearchEngine(get_engine().selected_features, get_tmdb(), get_jikan())
    return _smart_search


def get_media_rec() -> AnimeTVRecommender:
    global _media_rec
    if _media_rec is None:
        _media_rec = AnimeTVRecommender()
    return _media_rec


def _df_to_records(df: Any) -> list[dict[str, Any]]:
    records = []
    for rank, (_, row) in enumerate(df.iterrows(), start=1):
        item: dict[str, Any] = {"rank": rank}
        for col, val in row.items():
            if hasattr(val, "item"):
                val = val.item()
            if val != val:  # NaN
                val = None
            item[col] = val
        records.append(item)
    return records


@app.get("/api/health")
def health() -> dict[str, Any]:
    engine = get_engine()
    tmdb = get_tmdb()
    return {
        "status": "ok",
        "is_demo": engine.is_demo,
        "indexed_movies": int(len(engine.selected_features)),
        "trained_users": int(len(engine.final_user_to_idx)),
        "rmse": round(engine.rmse, 4),
        "mae": round(engine.mae, 4),
        "r2": round(engine.r2, 4),
        "tmdb_configured": tmdb.is_configured(),
    }


@app.get("/api/catalog/init")
def catalog_init() -> dict[str, Any]:
    engine = get_engine()
    sf = engine.selected_features
    movies = [
        {"tmdbId": int(r["tmdbId"]), "title": str(r["title"])}
        for _, r in sf[["tmdbId", "title"]].drop_duplicates("tmdbId").sort_values("title").iterrows()
    ]
    users = sorted(list(engine.final_user_to_idx.keys()))[:250]
    return {"movies": movies, "users": users}


@app.get("/api/movies/search")
def search_movies(
    query: str = Query(..., min_length=1),
    category: str = Query("All"),
    limit: int = Query(16, ge=1, le=30),
) -> dict[str, Any]:
    cleaned = query.strip()
    if not cleaned:
        raise HTTPException(status_code=400, detail="Missing required query parameter 'query'.")
    payload = get_smart_search().search(query=cleaned, category=category, limit=limit)
    return {
        "query": cleaned,
        "category": category,
        "did_you_mean": payload["did_you_mean"],
        "count": len(payload["results"]),
        "results": payload["results"],
        "errors": payload["errors"],
    }


@app.get("/api/movies/{movie_id}/details")
def movie_details(
    movie_id: int,
    source: str = Query("auto"),
    media_type: str = Query("movie"),
) -> dict[str, Any]:
    engine = get_engine()
    tmdb = get_tmdb()
    jikan = get_jikan()

    if source == "jikan" or media_type == "anime":
        try:
            return jikan.get_anime_details(movie_id)
        except JikanRequestError as exc:
            raise HTTPException(status_code=404, detail=str(exc))

    if (source == "tmdb" or not engine.is_in_trained_dataset(movie_id)) and tmdb.is_configured():
        try:
            if media_type == "tv":
                return tmdb.get_tv_details(movie_id)
            details = tmdb.get_movie_details(movie_id)
            details["id"] = details["tmdbId"]
            details["source"] = "tmdb"
            details["media_type"] = "movie"
            details["category"] = "Movies"
            details["in_trained_dataset"] = engine.is_in_trained_dataset(movie_id)
            return details
        except (TMDBConfigError, TMDBRequestError) as exc:
            if not engine.is_in_trained_dataset(movie_id):
                raise HTTPException(status_code=404, detail=str(exc))

    row_df = engine.selected_features[engine.selected_features["tmdbId"] == movie_id]
    if row_df.empty:
        raise HTTPException(status_code=404, detail="Movie not found locally and TMDB_API_KEY is not configured.")
    r = row_df.iloc[0]
    return {
        "id": int(r["tmdbId"]),
        "tmdbId": int(r["tmdbId"]),
        "source": "local",
        "media_type": "movie",
        "category": "Movies",
        "title": str(r["title"]),
        "overview": str(r.get("overview", "")),
        "genres": str(r.get("genres_text", "")).split(),
        "cast": str(r.get("cast_text", "")).split(),
        "directors": str(r.get("director_text", "")).split(),
        "keywords": [],
        "original_language": "EN",
        "release_year": "N/A",
        "vote_average": float(r.get("vote_average", 0.0)),
        "popularity": float(r.get("popularity", 0.0)),
        "poster_url": None,
        "in_trained_dataset": engine.is_in_trained_dataset(movie_id),
    }


@app.get("/api/movies/{movie_id}/recommendations")
def movie_recommendations(
    movie_id: int,
    user_id: int | None = Query(None),
    mode: str = Query("Adaptive Hybrid"),
    top_n: int = Query(10, ge=1, le=30),
    exclude_watched: bool = Query(True),
    custom_cw: float | None = Query(None, ge=0.0, le=1.0),
    source: str = Query("auto"),
    media_type: str = Query("movie"),
) -> dict[str, Any]:
    engine = get_engine()
    tmdb = get_tmdb()
    jikan = get_jikan()
    media_rec = get_media_rec()

    # Isolated Anime / TV Pipeline
    if source == "jikan" or media_type in ("tv", "anime"):
        try:
            if source == "jikan":
                seed = jikan.get_anime_details(movie_id)
                cands = jikan.get_anime_candidates(movie_id, limit=20)
            else:
                seed = tmdb.get_tv_details(movie_id)
                cands = tmdb.get_tv_candidates(movie_id, limit=20)
            df, meta = media_rec.recommend(seed, cands, top_n=top_n)
            return {"movie_id": movie_id, "meta": meta, "recommendations": _df_to_records(df)}
        except (JikanRequestError, TMDBConfigError, TMDBRequestError) as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    # Existing Trained Movie Hybrid Pipeline
    if engine.is_in_trained_dataset(movie_id):
        uid = user_id if user_id is not None else next(iter(engine.final_user_to_idx.keys()))
        df, meta = engine.recommend_existing_movie(
            tmdb_id=movie_id,
            user_id=uid,
            mode=mode,
            top_n=top_n,
            exclude_watched=exclude_watched,
            custom_cw=custom_cw,
        )
        return {"movie_id": movie_id, "meta": meta, "recommendations": _df_to_records(df)}

    # Unseen Movie Dynamic Content-Based Fallback
    try:
        details = tmdb.get_movie_details(movie_id)
    except (TMDBConfigError, TMDBRequestError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    df, meta = engine.recommend_unseen_movie(details, top_n=top_n)
    return {"movie_id": movie_id, "meta": meta, "recommendations": _df_to_records(df)}


@app.get("/api/movies/{movie_id}/similar")
def movie_similar(movie_id: int, top_n: int = Query(10, ge=1, le=30)) -> dict[str, Any]:
    return movie_recommendations(movie_id=movie_id, mode="Content-Based Only", top_n=top_n, exclude_watched=False)


@app.get("/api/evaluation")
def evaluation_metrics() -> dict[str, Any]:
    engine = get_engine()
    return {
        "rmse": round(engine.rmse, 4),
        "mae": round(engine.mae, 4),
        "r2": round(engine.r2, 4),
        "metrics": _df_to_records(engine.all_metrics_df),
    }


@app.get("/api/users/{user_id}/dna")
def user_dna(user_id: int) -> dict[str, Any]:
    engine = get_engine()
    sf = engine.selected_features
    ratings_df = engine.user_movie_ratings
    u_hist = ratings_df[ratings_df["userId"] == user_id].merge(
        sf[[c for c in ["tmdbId", "title", "genres_text"] if c in sf.columns]].drop_duplicates("tmdbId"),
        on="tmdbId",
        how="left",
    ).sort_values("rating", ascending=False)

    if u_hist.empty:
        raise HTTPException(status_code=404, detail=f"No rating history for user {user_id}.")

    cw, colw, profile_state = get_adaptive_weights(len(u_hist))
    genre_tokens: list[str] = []
    if "genres_text" in u_hist.columns:
        for g in u_hist["genres_text"].dropna():
            genre_tokens.extend(str(g).split())

    top_genres = [
        {"genre": g.title(), "count": c}
        for g, c in Counter(genre_tokens).most_common(10)
    ]
    r_counts = u_hist["rating"].value_counts().sort_index()
    rating_dist = [{"rating": str(k), "count": int(v)} for k, v in r_counts.items()]

    return {
        "user_id": user_id,
        "total_ratings": int(len(u_hist)),
        "avg_rating": round(float(u_hist["rating"].mean()), 2),
        "profile_state": profile_state,
        "adaptive_weights": {"content": cw, "collab": colw},
        "top_genres": top_genres,
        "rating_distribution": rating_dist,
        "history": _df_to_records(u_hist.head(30)),
    }


# Serve built React frontend when frontend/dist exists (single-service deployment)
FRONTEND_DIST = Path(__file__).resolve().parent.parent / "frontend" / "dist"
if FRONTEND_DIST.exists():
    assets_dir = FRONTEND_DIST / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=assets_dir), name="assets")

    @app.get("/{full_path:path}", include_in_schema=False)
    def serve_spa(full_path: str):
        if full_path.startswith("api/"):
            raise HTTPException(status_code=404, detail="API endpoint not found")
        candidate = FRONTEND_DIST / full_path
        if full_path and candidate.is_file():
            return FileResponse(candidate)
        return FileResponse(FRONTEND_DIST / "index.html")
