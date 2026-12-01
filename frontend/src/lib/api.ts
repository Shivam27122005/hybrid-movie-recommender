export interface HealthResponse {
  status: string;
  is_demo: boolean;
  indexed_movies: number;
  trained_users: number;
  rmse: number;
  mae: number;
  r2: number;
  tmdb_configured: boolean;
}

export interface CatalogInitResponse {
  movies: { tmdbId: number; title: string }[];
  users: number[];
}

export interface SearchResultItem {
  id: number;
  tmdbId?: number;
  source: "local" | "tmdb" | "jikan";
  media_type: "movie" | "tv" | "anime";
  category: "Movies" | "Anime" | "TV Shows" | "Documentaries";
  title: string;
  original_title?: string;
  overview?: string;
  original_language: string;
  release_year: string;
  vote_average: number;
  popularity: number;
  poster_url: string | null;
  in_trained_dataset?: boolean;
  fuzzy_similarity?: number;
}

export interface SmartSearchResponse {
  query: string;
  category: string;
  did_you_mean: string | null;
  count: number;
  results: SearchResultItem[];
  errors: string[];
}

export interface MediaDetails {
  id: number;
  tmdbId?: number;
  source: string;
  media_type: "movie" | "tv" | "anime";
  category: string;
  title: string;
  overview: string;
  genres: string[];
  cast: string[];
  directors: string[];
  keywords?: string[];
  original_language: string;
  release_date?: string;
  release_year: string;
  runtime?: number | string | null;
  vote_average: number;
  poster_url: string | null;
  backdrop_url?: string | null;
  in_trained_dataset?: boolean;
}

export interface RecommendationItem {
  rank: number;
  tmdbId: number;
  title: string;
  genres_text?: string;
  director_text?: string;
  vote_average?: number;
  release_year?: string | number;
  poster_url?: string | null;
  "Content Score": number;
  "Collaborative Score"?: number | null;
  "Predicted Rating"?: number | null;
  "Hybrid Score": number;
  Explanation: string;
}

export interface RecommendationsResponse {
  movie_id: number;
  meta: {
    path: string;
    is_unseen_fallback: boolean;
    content_weight?: number;
    collab_weight?: number;
    profile_state?: string;
  };
  recommendations: RecommendationItem[];
}

export interface EvaluationMetricRow {
  Model: string;
  K: number;
  "Precision@K": number;
  "Recall@K": number;
  "F1@K": number;
  "NDCG@K": number;
  "MAP@K": number;
  "HitRate@K": number;
  "Coverage@K": number;
}

export interface EvaluationResponse {
  rmse: number;
  mae: number;
  r2: number;
  metrics: EvaluationMetricRow[];
}

export interface UserDnaResponse {
  user_id: number;
  total_ratings: number;
  avg_rating: number;
  profile_state: string;
  adaptive_weights: { content: number; collab: number };
  top_genres: { genre: string; count: number }[];
  rating_distribution: { rating: string; count: number }[];
  history: { rank: number; title: string; genres_text: string; rating: number }[];
}

const API_BASE = import.meta.env.VITE_API_BASE || "";

async function fetchJson<T>(url: string): Promise<T> {
  const res = await fetch(`${API_BASE}${url}`);
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || err.error || "API request failed");
  }
  return res.json();
}

export const api = {
  health: () => fetchJson<HealthResponse>("/api/health"),
  catalogInit: () => fetchJson<CatalogInitResponse>("/api/catalog/init"),
  search: (query: string, category = "All") =>
    fetchJson<SmartSearchResponse>(`/api/movies/search?query=${encodeURIComponent(query)}&category=${encodeURIComponent(category)}`),
  details: (id: number, source = "auto", mediaType = "movie") =>
    fetchJson<MediaDetails>(`/api/movies/${id}/details?source=${encodeURIComponent(source)}&media_type=${encodeURIComponent(mediaType)}`),
  recommendations: (params: {
    id: number;
    userId?: number;
    mode?: string;
    topN?: number;
    excludeWatched?: boolean;
    customCw?: number | null;
    source?: string;
    mediaType?: string;
  }) => {
    const qs = new URLSearchParams({
      mode: params.mode || "Adaptive Hybrid",
      top_n: String(params.topN ?? 10),
      exclude_watched: String(params.excludeWatched ?? true),
      source: params.source || "auto",
      media_type: params.mediaType || "movie",
    });
    if (params.userId !== undefined) qs.set("user_id", String(params.userId));
    if (params.customCw !== undefined && params.customCw !== null) qs.set("custom_cw", String(params.customCw));
    return fetchJson<RecommendationsResponse>(`/api/movies/${params.id}/recommendations?${qs.toString()}`);
  },
  evaluation: () => fetchJson<EvaluationResponse>("/api/evaluation"),
  userDna: (userId: number) => fetchJson<UserDnaResponse>(`/api/users/${userId}/dna`),
};
