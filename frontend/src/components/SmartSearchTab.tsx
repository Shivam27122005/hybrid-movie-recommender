import { useEffect, useMemo, useState } from "react";
import { Loader2, Search, Sparkles, X } from "lucide-react";
import { AnimatePresence, motion } from "motion/react";
import { api, type MediaDetails, type RecommendationItem, type SearchResultItem } from "@/lib/api";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import { RecommendationCard } from "@/components/RecommendationCard";

interface Props {
  userId: number;
  mode: string;
  customCw: number | null;
}

const CATEGORIES = ["All", "Movies", "Anime", "TV Shows", "Documentaries"] as const;

export function SmartSearchTab({ userId, mode, customCw }: Props) {
  const [query, setQuery] = useState("");
  const [category, setCategory] = useState<string>("All");
  const [language, setLanguage] = useState<string>("All");
  const [minRating, setMinRating] = useState<number>(0);
  const [loading, setLoading] = useState(false);
  const [results, setResults] = useState<SearchResultItem[]>([]);
  const [didYouMean, setDidYouMean] = useState<string | null>(null);
  const [errors, setErrors] = useState<string[]>([]);
  const [activeIndex, setActiveIndex] = useState(-1);
  const [showDropdown, setShowDropdown] = useState(false);

  const [selectedDetails, setSelectedDetails] = useState<MediaDetails | null>(null);
  const [detailsLoading, setDetailsLoading] = useState(false);
  const [recs, setRecs] = useState<RecommendationItem[]>([]);
  const [recMeta, setRecMeta] = useState<{ path: string; is_unseen_fallback: boolean } | null>(null);
  const [recsLoading, setRecsLoading] = useState(false);
  const [sortBy, setSortBy] = useState<"match" | "rating" | "year">("match");

  // Debounced live autocomplete search
  useEffect(() => {
    const trimmed = query.trim();
    if (trimmed.length < 2) {
      setResults([]);
      setDidYouMean(null);
      setErrors([]);
      return;
    }
    const timer = setTimeout(async () => {
      setLoading(true);
      try {
        const res = await api.search(trimmed, category);
        setResults(res.results);
        setDidYouMean(res.did_you_mean);
        setErrors(res.errors || []);
        setActiveIndex(-1);
        setShowDropdown(true);
      } catch (e: unknown) {
        setErrors([e instanceof Error ? e.message : "Search failed"]);
      } finally {
        setLoading(false);
      }
    }, 300);
    return () => clearTimeout(timer);
  }, [query, category]);

  const filteredResults = useMemo(() => {
    return results.filter((r) => {
      if (language !== "All" && r.original_language !== language) return false;
      if (minRating > 0 && (r.vote_average || 0) < minRating) return false;
      return true;
    });
  }, [results, language, minRating]);

  const handleSelectItem = async (item: SearchResultItem) => {
    setShowDropdown(false);
    setDetailsLoading(true);
    setRecs([]);
    setRecMeta(null);
    try {
      const det = await api.details(item.id, item.source, item.media_type);
      setSelectedDetails(det);
    } catch (e: unknown) {
      setErrors([e instanceof Error ? e.message : "Failed to fetch details"]);
    } finally {
      setDetailsLoading(false);
    }
  };

  const handleFindSimilar = async () => {
    if (!selectedDetails) return;
    setRecsLoading(true);
    try {
      const res = await api.recommendations({
        id: selectedDetails.id,
        userId,
        mode,
        topN: 10,
        customCw,
        source: selectedDetails.source,
        mediaType: selectedDetails.media_type,
      });
      setRecs(res.recommendations);
      setRecMeta(res.meta);
    } catch (e: unknown) {
      setErrors([e instanceof Error ? e.message : "Failed to generate recommendations"]);
    } finally {
      setRecsLoading(false);
    }
  };

  const sortedRecs = useMemo(() => {
    const copy = [...recs];
    if (sortBy === "rating") {
      return copy.sort((a, b) => (b.vote_average || 0) - (a.vote_average || 0));
    }
    if (sortBy === "year") {
      return copy.sort((a, b) => Number(b.release_year || 0) - Number(a.release_year || 0));
    }
    return copy.sort((a, b) => b["Hybrid Score"] - a["Hybrid Score"]);
  }, [recs, sortBy]);

  return (
    <div className="space-y-6">
      <Card className="p-6">
        <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-xl font-bold text-slate-50">Discover Your Next Favourite</h2>
            <p className="text-sm text-slate-400">
              Typo-tolerant AI search across Movies, Anime, TV Shows & Documentaries
            </p>
          </div>
          <div className="flex flex-wrap gap-2">
            {CATEGORIES.map((cat) => (
              <button
                key={cat}
                onClick={() => setCategory(cat)}
                className={`cursor-pointer rounded-full px-3.5 py-1.5 text-xs font-semibold transition ${
                  category === cat
                    ? "bg-gradient-to-r from-sky-400 to-violet-500 text-slate-950 shadow-md"
                    : "border border-slate-700 bg-slate-900/70 text-slate-300 hover:border-sky-400/50"
                }`}
              >
                {cat}
              </button>
            ))}
          </div>
        </div>

        {/* Search Bar + Clear */}
        <div className="relative">
          <div className="flex items-center gap-2">
            <div className="relative flex-1">
              <Search className="pointer-events-none absolute left-4 top-1/2 h-4 w-4 -translate-y-1/2 text-sky-400" />
              <input
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                onFocus={() => results.length > 0 && setShowDropdown(true)}
                onKeyDown={(e) => {
                  if (!filteredResults.length) return;
                  if (e.key === "ArrowDown") {
                    e.preventDefault();
                    setActiveIndex((p) => (p + 1) % filteredResults.length);
                  } else if (e.key === "ArrowUp") {
                    e.preventDefault();
                    setActiveIndex((p) => (p <= 0 ? filteredResults.length - 1 : p - 1));
                  } else if (e.key === "Enter" && activeIndex >= 0) {
                    e.preventDefault();
                    handleSelectItem(filteredResults[activeIndex]);
                  }
                }}
                placeholder="Search movies, anime, series... e.g. Dhurndar, Naruto, Incepton"
                className="w-full rounded-xl border border-slate-700/80 bg-[#0B1020] py-3 pl-11 pr-10 text-sm text-slate-100 placeholder-slate-500 outline-none transition focus:border-sky-400 focus:ring-2 focus:ring-sky-400/20"
              />
              {loading && (
                <Loader2 className="absolute right-3.5 top-1/2 h-4 w-4 -translate-y-1/2 animate-spin text-sky-400" />
              )}
            </div>
            {query && (
              <Button
                variant="secondary"
                onClick={() => {
                  setQuery("");
                  setResults([]);
                  setDidYouMean(null);
                  setSelectedDetails(null);
                  setRecs([]);
                }}
              >
                <X className="h-4 w-4" /> Clear
              </Button>
            )}
          </div>

          {/* Live Autocomplete Dropdown */}
          <AnimatePresence>
            {showDropdown && filteredResults.length > 0 && (
              <motion.div
                initial={{ opacity: 0, y: 6 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0, y: 4 }}
                className="absolute z-30 mt-2 max-h-80 w-full overflow-y-auto rounded-2xl border border-slate-700/80 bg-[#0D1326]/95 p-2 shadow-2xl backdrop-blur-xl"
              >
                {filteredResults.map((item, idx) => (
                  <button
                    key={`${item.category}-${item.source}-${item.id}`}
                    onClick={() => handleSelectItem(item)}
                    className={`flex w-full cursor-pointer items-center gap-3 rounded-xl px-3 py-2 text-left transition ${
                      idx === activeIndex ? "bg-sky-500/20" : "hover:bg-slate-800/70"
                    }`}
                  >
                    {item.poster_url ? (
                      <img src={item.poster_url} alt={item.title} className="h-12 w-8 rounded object-cover" />
                    ) : (
                      <div className="flex h-12 w-8 items-center justify-center rounded bg-slate-800 text-[10px] text-slate-400">
                        N/A
                      </div>
                    )}
                    <div className="min-w-0 flex-1">
                      <div className="truncate text-sm font-semibold text-slate-100">{item.title}</div>
                      <div className="text-xs text-slate-400">
                        {item.release_year} • {item.original_language} • ★ {item.vote_average}
                      </div>
                    </div>
                    <Badge variant={item.category === "Anime" ? "violet" : "default"}>{item.category}</Badge>
                  </button>
                ))}
              </motion.div>
            )}
          </AnimatePresence>
        </div>

        {/* Attribute Filters */}
        <div className="mt-4 flex flex-wrap items-center gap-4 text-xs text-slate-300">
          <label className="flex items-center gap-2">
            Language:
            <select
              value={language}
              onChange={(e) => setLanguage(e.target.value)}
              className="rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1 text-slate-100"
            >
              {["All", "EN", "HI", "JA", "KO", "TA", "TE", "PA"].map((l) => (
                <option key={l}>{l}</option>
              ))}
            </select>
          </label>
          <label className="flex items-center gap-2">
            Min Rating: {minRating.toFixed(1)}★
            <input
              type="range"
              min={0}
              max={9}
              step={0.5}
              value={minRating}
              onChange={(e) => setMinRating(Number(e.target.value))}
              className="accent-sky-400"
            />
          </label>
        </div>

        {/* Did You Mean Banner */}
        {didYouMean && (
          <div className="mt-4 flex items-center justify-between rounded-xl border border-violet-400/35 bg-violet-500/10 px-4 py-2.5 text-sm">
            <span>
              Did you mean <strong className="text-violet-300">{didYouMean}</strong>?
            </span>
            <Button size="sm" variant="secondary" onClick={() => setQuery(didYouMean)}>
              Search "{didYouMean}"
            </Button>
          </div>
        )}

        {errors.length > 0 && filteredResults.length === 0 && (
          <div className="mt-3 rounded-xl border border-amber-500/30 bg-amber-500/10 px-4 py-2 text-xs text-amber-200">
            External catalog temporarily unreachable; try again or check your TMDB API key.
          </div>
        )}

        {!query.trim() && (
          <div className="mt-4 text-xs text-slate-400">
            Try searching: <span className="text-sky-300">Incepton</span>,{" "}
            <span className="text-sky-300">Intersteller</span>, <span className="text-sky-300">Avtar</span>,{" "}
            <span className="text-sky-300">Narutoo</span>, or <span className="text-sky-300">Batman</span>.
          </div>
        )}
        {query.trim().length >= 2 && !loading && filteredResults.length === 0 && (
          <div className="mt-4 rounded-xl border border-slate-700/70 bg-slate-900/60 px-4 py-3 text-sm text-slate-300">
            No matching titles found for "{query}". Try another spelling or reset filters.
          </div>
        )}
      </Card>

      {/* Glassmorphic Matching Result Cards */}
      {filteredResults.length > 0 && !selectedDetails && (
        <div className="grid gap-4 md:grid-cols-3">
          {filteredResults.slice(0, 6).map((item) => (
            <Card
              key={`grid-${item.category}-${item.source}-${item.id}`}
              className="flex h-[250px] flex-col justify-between border-violet-400/25 p-5 hover:-translate-y-1 hover:border-sky-400/55"
            >
              <div>
                <div className="mb-2.5 flex items-center justify-between gap-2">
                  <Badge variant={item.category === "Anime" ? "violet" : "default"}>{item.category}</Badge>
                  <span className="rounded-full border border-sky-400/35 bg-sky-400/10 px-2.5 py-0.5 text-xs font-bold text-sky-300">
                    {(item.fuzzy_similarity ?? 80).toFixed(1)}% Match
                  </span>
                </div>
                <div className="line-clamp-2 text-base font-bold text-slate-50">{item.title}</div>
                <div className="mt-1.5 text-xs text-slate-300">
                  ⭐ <strong>{item.vote_average}</strong> • {item.original_language} • {item.release_year}
                </div>
                <p className="mt-2 line-clamp-2 text-xs text-slate-400">
                  {item.overview || "Select to view full metadata and AI recommendations."}
                </p>
              </div>
              <Button size="sm" onClick={() => handleSelectItem(item)}>
                <Sparkles className="h-3.5 w-3.5" /> Select & Recommend
              </Button>
            </Card>
          ))}
        </div>
      )}

      {/* Selected Movie / Anime Details Panel */}
      {detailsLoading && (
        <Card className="flex items-center justify-center p-8">
          <Loader2 className="mr-2 h-5 w-5 animate-spin text-sky-400" /> Loading metadata...
        </Card>
      )}

      {selectedDetails && !detailsLoading && (
        <Card className="p-6">
          <div className="grid gap-6 md:grid-cols-[180px_1fr]">
            {selectedDetails.poster_url ? (
              <img
                src={selectedDetails.poster_url}
                alt={selectedDetails.title}
                className="w-full rounded-xl object-cover shadow-lg"
              />
            ) : (
              <div className="flex h-64 items-center justify-center rounded-xl border border-slate-800 bg-slate-900 text-xs text-slate-500">
                No Poster
              </div>
            )}
            <div className="space-y-3">
              <div className="flex flex-wrap items-center gap-2">
                <h3 className="text-2xl font-extrabold text-slate-50">
                  {selectedDetails.title} ({selectedDetails.release_year})
                </h3>
                <Badge variant={selectedDetails.in_trained_dataset ? "emerald" : "violet"}>
                  {selectedDetails.in_trained_dataset
                    ? "Trained Dataset • Hybrid Ready"
                    : `${selectedDetails.category} • Content Pipeline`}
                </Badge>
              </div>
              <p className="text-sm leading-relaxed text-slate-300">
                {selectedDetails.overview || "No overview available."}
              </p>
              <div className="flex flex-wrap gap-2 text-xs text-slate-300">
                <span>
                  <strong>Genres:</strong> {selectedDetails.genres.join(", ") || "N/A"}
                </span>
                <span>•</span>
                <span>
                  <strong>Language:</strong> {selectedDetails.original_language}
                </span>
                <span>•</span>
                <span>
                  <strong>Rating:</strong> ★ {selectedDetails.vote_average}
                </span>
              </div>
              <div className="text-xs text-slate-400">
                <strong>Director / Studio:</strong> {selectedDetails.directors.join(", ") || "N/A"} &nbsp;|&nbsp;{" "}
                <strong>Cast:</strong> {selectedDetails.cast.slice(0, 5).join(", ") || "N/A"}
              </div>
              <div className="pt-2">
                <Button onClick={handleFindSimilar} disabled={recsLoading}>
                  {recsLoading ? <Loader2 className="h-4 w-4 animate-spin" /> : <Sparkles className="h-4 w-4" />}
                  Find Similar Recommendations
                </Button>
              </div>
            </div>
          </div>
        </Card>
      )}

      {/* Dynamic Recommendations Results */}
      {sortedRecs.length > 0 && (
        <div className="space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <h3 className="text-lg font-bold text-slate-100">Top Recommendations</h3>
              {recMeta && <p className="text-xs text-sky-300">{recMeta.path}</p>}
            </div>
            <select
              value={sortBy}
              onChange={(e) => setSortBy(e.target.value as "match" | "rating" | "year")}
              className="rounded-xl border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs text-slate-100"
            >
              <option value="match">Sort: Highest AI Match</option>
              <option value="rating">Sort: Highest Rating</option>
              <option value="year">Sort: Newest Releases</option>
            </select>
          </div>
          <div className="grid gap-4 md:grid-cols-3">
            {sortedRecs.slice(0, 3).map((item, idx) => (
              <RecommendationCard key={item.tmdbId} item={item} index={idx} />
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
