import { useEffect, useState } from "react";
import { BarChart3, Compass, Dna, Film, Scale, Sparkles, TrendingDown, Users } from "lucide-react";
import { motion } from "motion/react";
import { api, type CatalogInitResponse, type HealthResponse } from "@/lib/api";
import { Badge } from "@/components/ui/badge";
import { Card } from "@/components/ui/card";
import { EvaluationTab } from "@/components/EvaluationTab";
import { HybridRecommendationsTab } from "@/components/HybridRecommendationsTab";
import { SmartSearchTab } from "@/components/SmartSearchTab";
import { UserDnaTab } from "@/components/UserDnaTab";

type TabId = "discover" | "recommendations" | "evaluation" | "dna";

export function App() {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [catalog, setCatalog] = useState<CatalogInitResponse | null>(null);
  const [activeTab, setActiveTab] = useState<TabId>("discover");

  const [selectedMovieId, setSelectedMovieId] = useState<number>(19995);
  const [selectedMovieTitle, setSelectedMovieTitle] = useState<string>("Avatar");
  const [selectedUserId, setSelectedUserId] = useState<number>(1);
  const [mode, setMode] = useState<string>("Adaptive Hybrid");
  const [topN, setTopN] = useState<number>(10);
  const [excludeWatched, setExcludeWatched] = useState<boolean>(true);
  const [manualWeight, setManualWeight] = useState<boolean>(false);
  const [customCw, setCustomCw] = useState<number>(0.5);

  useEffect(() => {
    api.health().then(setHealth).catch(() => null);
    api.catalogInit().then((c) => {
      setCatalog(c);
      const avatar = c.movies.find((m) => m.title === "Avatar") || c.movies[0];
      if (avatar) {
        setSelectedMovieId(avatar.tmdbId);
        setSelectedMovieTitle(avatar.title);
      }
      if (c.users.length) {
        setSelectedUserId(c.users[0]);
      }
    });
  }, []);

  const tabs: { id: TabId; label: string; icon: React.ReactNode }[] = [
    { id: "discover", label: "Discover Any Movie", icon: <Compass className="h-4 w-4" /> },
    { id: "recommendations", label: "AI Recommendations", icon: <Sparkles className="h-4 w-4" /> },
    { id: "evaluation", label: "Model Evaluation", icon: <BarChart3 className="h-4 w-4" /> },
    { id: "dna", label: "User DNA", icon: <Dna className="h-4 w-4" /> },
  ];

  const cbWeight = manualWeight ? customCw : mode === "Equal Hybrid (0.5 / 0.5)" ? 0.5 : 0.5;
  const cfWeight = 1 - cbWeight;

  return (
    <div className="min-h-screen bg-[#080B16] text-slate-50">
      <div className="mx-auto grid max-w-[1440px] gap-6 px-4 py-6 lg:grid-cols-[290px_1fr] lg:px-8">
        {/* Sidebar Controls */}
        <aside className="space-y-5">
          <Card className="p-5">
            <div className="mb-3 flex items-center gap-2.5">
              <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-gradient-to-br from-sky-400 to-violet-500 text-slate-950">
                <Film className="h-5 w-5" />
              </div>
              <div>
                <div className="text-sm font-bold text-slate-100">Hybrid Recommender</div>
                <div className="text-[11px] text-slate-400">FastAPI + React ML Engine</div>
              </div>
            </div>

            {health && (
              <div className="mb-4 flex flex-wrap gap-1.5">
                <Badge variant={health.is_demo ? "amber" : "emerald"}>
                  {health.is_demo ? "Demo Mode" : "Full Colab Model"}
                </Badge>
                <Badge variant={health.tmdb_configured ? "default" : "amber"}>
                  {health.tmdb_configured ? "TMDB Live" : "TMDB Key Needed"}
                </Badge>
              </div>
            )}

            <div className="space-y-4 border-t border-slate-800 pt-4 text-xs">
              <div>
                <label className="mb-1.5 block font-semibold text-slate-300">Catalog Reference Movie</label>
                <select
                  value={selectedMovieId}
                  onChange={(e) => {
                    const id = Number(e.target.value);
                    setSelectedMovieId(id);
                    const found = catalog?.movies.find((m) => m.tmdbId === id);
                    if (found) setSelectedMovieTitle(found.title);
                  }}
                  className="w-full rounded-xl border border-slate-700 bg-[#0B1020] px-3 py-2 text-slate-100 outline-none focus:border-sky-400"
                >
                  {(catalog?.movies || []).map((m) => (
                    <option key={m.tmdbId} value={m.tmdbId}>
                      {m.title}
                    </option>
                  ))}
                </select>
              </div>

              <div>
                <label className="mb-1.5 block font-semibold text-slate-300">Target User ID</label>
                <select
                  value={selectedUserId}
                  onChange={(e) => setSelectedUserId(Number(e.target.value))}
                  className="w-full rounded-xl border border-slate-700 bg-[#0B1020] px-3 py-2 text-slate-100 outline-none focus:border-sky-400"
                >
                  {(catalog?.users || [1]).map((u) => (
                    <option key={u} value={u}>
                      User #{u}
                    </option>
                  ))}
                </select>
              </div>

              <div>
                <label className="mb-1.5 block font-semibold text-slate-300">AI Fusion Mode</label>
                <select
                  value={mode}
                  onChange={(e) => setMode(e.target.value)}
                  className="w-full rounded-xl border border-slate-700 bg-[#0B1020] px-3 py-2 text-slate-100 outline-none focus:border-sky-400"
                >
                  <option>Adaptive Hybrid</option>
                  <option>Equal Hybrid (0.5 / 0.5)</option>
                  <option>Content-Based Only</option>
                  <option>Collaborative Filtering Only</option>
                </select>
              </div>

              <div>
                <label className="mb-1 flex justify-between font-semibold text-slate-300">
                  <span>Top-N Recommendations</span>
                  <span className="text-sky-300">{topN}</span>
                </label>
                <input
                  type="range"
                  min={5}
                  max={20}
                  value={topN}
                  onChange={(e) => setTopN(Number(e.target.value))}
                  className="w-full accent-sky-400"
                />
              </div>

              <label className="flex cursor-pointer items-center gap-2 text-slate-300">
                <input
                  type="checkbox"
                  checked={excludeWatched}
                  onChange={(e) => setExcludeWatched(e.target.checked)}
                  className="accent-sky-400"
                />
                Exclude Already Watched
              </label>

              <label className="flex cursor-pointer items-center gap-2 text-slate-300">
                <input
                  type="checkbox"
                  checked={manualWeight}
                  onChange={(e) => setManualWeight(e.target.checked)}
                  className="accent-violet-400"
                />
                Manual Weight Override
              </label>

              {manualWeight && (
                <div>
                  <label className="mb-1 flex justify-between font-semibold text-slate-300">
                    <span>Content Weight (α)</span>
                    <span className="text-violet-300">{customCw.toFixed(2)}</span>
                  </label>
                  <input
                    type="range"
                    min={0}
                    max={1}
                    step={0.05}
                    value={customCw}
                    onChange={(e) => setCustomCw(Number(e.target.value))}
                    className="w-full accent-violet-400"
                  />
                </div>
              )}
            </div>
          </Card>
        </aside>

        {/* Main Content */}
        <main className="min-w-0 space-y-6">
          {/* Hero Banner */}
          <motion.header
            initial={{ opacity: 0, y: -10 }}
            animate={{ opacity: 1, y: 0 }}
            className="relative overflow-hidden rounded-3xl border border-sky-400/20 bg-gradient-to-br from-[#151C2E] via-[#0F172A] to-[#151C2E] p-7 shadow-2xl"
          >
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
              <Badge>✦ TF-IDF • COSINE SIMILARITY • BIASED SVD</Badge>
              <Badge variant="violet">⚡ AI Discovery Platform</Badge>
            </div>
            <h1 className="bg-gradient-to-r from-slate-50 via-sky-400 to-violet-400 bg-clip-text text-3xl font-extrabold tracking-tight text-transparent sm:text-4xl">
              Hybrid Movie Recommender
            </h1>
            <p className="mt-2 text-sm text-slate-400 sm:text-base">
              An AI-Powered Personalized Movie Recommendation System
            </p>
          </motion.header>

          {/* Statistics KPI Cards */}
          <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
            <Card className="p-4 hover:-translate-y-0.5 hover:border-sky-400/45">
              <div className="flex items-center justify-between text-xs font-semibold uppercase tracking-wider text-slate-400">
                <span>Indexed Movies</span>
                <Film className="h-4 w-4 text-sky-400" />
              </div>
              <div className="mt-2 bg-gradient-to-r from-sky-400 to-violet-400 bg-clip-text text-2xl font-extrabold text-transparent">
                {health ? health.indexed_movies.toLocaleString() : "—"}
              </div>
            </Card>
            <Card className="p-4 hover:-translate-y-0.5 hover:border-sky-400/45">
              <div className="flex items-center justify-between text-xs font-semibold uppercase tracking-wider text-slate-400">
                <span>User Profiles</span>
                <Users className="h-4 w-4 text-violet-400" />
              </div>
              <div className="mt-2 bg-gradient-to-r from-sky-400 to-violet-400 bg-clip-text text-2xl font-extrabold text-transparent">
                {health ? health.trained_users.toLocaleString() : "—"}
              </div>
            </Card>
            <Card className="p-4 hover:-translate-y-0.5 hover:border-sky-400/45">
              <div className="flex items-center justify-between text-xs font-semibold uppercase tracking-wider text-slate-400">
                <span>Model Error (RMSE / MAE)</span>
                <TrendingDown className="h-4 w-4 text-emerald-400" />
              </div>
              <div className="mt-2 bg-gradient-to-r from-sky-400 to-violet-400 bg-clip-text text-2xl font-extrabold text-transparent">
                {health ? `${health.rmse.toFixed(4)} / ${health.mae.toFixed(4)}` : "—"}
              </div>
            </Card>
            <Card className="p-4 hover:-translate-y-0.5 hover:border-sky-400/45">
              <div className="flex items-center justify-between text-xs font-semibold uppercase tracking-wider text-slate-400">
                <span>Fusion Weights (CB / CF)</span>
                <Scale className="h-4 w-4 text-sky-400" />
              </div>
              <div className="mt-2 bg-gradient-to-r from-sky-400 to-violet-400 bg-clip-text text-2xl font-extrabold text-transparent">
                {cbWeight.toFixed(2)} / {cfWeight.toFixed(2)}
              </div>
            </Card>
          </div>

          {/* Navigation Tabs */}
          <div className="flex flex-wrap gap-2 rounded-2xl border border-slate-800/80 bg-[#151C2E]/70 p-1.5 backdrop-blur-xl">
            {tabs.map((tab) => (
              <button
                key={tab.id}
                onClick={() => setActiveTab(tab.id)}
                className={`flex cursor-pointer items-center gap-2 rounded-xl px-4 py-2 text-sm font-semibold transition-all ${
                  activeTab === tab.id
                    ? "border border-sky-400/45 bg-gradient-to-r from-sky-400/20 to-violet-400/20 text-slate-50 shadow-md"
                    : "text-slate-400 hover:bg-slate-800/60 hover:text-slate-100"
                }`}
              >
                {tab.icon}
                {tab.label}
              </button>
            ))}
          </div>

          {/* Tab Content */}
          {activeTab === "discover" && (
            <SmartSearchTab
              userId={selectedUserId}
              mode={mode}
              customCw={manualWeight ? customCw : null}
            />
          )}
          {activeTab === "recommendations" && (
            <HybridRecommendationsTab
              movieId={selectedMovieId}
              movieTitle={selectedMovieTitle}
              userId={selectedUserId}
              mode={mode}
              topN={topN}
              excludeWatched={excludeWatched}
              customCw={manualWeight ? customCw : null}
            />
          )}
          {activeTab === "evaluation" && <EvaluationTab />}
          {activeTab === "dna" && <UserDnaTab userId={selectedUserId} />}
        </main>
      </div>
    </div>
  );
}

export default App;
