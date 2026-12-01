import { useEffect, useState } from "react";
import { Loader2 } from "lucide-react";
import { Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { api, type RecommendationItem } from "@/lib/api";
import { Badge } from "@/components/ui/badge";
import { Card } from "@/components/ui/card";
import { RecommendationCard } from "@/components/RecommendationCard";

interface Props {
  movieId: number;
  movieTitle: string;
  userId: number;
  mode: string;
  topN: number;
  excludeWatched: boolean;
  customCw: number | null;
}

export function HybridRecommendationsTab({
  movieId,
  movieTitle,
  userId,
  mode,
  topN,
  excludeWatched,
  customCw,
}: Props) {
  const [recs, setRecs] = useState<RecommendationItem[]>([]);
  const [profileState, setProfileState] = useState("Loading...");
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    if (!movieId) return;
    let cancelled = false;
    setLoading(true);
    api
      .recommendations({ id: movieId, userId, mode, topN, excludeWatched, customCw })
      .then((res) => {
        if (!cancelled) {
          setRecs(res.recommendations);
          setProfileState(res.meta.profile_state || "Active");
        }
      })
      .finally(() => !cancelled && setLoading(false));
    return () => {
      cancelled = true;
    };
  }, [movieId, userId, mode, topN, excludeWatched, customCw]);

  if (loading) {
    return (
      <Card className="flex items-center justify-center p-12 text-slate-300">
        <Loader2 className="mr-2 h-5 w-5 animate-spin text-sky-400" /> Computing Hybrid SVD + TF-IDF scores...
      </Card>
    );
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-2.5">
          <h2 className="text-lg font-bold text-slate-100">
            Top {topN} Personalized Picks for User <span className="text-sky-300">#{userId}</span>
          </h2>
          <Badge variant="emerald">{profileState}</Badge>
        </div>
        <span className="text-xs text-slate-400">
          Seed: <strong className="text-slate-200">{movieTitle}</strong> • Mode:{" "}
          <strong className="text-slate-200">{mode}</strong>
        </span>
      </div>

      <div className="grid gap-4 md:grid-cols-3">
        {recs.slice(0, 3).map((item, idx) => (
          <RecommendationCard key={item.tmdbId} item={item} index={idx} />
        ))}
      </div>

      <Card className="p-5">
        <h3 className="mb-4 text-sm font-semibold text-slate-200">
          AI Score Decomposition (Content vs. Collaborative vs. Hybrid)
        </h3>
        <div className="h-80 w-full">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={recs}>
              <CartesianGrid strokeDasharray="3 3" stroke="#1E293B" />
              <XAxis dataKey="title" tick={{ fill: "#94A3B8", fontSize: 11 }} interval={0} angle={-18} textAnchor="end" height={60} />
              <YAxis tick={{ fill: "#94A3B8", fontSize: 11 }} />
              <Tooltip contentStyle={{ backgroundColor: "#0F172A", borderColor: "#334155", borderRadius: 12 }} />
              <Legend />
              <Bar dataKey="Content Score" fill="#38BDF8" radius={[4, 4, 0, 0]} />
              <Bar dataKey="Collaborative Score" fill="#34D399" radius={[4, 4, 0, 0]} />
              <Bar dataKey="Hybrid Score" fill="#A78BFA" radius={[4, 4, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </Card>
    </div>
  );
}
