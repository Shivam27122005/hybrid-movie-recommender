import { useEffect, useState } from "react";
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { api, type UserDnaResponse } from "@/lib/api";
import { Badge } from "@/components/ui/badge";
import { Card } from "@/components/ui/card";

export function UserDnaTab({ userId }: { userId: number }) {
  const [dna, setDna] = useState<UserDnaResponse | null>(null);

  useEffect(() => {
    api.userDna(userId).then(setDna).catch(() => setDna(null));
  }, [userId]);

  if (!dna) return null;

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <h2 className="text-lg font-bold text-slate-100">User #{dna.user_id} Preference DNA</h2>
        <Badge variant="emerald">{dna.profile_state}</Badge>
      </div>

      <div className="grid gap-4 md:grid-cols-3">
        <Card className="p-4">
          <div className="text-xs uppercase text-slate-400">Total Ratings</div>
          <div className="mt-1 text-2xl font-extrabold text-sky-300">{dna.total_ratings}</div>
        </Card>
        <Card className="p-4">
          <div className="text-xs uppercase text-slate-400">Average Rating</div>
          <div className="mt-1 text-2xl font-extrabold text-violet-300">{dna.avg_rating} ★</div>
        </Card>
        <Card className="p-4">
          <div className="text-xs uppercase text-slate-400">Adaptive Weights (CB / CF)</div>
          <div className="mt-1 text-2xl font-extrabold text-emerald-300">
            {dna.adaptive_weights.content.toFixed(2)} / {dna.adaptive_weights.collab.toFixed(2)}
          </div>
        </Card>
      </div>

      <div className="grid gap-5 md:grid-cols-2">
        <Card className="p-5">
          <h3 className="mb-3 text-sm font-semibold text-slate-200">Top Watched Genres</h3>
          <div className="h-72 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={dna.top_genres} layout="vertical">
                <CartesianGrid strokeDasharray="3 3" stroke="#1E293B" />
                <XAxis type="number" tick={{ fill: "#94A3B8", fontSize: 11 }} />
                <YAxis dataKey="genre" type="category" width={90} tick={{ fill: "#94A3B8", fontSize: 11 }} />
                <Tooltip contentStyle={{ backgroundColor: "#0F172A", borderColor: "#334155", borderRadius: 12 }} />
                <Bar dataKey="count" fill="#38BDF8" radius={[0, 6, 6, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </Card>

        <Card className="p-5">
          <h3 className="mb-3 text-sm font-semibold text-slate-200">Rating Distribution</h3>
          <div className="h-72 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={dna.rating_distribution}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1E293B" />
                <XAxis dataKey="rating" tick={{ fill: "#94A3B8", fontSize: 11 }} />
                <YAxis tick={{ fill: "#94A3B8", fontSize: 11 }} />
                <Tooltip contentStyle={{ backgroundColor: "#0F172A", borderColor: "#334155", borderRadius: 12 }} />
                <Bar dataKey="count" fill="#A78BFA" radius={[6, 6, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </Card>
      </div>
    </div>
  );
}
