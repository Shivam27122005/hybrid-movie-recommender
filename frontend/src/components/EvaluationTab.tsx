import { useEffect, useMemo, useState } from "react";
import { Bar, BarChart, CartesianGrid, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { api, type EvaluationResponse } from "@/lib/api";
import { Card } from "@/components/ui/card";

export function EvaluationTab() {
  const [data, setData] = useState<EvaluationResponse | null>(null);
  const [kValue, setKValue] = useState<number>(10);

  useEffect(() => {
    api.evaluation().then(setData);
  }, []);

  const kRows = useMemo(() => (data?.metrics || []).filter((m) => m.K === kValue), [data, kValue]);

  const barData = useMemo(() => {
    const metrics = ["Precision@K", "Recall@K", "F1@K", "NDCG@K", "MAP@K"] as const;
    return metrics.map((metric) => {
      const row: Record<string, string | number> = { metric };
      kRows.forEach((r) => {
        row[r.Model] = Number(r[metric].toFixed(4));
      });
      return row;
    });
  }, [kRows]);

  const lineData = useMemo(() => {
    const ks = [5, 10, 20];
    return ks.map((k) => {
      const entry: Record<string, string | number> = { K: `K=${k}` };
      (data?.metrics || [])
        .filter((m) => m.K === k)
        .forEach((r) => {
          entry[r.Model] = Number(r["NDCG@K"].toFixed(4));
        });
      return entry;
    });
  }, [data]);

  if (!data) return null;

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-lg font-bold text-slate-100">Comparative Model Evaluation</h2>
          <p className="text-xs text-slate-400">
            Unified Test Cohort • RMSE: {data.rmse} • MAE: {data.mae} • R²: {data.r2}
          </p>
        </div>
        <select
          value={kValue}
          onChange={(e) => setKValue(Number(e.target.value))}
          className="rounded-xl border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs text-slate-100"
        >
          <option value={5}>Cutoff K = 5</option>
          <option value={10}>Cutoff K = 10</option>
          <option value={20}>Cutoff K = 20</option>
        </select>
      </div>

      <Card className="overflow-x-auto p-4">
        <table className="w-full text-left text-xs">
          <thead className="border-b border-slate-800 text-slate-400">
            <tr>
              <th className="py-2 pr-4">Model</th>
              <th className="py-2 pr-4">Precision@{kValue}</th>
              <th className="py-2 pr-4">Recall@{kValue}</th>
              <th className="py-2 pr-4">F1@{kValue}</th>
              <th className="py-2 pr-4">NDCG@{kValue}</th>
              <th className="py-2 pr-4">MAP@{kValue}</th>
              <th className="py-2 pr-4">HitRate@{kValue}</th>
              <th className="py-2">Coverage@{kValue}</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-800/60">
            {kRows.map((r) => (
              <tr key={r.Model} className={r.Model === "Hybrid" ? "bg-sky-500/10 font-semibold text-sky-200" : "text-slate-200"}>
                <td className="py-2.5 pr-4">{r.Model}</td>
                <td className="py-2.5 pr-4">{r["Precision@K"].toFixed(4)}</td>
                <td className="py-2.5 pr-4">{r["Recall@K"].toFixed(4)}</td>
                <td className="py-2.5 pr-4">{r["F1@K"].toFixed(4)}</td>
                <td className="py-2.5 pr-4">{r["NDCG@K"].toFixed(4)}</td>
                <td className="py-2.5 pr-4">{r["MAP@K"].toFixed(4)}</td>
                <td className="py-2.5 pr-4">{(r["HitRate@K"] * 100).toFixed(2)}%</td>
                <td className="py-2.5">{(r["Coverage@K"] * 100).toFixed(2)}%</td>
              </tr>
            ))}
          </tbody>
        </table>
      </Card>

      <div className="grid gap-5 md:grid-cols-2">
        <Card className="p-5">
          <h3 className="mb-3 text-sm font-semibold text-slate-200">Ranking Metrics (K = {kValue})</h3>
          <div className="h-72 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={barData}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1E293B" />
                <XAxis dataKey="metric" tick={{ fill: "#94A3B8", fontSize: 11 }} />
                <YAxis tick={{ fill: "#94A3B8", fontSize: 11 }} />
                <Tooltip contentStyle={{ backgroundColor: "#0F172A", borderColor: "#334155", borderRadius: 12 }} />
                <Legend />
                <Bar dataKey="Content-Based" fill="#38BDF8" radius={[4, 4, 0, 0]} />
                <Bar dataKey="Collaborative Filtering" fill="#34D399" radius={[4, 4, 0, 0]} />
                <Bar dataKey="Hybrid" fill="#A78BFA" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </Card>

        <Card className="p-5">
          <h3 className="mb-3 text-sm font-semibold text-slate-200">NDCG@K Across Cutoff Values</h3>
          <div className="h-72 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={lineData}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1E293B" />
                <XAxis dataKey="K" tick={{ fill: "#94A3B8", fontSize: 11 }} />
                <YAxis tick={{ fill: "#94A3B8", fontSize: 11 }} />
                <Tooltip contentStyle={{ backgroundColor: "#0F172A", borderColor: "#334155", borderRadius: 12 }} />
                <Legend />
                <Line type="monotone" dataKey="Content-Based" stroke="#38BDF8" strokeWidth={2.5} />
                <Line type="monotone" dataKey="Collaborative Filtering" stroke="#34D399" strokeWidth={2.5} />
                <Line type="monotone" dataKey="Hybrid" stroke="#A78BFA" strokeWidth={3} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </Card>
      </div>
    </div>
  );
}
