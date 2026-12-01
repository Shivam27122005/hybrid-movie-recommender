import { ExternalLink, Film, Play, Sparkles, Star } from "lucide-react";
import { motion } from "motion/react";
import type { RecommendationItem } from "@/lib/api";

interface Props {
  item: RecommendationItem;
  index: number;
}

export function RecommendationCard({ item, index }: Props) {
  const genres = (item.genres_text || "")
    .split(/\s+/)
    .filter(Boolean)
    .slice(0, 3)
    .map((g) => g.charAt(0).toUpperCase() + g.slice(1));

  const ytUrl = `https://www.youtube.com/results?search_query=${encodeURIComponent(`${item.title} movie`)}`;
  const detailsUrl = `https://www.imdb.com/find/?q=${encodeURIComponent(item.title)}&s=tt&ttype=ft`;
  const matchPct = `${(item["Hybrid Score"] * 100).toFixed(1)}%`;
  const predTxt =
    item["Predicted Rating"] !== null && item["Predicted Rating"] !== undefined
      ? `${Number(item["Predicted Rating"]).toFixed(2)}★`
      : "Content Only";

  return (
    <motion.div
      initial={{ opacity: 0, y: 14 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.28, delay: index * 0.05 }}
      className="group flex h-[340px] flex-col justify-between rounded-2xl border border-violet-400/25 bg-gradient-to-br from-[#151C2E]/95 to-[#0B101E]/95 p-5 shadow-xl backdrop-blur-xl transition-all duration-300 hover:-translate-y-1 hover:border-sky-400/55 hover:shadow-sky-500/10"
    >
      <div>
        <div className="mb-2.5 flex items-center justify-between gap-2">
          <span className="rounded-full bg-gradient-to-r from-sky-400 to-violet-400 px-3 py-1 text-[11px] font-extrabold text-slate-950">
            #{index + 1} Recommended
          </span>
          <span className="rounded-full border border-sky-400/35 bg-sky-400/10 px-2.5 py-0.5 text-xs font-bold text-sky-300">
            {matchPct} AI Match
          </span>
        </div>

        <a
          href={ytUrl}
          target="_blank"
          rel="noopener noreferrer"
          className="line-clamp-2 min-h-[2.9rem] text-[1.08rem] font-bold leading-snug text-slate-50 transition-colors group-hover:text-sky-300"
        >
          {item.title} <ExternalLink className="mb-0.5 inline h-3.5 w-3.5 opacity-70" />
        </a>

        <div className="mt-2 flex items-center gap-3 text-xs text-slate-300">
          <span className="inline-flex items-center gap-1">
            <Star className="h-3.5 w-3.5 text-amber-400" />
            Pred: <strong className="text-slate-100">{predTxt}</strong>
          </span>
          <span className="text-slate-600">•</span>
          <span>
            TMDB: <strong className="text-slate-100">{item.vote_average ?? "N/A"}</strong>
          </span>
        </div>

        <div className="mt-2.5 flex flex-wrap gap-1.5">
          {(genres.length ? genres : ["Cinema"]).map((g) => (
            <span
              key={g}
              className="rounded-full border border-violet-400/25 bg-violet-400/10 px-2.5 py-0.5 text-[11px] font-semibold text-violet-300"
            >
              {g}
            </span>
          ))}
        </div>

        <p className="mt-2 truncate text-xs text-slate-400">
          <Film className="mr-1 inline h-3.5 w-3.5 text-slate-500" />
          Director: <span className="font-medium text-slate-300">{item.director_text || "N/A"}</span>
        </p>
      </div>

      <div>
        <div className="line-clamp-2 rounded-lg border-l-2 border-sky-400 bg-sky-400/10 px-3 py-2 text-xs leading-relaxed text-slate-200">
          <span className="font-semibold text-sky-300">Why AI picked this:</span> {item.Explanation}
        </div>
        <div className="mt-3 flex gap-2">
          <a
            href={ytUrl}
            target="_blank"
            rel="noopener noreferrer"
            className="flex flex-1 items-center justify-center gap-1.5 rounded-lg border border-rose-500/35 bg-rose-500/15 py-1.5 text-xs font-semibold text-rose-200 transition hover:bg-rose-500/25"
          >
            <Play className="h-3.5 w-3.5" /> Watch Now
          </a>
          <a
            href={detailsUrl}
            target="_blank"
            rel="noopener noreferrer"
            className="flex flex-1 items-center justify-center gap-1.5 rounded-lg border border-sky-400/35 bg-sky-400/15 py-1.5 text-xs font-semibold text-sky-200 transition hover:bg-sky-400/25"
          >
            <Sparkles className="h-3.5 w-3.5" /> Movie Details
          </a>
        </div>
      </div>
    </motion.div>
  );
}
