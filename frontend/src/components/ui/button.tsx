import * as React from "react";
import { cn } from "@/lib/utils";

export interface ButtonProps extends React.ButtonHTMLAttributes<HTMLButtonElement> {
  variant?: "primary" | "secondary" | "ghost";
  size?: "sm" | "md";
}

export function Button({ className, variant = "primary", size = "md", ...props }: ButtonProps) {
  return (
    <button
      className={cn(
        "inline-flex items-center justify-center gap-2 rounded-xl font-semibold transition-all duration-200 disabled:opacity-50 cursor-pointer",
        size === "sm" ? "px-3 py-1.5 text-xs" : "px-4 py-2.5 text-sm",
        variant === "primary" &&
          "bg-gradient-to-r from-sky-400 to-violet-500 text-slate-950 hover:brightness-110 shadow-lg shadow-sky-500/20",
        variant === "secondary" &&
          "border border-slate-700/80 bg-slate-800/70 text-slate-100 hover:border-sky-400/50 hover:bg-slate-800",
        variant === "ghost" && "text-slate-400 hover:bg-slate-800/60 hover:text-slate-100",
        className
      )}
      {...props}
    />
  );
}
