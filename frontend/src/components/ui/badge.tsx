import * as React from "react";
import { cva, type VariantProps } from "class-variance-authority";
import { cn } from "@/lib/utils";

const badgeVariants = cva(
  "inline-flex items-center gap-1 rounded-full px-3 py-1 text-xs font-semibold transition-colors",
  {
    variants: {
      variant: {
        default: "bg-sky-500/15 text-sky-300 border border-sky-400/30",
        violet: "bg-violet-500/15 text-violet-300 border border-violet-400/30",
        emerald: "bg-emerald-500/15 text-emerald-300 border border-emerald-400/30",
        amber: "bg-amber-500/15 text-amber-300 border border-amber-400/30",
      },
    },
    defaultVariants: {
      variant: "default",
    },
  }
);

export interface BadgeProps extends React.HTMLAttributes<HTMLSpanElement>, VariantProps<typeof badgeVariants> {}

export function Badge({ className, variant, ...props }: BadgeProps) {
  return <span className={cn(badgeVariants({ variant }), className)} {...props} />;
}
