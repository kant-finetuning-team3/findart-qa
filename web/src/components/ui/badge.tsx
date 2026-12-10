import * as React from "react";
import { cva, type VariantProps } from "class-variance-authority";
import { cn } from "@/lib/utils";

const badgeVariants = cva(
  "inline-flex items-center rounded-md px-2.5 py-0.5 text-xs font-semibold leading-5 whitespace-nowrap transition-colors",
  {
    variants: {
      variant: {
        default: "bg-[#1d4354] text-white dark:bg-[#21536a] dark:text-white",
        secondary:
          "bg-slate-100 text-slate-800 dark:bg-[#16202b] dark:text-[#e6edf3]",
        outline:
          "border border-slate-300 bg-white text-slate-700 dark:border-[#334457] dark:bg-[#111922] dark:text-[#cbd5e1]",
        success:
          "border border-emerald-200/80 bg-[#f0fdf4] text-[#15803d] dark:border-emerald-500/30 dark:bg-emerald-500/15 dark:text-emerald-300",
        info:
          "border border-[#cbd5e1] bg-[#e9f2f6] text-[#1d4354] dark:border-[#56a8c8]/30 dark:bg-[rgba(86,168,200,0.16)] dark:text-[#7cc4df]",
        warning:
          "border border-amber-200/80 bg-[#fffbeb] text-[#b45309] dark:border-amber-500/30 dark:bg-amber-500/15 dark:text-amber-300",
        danger:
          "border border-red-200/80 bg-[#fef2f2] text-[#b91c1c] dark:border-red-500/35 dark:bg-red-500/15 dark:text-red-300",
      },
    },
    defaultVariants: {
      variant: "secondary",
    },
  },
);

export interface BadgeProps
  extends React.HTMLAttributes<HTMLSpanElement>,
    VariantProps<typeof badgeVariants> {}

export function Badge({ className, variant, ...props }: BadgeProps) {
  return <span data-slot="badge" className={cn(badgeVariants({ variant, className }))} {...props} />;
}
