import * as React from "react";
import { cva, type VariantProps } from "class-variance-authority";
import { cn } from "@/lib/utils";

const badgeVariants = cva(
  "inline-flex items-center rounded-md px-2.5 py-0.5 text-xs font-semibold leading-5 whitespace-nowrap transition-colors",
  {
    variants: {
      variant: {
        default: "bg-[#1d4354] text-white",
        secondary: "bg-slate-100 text-slate-800",
        outline: "border border-slate-300 text-slate-700 bg-white",
        success: "bg-[#f0fdf4] text-[#15803d] border border-emerald-200/80",
        info: "bg-[#e9f2f6] text-[#1d4354] border border-[#cbd5e1]",
        warning: "bg-[#fffbeb] text-[#b45309] border border-amber-200/80",
        danger: "bg-[#fef2f2] text-[#b91c1c] border border-red-200/80",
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
