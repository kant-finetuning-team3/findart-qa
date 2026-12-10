import * as React from "react";
import { cn } from "@/lib/utils";

export const Input = React.forwardRef<HTMLInputElement, React.InputHTMLAttributes<HTMLInputElement>>(
  ({ className, type, ...props }, ref) => (
    <input
      ref={ref}
      type={type}
      data-slot="input"
      className={cn(
        "flex min-h-10 w-full rounded-lg border border-slate-300 bg-white px-3.5 py-2 text-sm text-slate-900 transition-colors placeholder:text-slate-400 hover:border-slate-400 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--kit-primary)] disabled:cursor-not-allowed disabled:opacity-50 dark:border-[#334457] dark:bg-[#16202b] dark:text-[#e6edf3] dark:placeholder:text-[#7d90a6] dark:hover:border-[#475d75]",
        className,
      )}
      {...props}
    />
  ),
);
Input.displayName = "Input";
