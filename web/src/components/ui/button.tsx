import * as React from "react";
import { Slot } from "@radix-ui/react-slot";
import { cva, type VariantProps } from "class-variance-authority";
import { cn } from "@/lib/utils";

const buttonVariants = cva(
  "inline-flex items-center justify-center gap-2 whitespace-nowrap rounded-lg text-sm font-semibold transition-all duration-150 cursor-pointer select-none focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--kit-primary)] disabled:pointer-events-none disabled:cursor-not-allowed disabled:opacity-50 active:scale-[0.99] [&_svg]:pointer-events-none [&_svg]:size-4 [&_svg]:shrink-0",
  {
    variants: {
      variant: {
        default:
          "bg-[#1d4354] text-white hover:bg-[#14303d] shadow-xs dark:bg-[#21536a] dark:hover:bg-[#296580]",
        secondary:
          "bg-slate-100 text-slate-900 hover:bg-slate-200 dark:bg-[#16202b] dark:text-[#e6edf3] dark:hover:bg-[#1e2b3a]",
        outline:
          "border border-slate-300 bg-white text-slate-900 hover:bg-slate-50 hover:border-slate-400 dark:border-[#334457] dark:bg-[#111922] dark:text-[#e6edf3] dark:hover:bg-[#16202b] dark:hover:border-[#475d75]",
        ghost:
          "text-slate-700 hover:bg-slate-100 hover:text-slate-950 dark:text-[#cbd5e1] dark:hover:bg-[#16202b] dark:hover:text-[#e6edf3]",
        destructive:
          "bg-[#b91c1c] text-white hover:bg-red-800 shadow-xs dark:bg-red-700 dark:hover:bg-red-600",
        link: "text-[#1d4354] underline underline-offset-4 hover:text-[#14303d] p-0 h-auto dark:text-[#56a8c8] dark:hover:text-[#7cc4df]",
      },
      size: {
        default: "min-h-10 px-4 py-2",
        sm: "min-h-8 rounded-lg px-3 text-xs",
        lg: "min-h-11 rounded-lg px-6 text-base",
        icon: "h-9 w-9 p-0",
      },
    },
    defaultVariants: {
      variant: "default",
      size: "default",
    },
  },
);

export interface ButtonProps
  extends React.ButtonHTMLAttributes<HTMLButtonElement>,
    VariantProps<typeof buttonVariants> {
  asChild?: boolean;
}

const Button = React.forwardRef<HTMLButtonElement, ButtonProps>(
  ({ className, variant, size, asChild = false, ...props }, ref) => {
    const Comp = asChild ? Slot : "button";
    return (
      <Comp
        ref={ref}
        data-slot="button"
        className={cn(buttonVariants({ variant, size, className }))}
        {...props}
      />
    );
  },
);
Button.displayName = "Button";

export { Button, buttonVariants };
