import type { ComponentPropsWithoutRef, ReactNode } from "react";
import { cx } from "@/lib/cx";

type Variant = "primary" | "default" | "ghost" | "danger";
type Size = "sm" | "md" | "lg";

const BASE =
  "inline-flex items-center justify-center gap-2 rounded-full font-medium " +
  "transition-[background-color,color,box-shadow,transform] duration-150 " +
  "active:translate-y-px disabled:pointer-events-none disabled:opacity-45";

const VARIANTS: Record<Variant, string> = {
  primary:
    "bg-accent text-on-accent shadow-[inset_0_1px_0_rgb(255_255_255/0.18),0_6px_16px_-10px_var(--color-accent)] hover:bg-accent-2",
  default:
    "border border-line bg-surface text-ink hover:border-line-2 hover:bg-surface-2",
  ghost: "text-ink-2 hover:bg-surface-2 hover:text-ink",
  danger: "border border-bad/40 bg-bad/10 text-bad hover:bg-bad/15",
};

const SIZES: Record<Size, string> = {
  sm: "h-8 px-3 text-[12.5px]",
  md: "h-10 px-4 text-[13.5px]",
  lg: "h-12 px-6 text-[15px]",
};

export function Button({
  variant = "default",
  size = "md",
  icon,
  trailing,
  className,
  children,
  ...rest
}: {
  variant?: Variant;
  size?: Size;
  icon?: ReactNode;
  trailing?: ReactNode;
  children?: ReactNode;
} & ComponentPropsWithoutRef<"button">) {
  return (
    <button
      type="button"
      className={cx(BASE, VARIANTS[variant], SIZES[size], className)}
      {...rest}
    >
      {icon}
      {children}
      {trailing}
    </button>
  );
}

/** A square button carrying only an icon. Always give it an aria-label. */
export function IconButton({
  variant = "ghost",
  size = "md",
  className,
  children,
  ...rest
}: {
  variant?: Variant;
  size?: Size;
  children: ReactNode;
} & ComponentPropsWithoutRef<"button">) {
  const box = size === "sm" ? "size-8" : size === "lg" ? "size-12" : "size-10";
  return (
    <button
      type="button"
      className={cx(BASE, VARIANTS[variant], box, "px-0", className)}
      {...rest}
    >
      {children}
    </button>
  );
}
