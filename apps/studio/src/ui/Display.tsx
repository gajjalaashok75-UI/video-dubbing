import type { ReactNode } from "react";
import { cx } from "@/lib/cx";

export type Tone = "good" | "warn" | "bad" | "accent" | "mute";

const TONE_TEXT: Record<Tone, string> = {
  good: "text-c-good",
  warn: "text-c-warn",
  bad: "text-c-bad",
  accent: "text-c-accent",
  mute: "text-c-mute",
};

const TONE_BG: Record<Tone, string> = {
  good: "bg-c-good",
  warn: "bg-c-warn",
  bad: "bg-c-bad",
  accent: "bg-c-accent",
  mute: "bg-c-mute",
};

/**
 * A proportion against its container: how much of a phrase's slot the current
 * take occupies, how far a render has got, how full the disk is.
 *
 * `value` above 1 is drawn clamped but flagged, because an overrun is the one
 * thing the phrase editor exists to show.
 */
export function Meter({
  value, tone = "good", className, label,
}: {
  value: number;
  tone?: Tone;
  className?: string;
  label?: string;
}) {
  const pct = Math.max(0, Math.min(1, value)) * 100;
  return (
    <div
      className={cx("meter", className)}
      role="meter"
      aria-valuemin={0}
      aria-valuemax={100}
      aria-valuenow={Math.round(pct)}
      aria-label={label}
    >
      <span className={TONE_BG[tone]} style={{ width: `${pct}%` }} />
    </div>
  );
}

export function Badge({
  tone = "mute", children, className, icon,
}: {
  tone?: Tone;
  children: ReactNode;
  className?: string;
  icon?: ReactNode;
}) {
  return (
    <span
      className={cx(
        "inline-flex items-center gap-1 rounded-full border px-1.5 py-[1px] text-[10.5px] font-medium leading-[1.5]",
        tone === "good" ? "border-c-good/40 bg-c-good/10 text-c-good"
          : tone === "warn" ? "border-c-warn/40 bg-c-warn/10 text-c-warn"
            : tone === "bad" ? "border-c-bad/40 bg-c-bad/10 text-c-bad"
              : tone === "accent" ? "border-c-accent/40 bg-c-accent/10 text-c-accent"
                : "border-c-rule bg-c-well text-c-mute",
        className
      )}
    >
      {icon}
      {children}
    </span>
  );
}

export { TONE_TEXT, TONE_BG };
