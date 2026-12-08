/* ===========================================================================
   Console primitives — the furniture the editor layout is assembled from.

   Everything here is deliberately small and hard-edged. Panel headers are
   28px, controls are 26px, labels are 10.5px. A dense tool earns trust by
   showing state, not by breathing; the welcome page does the breathing.

   Radii top out at 3px. Rounded cards are what made the old studio read as a
   web page rather than an application.
   =========================================================================== */

import type { ComponentPropsWithoutRef, ReactNode } from "react";
import { Link } from "react-router-dom";
import { GearSix } from "@phosphor-icons/react";
import { cx } from "@/lib/cx";

/* --- panels --------------------------------------------------------------- */

export function Panel({
  title, right, children, className, bodyClassName, scroll = true,
}: {
  title: string;
  right?: ReactNode;
  children: ReactNode;
  className?: string;
  bodyClassName?: string;
  scroll?: boolean;
}) {
  return (
    <section
      aria-label={title}
      className={cx("flex h-full min-h-0 min-w-0 flex-col bg-c-panel", className)}
    >
      <header className="raised flex h-[28px] shrink-0 items-center gap-2 border-b border-c-edge pl-2.5 pr-1.5">
        <h2 className="t-label">{title}</h2>
        {right && <div className="ml-auto flex items-center gap-1">{right}</div>}
      </header>
      <div className={cx("min-h-0 flex-1", scroll && "overflow-y-auto", bodyClassName)}>
        {children}
      </div>
    </section>
  );
}

/* --- controls ------------------------------------------------------------- */

type ToolProps = {
  active?: boolean;
  primary?: boolean;
  danger?: boolean;
  icon?: ReactNode;
  children?: ReactNode;
} & ComponentPropsWithoutRef<"button">;

export function Tool({ active, primary, danger, icon, children, className, ...rest }: ToolProps) {
  return (
    <button
      type="button"
      className={cx(
        "inline-flex h-[26px] shrink-0 items-center justify-center gap-1.5 rounded-[3px] px-2.5",
        "text-[11.5px] leading-none transition-colors duration-150",
        "disabled:pointer-events-none disabled:opacity-40",
        // 1px down on press: the whole control moves, not just its colour.
        "active:translate-y-px",
        children ? "min-w-[26px]" : "w-[26px] px-0",
        primary
          ? "bg-c-accent font-semibold text-[#08101f] hover:bg-[#6ba0fa]"
          : danger
            ? "border border-c-bad/45 bg-c-bad/10 text-c-bad hover:bg-c-bad/20"
            : active
              ? "bg-c-accent-dim text-c-accent-ink shadow-[inset_0_1px_0_rgb(255_255_255/0.07)]"
              : "raised text-c-dim hover:bg-c-hover hover:text-c-text",
        className
      )}
      {...rest}
    >
      {icon}
      {children}
    </button>
  );
}

/* Inspector row: fixed-width label column so every control lines up on one
   vertical edge, the way a properties panel does. */
export function Row({ label, hint, children }: { label: string; hint?: string; children: ReactNode }) {
  return (
    <div className="flex items-start gap-2 px-2.5 py-[6px]">
      <span className="w-[92px] shrink-0 pt-[5px] text-right text-[11.5px] text-c-mute" title={hint}>
        {label}
      </span>
      <div className="min-w-0 flex-1">{children}</div>
    </div>
  );
}

export const Sel = ({ className, ...rest }: ComponentPropsWithoutRef<"select">) => (
  <select
    className={cx(
      "recessed h-[26px] w-full rounded-[3px] border border-c-edge px-2 text-[11.5px]",
      "text-c-text transition-colors hover:border-c-rule",
      className
    )}
    {...rest}
  />
);

/* --- readouts ------------------------------------------------------------- */

/** Small caps section divider inside a panel body. */
export const Sub = ({ children }: { children: ReactNode }) => (
  <div className="mt-1 border-b border-t border-c-edge bg-c-well/60 px-2.5 py-1.5 text-[10.5px] font-semibold uppercase tracking-[0.13em] text-c-mute">
    {children}
  </div>
);

/** Label/value line. Values are tabular so they do not shift as they update. */
export const Stat = ({ k, v, tone }: { k: string; v: ReactNode; tone?: "good" | "warn" | "bad" }) => (
  <div className="flex items-baseline gap-2 px-2.5 py-[4px] text-[11.5px]">
    <span className="w-[92px] shrink-0 text-right text-c-mute">{k}</span>
    <span
      className={cx(
        "tnum console-text min-w-0 truncate",
        tone === "good" ? "text-c-good" : tone === "warn" ? "text-c-warn" : tone === "bad" ? "text-c-bad" : "text-c-text"
      )}
    >
      {v}
    </span>
  </div>
);

const LAMP = {
  idle: "bg-c-mute",
  run: "bg-c-accent",
  good: "bg-c-good",
  bad: "bg-c-bad",
} as const;

export const Lamp = ({ state, pulse }: { state: keyof typeof LAMP; pulse?: boolean }) => (
  <span
    aria-hidden
    className={cx(
      "size-[7px] shrink-0 rounded-full",
      LAMP[state],
      pulse && "motion-safe:animate-pulse"
    )}
  />
);

/** Hours:minutes:seconds.centiseconds. No fake frame numbers — the pipeline
    never reports a frame rate, so claiming one would be invented precision. */
export function timecode(seconds?: number | null): string {
  if (seconds == null || !Number.isFinite(seconds)) return "--:--:--.--";
  const s = Math.max(0, seconds);
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const sec = Math.floor(s % 60);
  const cs = Math.floor((s % 1) * 100);
  const p = (n: number) => String(n).padStart(2, "0");
  return `${p(h)}:${p(m)}:${p(sec)}.${p(cs)}`;
}

/** The same clock without hours, for a ruler label. */
export const shortTime = (seconds: number) => timecode(seconds).slice(3, 8);

export const bytes = (n: number) =>
  n >= 1 << 30 ? `${(n / (1 << 30)).toFixed(2)} GB`
    : n >= 1 << 20 ? `${(n / (1 << 20)).toFixed(1)} MB`
      : `${Math.max(1, Math.round(n / 1024))} KB`;

/* --- window chrome -------------------------------------------------------- */

export const Mark = ({ className }: { className?: string }) => (
  <svg viewBox="0 0 24 24" className={cx("size-[14px]", className)} fill="none" aria-hidden>
    <rect x="1" y="9" width="3" height="6" rx="1.5" fill="currentColor" opacity=".35" />
    <rect x="6" y="5" width="3" height="14" rx="1.5" fill="currentColor" opacity=".6" />
    <rect x="11" y="2" width="3" height="20" rx="1.5" className="fill-c-accent" />
    <rect x="16" y="6" width="3" height="12" rx="1.5" fill="currentColor" opacity=".6" />
    <rect x="21" y="10" width="3" height="4" rx="1.5" fill="currentColor" opacity=".35" />
  </svg>
);

/** The window's top strip: identity, the page you are on, and a right slot. */
export function TitleBar({
  active, right, onSettings, children,
}: {
  active: string;
  right?: ReactNode;
  /** Opens the settings panel. The gear is only rendered when given. */
  onSettings?: () => void;
  children?: ReactNode;
}) {
  return (
    <header className="raised flex h-[38px] shrink-0 items-center gap-3 border-b border-c-edge px-2.5">
      <Link to="/" className="flex shrink-0 items-center gap-2 text-c-text" title="Projects">
        <Mark />
        <span className="hidden text-[11.5px] font-semibold tracking-[0.14em] sm:inline">
          VIDEOTRANS
        </span>
      </Link>

      {/* The section name is the first thing to go on a narrow window: the
          tabs beside it already say where you are. */}
      <div className="hidden h-4 w-px shrink-0 bg-c-rule sm:block" />
      <span className="hidden shrink-0 text-[11.5px] text-c-dim sm:inline">{active}</span>

      <div className="flex min-w-0 flex-1 items-center gap-3 overflow-x-auto">{children}</div>

      <div className="ml-auto flex items-center gap-3">
        {right}
        {onSettings && (
          <button
            type="button"
            onClick={onSettings}
            aria-label="Settings"
            title="Settings"
            className="rounded-[3px] p-1.5 text-c-mute transition-colors hover:bg-c-hover hover:text-c-text"
          >
            <GearSix size={14} />
          </button>
        )}
      </div>
    </header>
  );
}

export type StudioPage = "media" | "edit" | "deliver";

/**
 * Media / Edit / Deliver, in the studio's top strip.
 *
 * Each page is a whole workspace for the same project rather than a separate
 * document: you are not switching what you have open, you are switching what
 * you are doing to it. A page that cannot apply yet is dimmed with the reason
 * rather than hidden, so the shape of the workflow stays visible from the
 * first import.
 */
export function PageTabs({
  page, onPage, disabled,
}: {
  page: StudioPage;
  onPage: (p: StudioPage) => void;
  /** Page key to the reason it is unavailable. */
  disabled?: Partial<Record<StudioPage, string>>;
}) {
  const pages: { key: StudioPage; label: string }[] = [
    { key: "media", label: "Media" },
    { key: "edit", label: "Edit" },
    { key: "deliver", label: "Deliver" },
  ];
  return (
    <nav className="flex items-center gap-px rounded-[3px] bg-c-well p-px" aria-label="Studio pages">
      {pages.map((p) => {
        const why = disabled?.[p.key];
        const active = page === p.key;
        return (
          <button
            key={p.key}
            type="button"
            onClick={() => !why && onPage(p.key)}
            disabled={!!why}
            aria-current={active ? "page" : undefined}
            title={why}
            className={cx(
              "h-[24px] rounded-[2px] px-3 text-[11.5px] font-medium transition-colors",
              active
                ? "bg-c-accent-dim text-c-accent-ink"
                : why
                  ? "cursor-default text-c-mute/45"
                  : "text-c-dim hover:bg-c-hover hover:text-c-text"
            )}
          >
            {p.label}
          </button>
        );
      })}
    </nav>
  );
}

/** The window's bottom strip. */
export function StatusBar({ children }: { children: ReactNode }) {
  return (
    <footer className="raised flex h-[24px] shrink-0 items-center gap-3 border-t border-c-edge px-2.5 text-[11px] text-c-mute">
      {children}
    </footer>
  );
}
