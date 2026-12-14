/* ===========================================================================
   The dock.

   Five panels share the bottom of the studio, and they are all about the same
   project: where things are (Timeline), what is said (Dialogue), who says it
   (Speakers), what the run left on disk (Files), and what it actually did
   (Report). They used to be split
   between a 170px strip and a scrolling inspector, which is why the phrase
   editor was three scrolls away from the timeline it edits.
   =========================================================================== */

import type { ReactNode } from "react";
import * as T from "@radix-ui/react-tabs";
import { cx } from "@/lib/cx";

export type DockTab = "timeline" | "dialogue" | "speakers" | "files" | "report";

const TABS: { key: DockTab; label: string }[] = [
  { key: "timeline", label: "Timeline" },
  { key: "dialogue", label: "Dialogue" },
  { key: "speakers", label: "Speakers" },
  { key: "files", label: "Files" },
  { key: "report", label: "Report" },
];

export function Dock({
  tab, onTab, badges, panels,
}: {
  tab: DockTab;
  onTab: (t: DockTab) => void;
  /** Counts and flags drawn beside a tab label. */
  badges?: Partial<Record<DockTab, ReactNode>>;
  /** One panel per tab. Not `children`: this is a map, not a slot. */
  panels: Partial<Record<DockTab, ReactNode>>;
}) {
  return (
    <T.Root
      value={tab}
      onValueChange={(v) => onTab(v as DockTab)}
      className="flex h-full min-h-0 flex-1 flex-col bg-c-panel"
    >
      <div className="raised flex h-[32px] shrink-0 items-stretch border-b border-c-edge">
        <T.List className="flex min-w-0 items-stretch overflow-x-auto" aria-label="Studio panels">
          {TABS.map((t) => (
            <T.Trigger
              key={t.key}
              value={t.key}
              className={cx("dock-tab flex shrink-0 items-center gap-1.5")}
              data-active={tab === t.key}
              data-testid={`dock-${t.key}`}
            >
              {t.label}
              {badges?.[t.key]}
            </T.Trigger>
          ))}
        </T.List>
      </div>

      {TABS.map((t) => (
        <T.Content
          key={t.key}
          value={t.key}
          className="flex min-h-0 flex-1 flex-col outline-none"
        >
          {panels[t.key]}
        </T.Content>
      ))}
    </T.Root>
  );
}
