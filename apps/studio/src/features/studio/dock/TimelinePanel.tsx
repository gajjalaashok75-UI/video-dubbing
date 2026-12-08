/**
 * The timeline panel: the existing four-track editor, with the legend the old
 * one never had. A coloured stripe along the bottom of a phrase block meant
 * nothing unless you already knew what it meant.
 */
import { Timeline, type TimelineProps } from "@/components/timeline";
import { cx } from "@/lib/cx";

const LEGEND = [
  { tone: "bg-c-good", label: "fits" },
  { tone: "bg-c-warn", label: "tight" },
  { tone: "bg-c-bad", label: "overruns" },
  { tone: "bg-c-mute/60", label: "cut" },
];

export function TimelinePanel({ legend = true, ...props }: TimelineProps & { legend?: boolean }) {
  return (
    <div className="flex min-h-0 flex-1 flex-col">
      {legend && (
        <div className="flex h-[24px] shrink-0 items-center gap-3 border-b border-c-edge bg-c-panel px-2.5">
          <span className="text-[10.5px] uppercase tracking-[0.12em] text-c-mute">Phrase fit</span>
          {LEGEND.map((l) => (
            <span key={l.label} className="flex items-center gap-1 text-[10.5px] text-c-mute">
              <span className={cx("h-[3px] w-4 rounded-full", l.tone)} />
              {l.label}
            </span>
          ))}
          <span className="ml-auto text-[10.5px] text-c-mute">
            Click a block to select; the playhead follows the viewer
          </span>
        </div>
      )}
      <div className="min-h-0 flex-1">
        <Timeline {...props} />
      </div>
    </div>
  );
}
