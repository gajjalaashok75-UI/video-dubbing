/**
 * A stylised picture of the studio, drawn in CSS.
 *
 * The welcome page has to render on a Colab VM with no network, so it cannot
 * depend on a screenshot file or a font request. This is a diagram of the
 * layout rather than a fake result: the panels, the four timeline tracks and
 * the phrase blocks are the shapes the real screen uses.
 */
import { cx } from "@/lib/cx";

/** Deterministic bars, so the "waveform" is the same on every render. */
function bars(n: number, seed: number): number[] {
  let s = seed;
  const out: number[] = [];
  for (let i = 0; i < n; i++) {
    s = (s * 1664525 + 1013904223) % 4294967296;
    const base = (s / 4294967296) * 0.75 + 0.12;
    const envelope = 0.45 + 0.55 * Math.abs(Math.sin((i / n) * Math.PI * 3.1));
    out.push(Math.min(1, base * envelope + 0.08));
  }
  return out;
}

const PHRASES = [
  { w: 15, tone: "good" },
  { w: 11, tone: "good" },
  { w: 9, tone: "warn" },
  { w: 14, tone: "good" },
  { w: 7, tone: "bad" },
  { w: 12, tone: "good" },
  { w: 10, tone: "good" },
  { w: 13, tone: "warn" },
];

const TONE = {
  good: "bg-[#2c6b52] border-[#3d8a6b]",
  warn: "bg-[#6b5426] border-[#96763a]",
  bad: "bg-[#6b2f2a] border-[#96463e]",
} as const;

export function StudioPreview({ className }: { className?: string }) {
  const wave = bars(96, 7);
  const reference = bars(30, 19);

  return (
    <div
      className={cx(
        "overflow-hidden rounded-[10px] border border-c-rule bg-c-void shadow-[0_30px_80px_-40px_rgb(0_0_0/0.8)]",
        className
      )}
      aria-hidden
    >
      {/* title strip */}
      <div className="flex h-7 items-center gap-2 border-b border-c-edge bg-c-raise px-2.5">
        <span className="size-1.5 rounded-full bg-[#4f8cf7]" />
        <span className="text-[9px] font-semibold tracking-[0.16em] text-c-dim">VIDEOTRANS</span>
        <span className="rounded-[2px] bg-c-accent-dim px-1.5 py-0.5 text-[8px] font-semibold tracking-[0.1em] text-c-accent-ink">
          STUDIO
        </span>
        <span className="ml-auto text-[9px] text-c-mute">Republic Day address · Hindi</span>
      </div>

      <div className="flex min-h-[196px]">
        {/* media pool */}
        <div className="hidden w-[86px] shrink-0 flex-col gap-1 border-r border-c-edge bg-c-panel p-1.5 sm:flex">
          <span className="text-[7.5px] font-semibold tracking-[0.14em] text-c-mute">MEDIA</span>
          <div className="h-7 rounded-[2px] bg-c-accent-dim/60" />
          <div className="h-5 rounded-[2px] bg-c-well" />
          <div className="h-5 rounded-[2px] bg-c-well" />
          <span className="mt-1 text-[7.5px] font-semibold tracking-[0.14em] text-c-mute">OUTPUTS</span>
          <div className="h-5 rounded-[2px] bg-c-well" />
          <div className="h-5 rounded-[2px] bg-c-well" />
        </div>

        {/* viewer */}
        <div className="flex min-w-0 flex-1 flex-col">
          <div className="relative flex-1 bg-[#0a0c0e]">
            <div className="absolute inset-0 grid place-items-center">
              <div className="flex flex-col items-center gap-1.5">
                <div className="h-10 w-10 rounded-full bg-gradient-to-b from-[#3a444d] to-[#22282e]" />
                <div className="h-6 w-16 rounded-t-[10px] bg-[#2b333a]" />
                <span className="mt-1 rounded-full bg-black/50 px-2 py-0.5 text-[8px] tracking-wide text-c-dim">
                  dubbed · lip-synced
                </span>
              </div>
            </div>
          </div>
          {/* transport */}
          <div className="flex h-6 items-center gap-1.5 border-t border-c-edge bg-c-raise px-2">
            <span className="size-0 border-y-[3px] border-l-[5px] border-y-transparent border-l-c-dim" />
            <span className="size-[5px] bg-c-dim" />
            <span className="tnum text-[8px] text-c-text">00:00:12.40</span>
            <span className="tnum text-[8px] text-c-mute">/ 00:00:46.62</span>
            <span className="ml-auto text-[7.5px] tracking-[0.12em] text-c-mute">RENDERED DUB</span>
          </div>
        </div>

        {/* inspector */}
        <div className="hidden w-[104px] shrink-0 flex-col gap-1.5 border-l border-c-edge bg-c-panel p-2 md:flex">
          <span className="text-[7.5px] font-semibold tracking-[0.14em] text-c-mute">INSPECTOR</span>
          <div className="h-4 rounded-[2px] bg-c-well" />
          <div className="h-4 rounded-[2px] bg-c-well" />
          <span className="text-[7.5px] font-semibold tracking-[0.14em] text-c-mute">VOICE</span>
          <div className="flex items-center gap-1">
            <span className="size-1.5 rounded-full bg-c-good" />
            <span className="text-[8px] text-c-dim">SPK_00 · cloned</span>
          </div>
          <div className="h-1 rounded-full bg-c-well">
            <div className="h-full w-[88%] rounded-full bg-c-good" />
          </div>
          <span className="text-[8px] text-c-mute">voice match 88%</span>
          <div className="mt-auto rounded-[2px] bg-c-accent py-1 text-center text-[8px] font-semibold text-[#08101f]">
            Render
          </div>
        </div>
      </div>

      {/* dock */}
      <div className="border-t border-c-edge bg-c-panel">
        <div className="flex h-6 items-center gap-1 border-b border-c-edge px-1.5">
          {["TIMELINE", "DIALOGUE", "SPEAKERS", "REPORT"].map((t, i) => (
            <span
              key={t}
              className={cx(
                "rounded-[2px] px-1.5 py-0.5 text-[7.5px] font-semibold tracking-[0.1em]",
                i === 0 ? "bg-c-accent-dim text-c-accent-ink" : "text-c-mute"
              )}
            >
              {t}
            </span>
          ))}
          <span className="tnum ml-auto text-[8px] text-c-text">00:00:12.40</span>
        </div>

        <div className="p-1.5">
          {/* ruler */}
          <div className="mb-1 ml-[26px] flex justify-between text-[6.5px] text-c-mute">
            {["0:00", "0:10", "0:20", "0:30", "0:40"].map((t) => (
              <span key={t}>{t}</span>
            ))}
          </div>

          {[
            { name: "V1", kind: "video" },
            { name: "A1", kind: "ref" },
            { name: "A2", kind: "dub" },
          ].map((track) => (
            <div key={track.name} className="mb-1 flex items-center gap-1">
              <span className="w-[22px] shrink-0 text-right text-[6.5px] font-semibold tracking-[0.08em] text-c-mute">
                {track.name}
              </span>
              <div className="relative h-4 flex-1 overflow-hidden rounded-[1px] bg-c-well">
                {track.kind === "video" && <div className="absolute inset-0 bg-[#252b31]" />}
                {track.kind === "ref" && (
                  <div className="absolute inset-y-0 left-0 flex w-[28%] items-center gap-px bg-[#16243d] px-1">
                    {reference.map((v, i) => (
                      <span key={i} className="flex-1 rounded-full bg-c-accent/70" style={{ height: `${v * 70}%` }} />
                    ))}
                  </div>
                )}
                {track.kind === "dub" && (
                  <div className="absolute inset-0 flex items-center gap-px px-px">
                    {wave.map((v, i) => (
                      <span key={i} className="flex-1 rounded-full bg-c-good/60" style={{ height: `${v * 80}%` }} />
                    ))}
                  </div>
                )}
              </div>
            </div>
          ))}

          {/* phrase blocks */}
          <div className="ml-[26px] flex gap-px">
            {PHRASES.map((p, i) => (
              <span
                key={i}
                className={cx("h-2 rounded-[1px] border-b-2", TONE[p.tone as keyof typeof TONE])}
                style={{ width: `${p.w}%` }}
              />
            ))}
          </div>
        </div>
      </div>
    </div>
  );
}
