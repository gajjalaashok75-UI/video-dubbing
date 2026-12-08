/* ===========================================================================
   The viewer: the only place picture and sound are actually played.

   Source and dub share one transport because they are two views of the same
   project, and a voice-over is audio only — so the element is a <video> for a
   dub and an <audio> for a voice-over, and the transport only ever touches
   HTMLMediaElement members.
   =========================================================================== */

import type { RefObject } from "react";
import {
  Play, Pause, Stop, SkipBack, FilePlus, Subtitles,
} from "@phosphor-icons/react";
import { Tool, timecode } from "@/components/console";
import { Hint } from "@/ui/Tooltip";
import { langName } from "@/lib/api";
import { cx } from "@/lib/cx";

export function Viewer({
  tab, onTab, src, voiceTrack, voiceLabel, target, duration, current, playing, mediaRef,
  hasDub, onToggle, onSeek, onStop, onMeta, onTime, onPlay, onPause, onEnded, onImport,
}: {
  tab: "source" | "dub";
  onTab: (t: "source" | "dub") => void;
  /** The source clip's object URL, or the rendered output's URL. */
  src: string;
  /** Set for a voice-over, which has no picture. */
  voiceTrack: string;
  /** What the audio-only track is called: "Voice-over" or "Dub audio". */
  voiceLabel: string;
  target: string;
  duration: number;
  current: number;
  playing: boolean;
  mediaRef: RefObject<HTMLMediaElement | null>;
  hasDub: boolean;
  onToggle: () => void;
  onSeek: (s: number) => void;
  onStop: () => void;
  onMeta: (d: number) => void;
  onTime: (s: number) => void;
  onPlay: () => void;
  onPause: () => void;
  onEnded: () => void;
  onImport: () => void;
}) {
  const empty = !src && !voiceTrack;

  return (
    <section className="flex h-full min-h-0 min-w-0 flex-col bg-c-panel">
      <header className="raised flex h-[28px] shrink-0 items-center gap-2 border-b border-c-edge pl-2.5 pr-1.5">
        <h2 className="t-label">Viewer</h2>
        <div className="ml-auto flex items-center gap-1">
          <Tool
            active={tab === "source"}
            onClick={() => onTab("source")}
            disabled={!src}
            data-testid="viewer-source"
          >
            Source
          </Tool>
          <Tool
            active={tab === "dub"}
            onClick={() => onTab("dub")}
            disabled={!hasDub}
            data-testid="viewer-dub"
          >
            Dub
          </Tool>
        </div>
      </header>

      <div className="relative min-h-0 flex-1 bg-c-void">
        {voiceTrack ? (
          <div className="absolute inset-0 grid place-content-center justify-items-center gap-2 px-6 text-center">
            <audio
              ref={mediaRef as RefObject<HTMLAudioElement>}
              key={voiceTrack}
              data-testid="viewer-media"
              src={voiceTrack}
              className="sr-only"
              onLoadedMetadata={(e) => onMeta(e.currentTarget.duration || 0)}
              onTimeUpdate={(e) => onTime(e.currentTarget.currentTime)}
              onPlay={onPlay}
              onPause={onPause}
              onEnded={onEnded}
            />
            <span className="text-[10.5px] font-semibold uppercase tracking-[0.14em] text-c-mute">
              {voiceLabel}
            </span>
            <span className="tnum text-[26px] text-c-text">{timecode(duration)}</span>
            <span className="max-w-[40ch] text-[12px] leading-relaxed text-c-dim">
              {langName(target)} in the cloned voice. Use the transport below, or
              scrub the A2 track.
            </span>
          </div>
        ) : src ? (
          <video
            ref={mediaRef as RefObject<HTMLVideoElement>}
            key={src}
            data-testid="viewer-media"
            src={src}
            playsInline
            className="absolute inset-0 h-full w-full object-contain"
            onLoadedMetadata={(e) => onMeta(e.currentTarget.duration || 0)}
            onTimeUpdate={(e) => onTime(e.currentTarget.currentTime)}
            onPlay={onPlay}
            onPause={onPause}
            onEnded={onEnded}
          />
        ) : (
          <div className="absolute inset-0 grid place-content-center justify-items-center gap-3 px-6 text-center">
            <span className="grid size-12 place-items-center rounded-full border border-c-rule bg-c-well">
              <FilePlus size={20} className="text-c-mute" />
            </span>
            <span className="text-[13px] text-c-dim">No clip in the viewer</span>
            <span className="max-w-[36ch] text-[11.5px] leading-relaxed text-c-mute">
              Import a video on the left, choose an output language, then render.
              Nothing leaves this machine.
            </span>
            <Tool onClick={onImport} icon={<FilePlus size={12} />} className="mt-1">
              Import a clip
            </Tool>
          </div>
        )}
      </div>

      {/* transport */}
      <div className="raised flex h-[32px] shrink-0 items-center gap-1 border-t border-c-edge px-2">
        <Hint label="Go to start (Home)">
          <Tool icon={<SkipBack size={12} weight="fill" />} onClick={() => onSeek(0)} disabled={empty} aria-label="Go to start" />
        </Hint>
        <Hint label={playing ? "Pause (Space)" : "Play (Space)"}>
          <Tool
            icon={playing ? <Pause size={12} weight="fill" /> : <Play size={12} weight="fill" />}
            onClick={onToggle}
            disabled={empty}
            aria-label={playing ? "Pause" : "Play"}
          />
        </Hint>
        <Hint label="Stop">
          <Tool icon={<Stop size={12} weight="fill" />} onClick={onStop} disabled={empty} aria-label="Stop" />
        </Hint>

        <span className="tnum ml-2 text-[12px] text-c-text">{timecode(current)}</span>
        <span className="text-[12px] text-c-mute">/</span>
        <span className="tnum text-[12px] text-c-mute">{timecode(duration)}</span>

        <span className={cx(
          "ml-auto hidden min-w-0 items-center gap-1.5 truncate text-[10.5px] font-semibold uppercase tracking-[0.12em] sm:flex",
          tab === "dub" && !voiceTrack ? "text-c-good" : "text-c-mute"
        )}>
          {tab === "dub" && !voiceTrack && <Subtitles size={11} />}
          {voiceTrack ? voiceLabel : tab === "dub" ? "Rendered dub" : "Source"}
        </span>
      </div>
    </section>
  );
}
