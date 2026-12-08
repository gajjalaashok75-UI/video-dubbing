/* ===========================================================================
   The media pool: what this project is made of.

   One clip, the outputs rendered from it, and the two facts about the clip a
   person actually needs (length, size). "Start over" is here rather than in
   the inspector because it is about the pool, not about a setting.
   =========================================================================== */

import { FilePlus, Trash, Warning } from "@phosphor-icons/react";
import { Tool, Stat, Sub, timecode, bytes } from "@/components/console";
import { Badge } from "@/ui/Display";
import type { JobStatus, ProjectOutput } from "@/lib/api";
import type { JobKind } from "@/lib/pipeline";
import { cx } from "@/lib/cx";

export const MAX_MB = 200;

/** A still from a clip. A <video> paints black until it decodes a frame, and
 *  metadata alone does not decode one, so seeking just past the start forces
 *  a frame out. */
function Thumb({ src }: { src: string }) {
  return (
    <video
      src={src}
      muted
      playsInline
      preload="metadata"
      className="h-full w-full object-cover"
      onLoadedMetadata={(e) => {
        const v = e.currentTarget;
        const at = Number.isFinite(v.duration) && v.duration > 0
          ? Math.min(0.6, v.duration / 2)
          : 0.1;
        try { v.currentTime = at; } catch { /* seeking is best effort */ }
      }}
    />
  );
}

export function MediaPool({
  file, preview, job, outputs, clipDuration, fileError, dragging,
  tab, onTab, onPick, onDragging, onReset, onOpenOutput, outputLabel,
}: {
  file: File | null;
  preview: string;
  job: JobStatus | null;
  outputs: ProjectOutput[];
  clipDuration: number;
  fileError: string;
  dragging: boolean;
  tab: "source" | "dub";
  onTab: (t: "source" | "dub") => void;
  onPick: (f: File | null) => void;
  onDragging: (v: boolean) => void;
  onReset: () => void;
  onOpenOutput: (o: ProjectOutput) => void;
  outputLabel: (kind: JobKind) => string;
}) {
  return (
    <>
      <input
        id="clip" type="file" className="sr-only"
        accept="video/mp4,video/quicktime,video/webm,.mp4,.mov,.webm"
        onChange={(e) => onPick(e.target.files?.[0] ?? null)}
        data-testid="clip-input"
      />

      {!file && !job ? (
        <label
          htmlFor="clip"
          onDragOver={(e) => { e.preventDefault(); onDragging(true); }}
          onDragLeave={() => onDragging(false)}
          onDrop={(e) => { e.preventDefault(); onDragging(false); onPick(e.dataTransfer.files?.[0] ?? null); }}
          className={cx(
            "m-2 grid cursor-pointer place-items-center gap-2 rounded-[4px] border border-dashed px-3 py-9 text-center",
            "transition-colors duration-150",
            dragging ? "border-c-accent bg-c-accent-dim/25" : "border-c-rule hover:border-c-accent"
          )}
        >
          <FilePlus size={20} className="text-c-mute" />
          <span className="text-[12.5px] text-c-dim">Drop a clip, or click to browse</span>
          <span className="text-[11px] leading-snug text-c-mute">
            MP4, MOV, WebM · up to {MAX_MB} MB<br />Any number of speakers
          </span>
        </label>
      ) : (
        <>
          <button
            type="button"
            onClick={() => onTab("source")}
            aria-current={tab === "source" ? "true" : undefined}
            className={cx(
              "flex w-full items-center gap-2 border-b border-c-edge px-2 py-2 text-left transition-colors",
              tab === "source" ? "bg-c-accent-dim/45" : "hover:bg-c-hover"
            )}
          >
            <div className="h-[30px] w-[52px] shrink-0 overflow-hidden rounded-[3px] bg-black">
              {preview ? <Thumb src={preview} /> : job?.url ? <Thumb src={job.url} /> : null}
            </div>
            <span className="console-text min-w-0 flex-1 truncate text-[12px] text-c-text">
              {file?.name ?? job?.name ?? "project"}
            </span>
          </button>

          {(job?.url || job?.dub_audio) && (
            <button
              type="button"
              onClick={() => onTab("dub")}
              aria-current={tab === "dub" ? "true" : undefined}
              className={cx(
                "flex w-full items-center gap-2 border-b border-c-edge px-2 py-2 text-left transition-colors",
                tab === "dub" ? "bg-c-accent-dim/45" : "hover:bg-c-hover"
              )}
            >
              <div className="grid h-[30px] w-[52px] shrink-0 place-items-center rounded-[3px] bg-black text-[9px] font-semibold tracking-[0.08em] text-c-good">
                {job?.url ? "DUB" : "AUDIO"}
              </div>
              <span className="console-text min-w-0 flex-1 truncate text-[12px] text-c-text">
                {job?.name ?? file?.name ?? "output"}
              </span>
            </button>
          )}

          <Sub>Clip</Sub>
          <Stat k="Duration" v={timecode(clipDuration || job?.video_duration || 0)} />
          {file && <Stat k="Size" v={bytes(file.size)} />}
          {file && <Stat k="Type" v={file.type || "unknown"} />}

          <div className="p-2">
            <Tool
              icon={<Trash size={12} />}
              onClick={onReset}
              className="w-full"
              title="Start a new project. This one keeps its clip and outputs."
            >
              Start over
            </Tool>
          </div>

          {outputs.length > 0 && (
            <>
              <Sub>Outputs</Sub>
              {outputs.map((o) => {
                const active = job?.job_id === o.job_id;
                return (
                  <button
                    key={o.job_id}
                    type="button"
                    title={o.filed_at ? `Saved at ${o.filed_at}` : "Not saved to the output folder"}
                    onClick={() => onOpenOutput(o)}
                    className={cx(
                      "flex w-full items-center gap-2 border-b border-c-edge px-2 py-2 text-left transition-colors",
                      active ? "bg-c-accent-dim/45" : "hover:bg-c-hover"
                    )}
                  >
                    <div className={cx(
                      "grid h-[30px] w-[52px] shrink-0 place-items-center rounded-[3px] bg-black text-[8px] font-semibold uppercase tracking-[0.1em]",
                      o.url ? "text-c-good" : o.audio ? "text-c-warn" : "text-c-mute"
                    )}>
                      {o.url ? "video" : o.audio ? "audio" : "text"}
                    </div>
                    <span className="min-w-0 flex-1">
                      <span className="block truncate text-[12px] text-c-text">{o.name}</span>
                      <span className="block truncate text-[11px] text-c-mute">
                        {outputLabel(o.kind)}{o.subtitle_language ? ` · ${o.subtitle_language}` : ""}
                      </span>
                    </span>
                    {active && <Badge tone="accent">open</Badge>}
                  </button>
                );
              })}
            </>
          )}
        </>
      )}

      {fileError && (
        <p role="alert" className="mx-2 mb-2 flex items-start gap-1.5 rounded-[3px] bg-c-bad/10 px-2 py-1.5 text-[11px] leading-snug text-c-bad">
          <Warning size={12} className="mt-px shrink-0" />
          {fileError}
        </p>
      )}
    </>
  );
}
