/* ===========================================================================
   Files — everything the run left on disk.

   The pipeline writes more than a finished video: the dialogue track, the
   Demucs stems, a per-speaker take, the subtitle exports. Until now the only
   way to reach them was to guess a URL, so nobody did, and a dub that sounded
   wrong was debugged in a terminal.

   Every row here comes from `/jobs/{id}/artifacts`, which lists a file only
   when the job recorded it and it is still on disk. Nothing is inferred from a
   filename, and nothing is offered that the server cannot serve.
   =========================================================================== */

import { useState } from "react";
import {
  FilmStrip, Waveform, TextT, DownloadSimple, Play, ArrowClockwise, CaretRight,
  SpeakerHigh, MusicNotes, FileAudio,
} from "@phosphor-icons/react";
import { Tool, Sub, timecode, bytes } from "@/components/console";
import { Badge } from "@/ui/Display";
import { Hint } from "@/ui/Tooltip";
import type { JobArtifact, JobArtifacts } from "@/lib/api";

const ICON: Record<JobArtifact["kind"], React.ReactNode> = {
  video: <FilmStrip size={13} />,
  audio: <Waveform size={13} />,
  text: <TextT size={13} />,
};

const GROUP_ICON: Record<string, React.ReactNode> = {
  Stems: <MusicNotes size={11} />,
  Voice: <SpeakerHigh size={11} />,
};

export function FilesPanel({
  data, loading, error, onRefresh,
}: {
  data: JobArtifacts | null;
  loading: boolean;
  error: string;
  onRefresh: () => void;
}) {
  const [open, setOpen] = useState<string | null>(null);

  if (error) {
    return (
      <div className="px-3 py-6">
        <p role="alert" className="text-[12px] leading-relaxed text-c-bad">{error}</p>
        <Tool className="mt-2" icon={<ArrowClockwise size={12} />} onClick={onRefresh}>
          Try again
        </Tool>
      </div>
    );
  }

  if (!data) {
    return (
      <p className="px-3 py-6 text-[12px] text-c-mute">
        {loading ? "Reading the project folder…" : "Render something and its files appear here."}
      </p>
    );
  }

  if (data.artifacts.length === 0) {
    return (
      <p className="px-3 py-6 text-[12px] text-c-mute">
        This run left no files on disk. A translated-subtitle run keeps only its
        text, which is exported on demand.
      </p>
    );
  }

  const byGroup = new Map<string, JobArtifact[]>();
  for (const a of data.artifacts) {
    byGroup.set(a.group, [...(byGroup.get(a.group) ?? []), a]);
  }

  return (
    <div className="flex min-h-0 flex-1 flex-col">
      <div className="raised flex h-[32px] shrink-0 items-center gap-2 border-b border-c-edge px-2.5">
        <span className="tnum text-[11.5px] text-c-mute">
          {data.artifacts.length} file{data.artifacts.length === 1 ? "" : "s"}
          {data.total_bytes > 0 && <> · {bytes(data.total_bytes)}</>}
        </span>
        <Tool
          className="ml-auto"
          icon={<ArrowClockwise size={12} />}
          onClick={onRefresh}
          disabled={loading}
        >
          {loading ? "Reading…" : "Refresh"}
        </Tool>
      </div>

      <div className="min-h-0 flex-1 overflow-y-auto pb-2" data-testid="files">
        {[...byGroup.entries()].map(([group, items]) => (
          <div key={group}>
            <Sub>
              <span className="inline-flex items-center gap-1.5">
                {GROUP_ICON[group]}
                {group}
              </span>
            </Sub>
            <ul>
              {items.map((a) => {
                const expanded = open === a.key;
                const meta = [
                  a.seconds != null ? timecode(a.seconds).slice(1, 8) : null,
                  a.bytes != null ? bytes(a.bytes) : a.note,
                  a.stage.replace(/_/g, " "),
                ].filter(Boolean).join(" · ");
                return (
                  <li key={a.key} className="border-b border-c-edge">
                    <div className="flex items-center gap-2 px-2.5 py-[7px]">
                      <span className="shrink-0 text-c-mute">{ICON[a.kind]}</span>
                      <span className="min-w-0 flex-1">
                        <span className="block truncate text-[12px] text-c-text">{a.label}</span>
                        <span className="tnum block truncate text-[10.5px] text-c-mute">{meta}</span>
                      </span>

                      {a.kind !== "text" && (
                        <Hint label={expanded ? "Close the player" : "Play it here"}>
                          <Tool
                            active={expanded}
                            icon={expanded ? <CaretRight size={11} /> : <Play size={11} weight="fill" />}
                            onClick={() => setOpen(expanded ? null : a.key)}
                            aria-label={expanded ? `Close ${a.label}` : `Play ${a.label}`}
                          />
                        </Hint>
                      )}
                      <Hint label={a.kind === "text" ? "Download the file" : "Save it to disk"}>
                        <Tool
                          icon={<DownloadSimple size={12} />}
                          onClick={() => window.location.assign(a.download_url)}
                          aria-label={`Download ${a.label}`}
                        />
                      </Hint>
                    </div>

                    {expanded && a.kind === "video" && (
                      <video
                        src={a.url}
                        controls
                        preload="metadata"
                        className="mb-2 w-full max-w-[520px] px-2.5"
                      />
                    )}
                    {expanded && a.kind === "audio" && (
                      <audio
                        src={a.url}
                        controls
                        preload="metadata"
                        className="mb-2 h-[30px] w-full px-2.5"
                        aria-label={a.label}
                      />
                    )}
                  </li>
                );
              })}
            </ul>
          </div>
        ))}
      </div>

      <div className="raised flex h-[28px] shrink-0 items-center gap-2 border-t border-c-edge px-2.5 text-[11px] text-c-mute">
        <FileAudio size={11} />
        Stems and per-speaker takes are what the mix was built from — the fastest
        way to hear why a dub sounds wrong.
        <Badge tone="mute" className="ml-auto">{data.kind ?? "run"}</Badge>
      </div>
    </div>
  );
}
