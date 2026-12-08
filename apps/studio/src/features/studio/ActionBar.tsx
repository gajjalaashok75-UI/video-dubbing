/* ===========================================================================
   The primary action bar.

   Rendering is not one action. Producing a first result, redoing the picture
   after an edit, asking for a different output, and throwing the work away to
   start again are four different things, and the code already knows which one
   applies. This bar is the one place that answer is shown, directly under the
   picture, instead of at the bottom of a scrolling inspector.
   =========================================================================== */

import { useState } from "react";
import {
  Play, Prohibit, ArrowClockwise, DownloadSimple, ArrowSquareOut, FilmStrip,
  FilePlus,
} from "@phosphor-icons/react";
import { Tool, Lamp, timecode } from "@/components/console";
import { Dialog } from "@/ui/Dialog";
import { Button } from "@/ui/Button";
import { percent, type Progress, type Stage } from "@/lib/pipeline";
import { cx } from "@/lib/cx";

export type Action = "render" | "rerender" | "switch" | "current";

export function ActionBar({
  action, view, progress, stages, stageIndex, outputLabel, elapsed, cancelling,
  canRender, canRestart, stale, staleNote, jobUrl, hasAudio, error, onRender, onRerender,
  onCancel, onRestart, onDownload, onDownloadAudio, onReveal, onImport,
}: {
  action: Action;
  view: "idle" | "working" | "done" | "failed" | "cancelled";
  progress: Progress;
  stages: Stage[];
  stageIndex: number;
  outputLabel: string;
  elapsed: number;
  cancelling: boolean;
  canRender: boolean;
  canRestart: boolean;
  stale: boolean;
  /** Why the render no longer matches the workspace, when it does not. */
  staleNote?: string | null;
  jobUrl?: string | null;
  hasAudio?: boolean;
  /** Why the run failed, when it did. */
  error?: string;
  onRender: () => void;
  onRerender: () => void;
  onCancel: () => void;
  onRestart: () => void;
  onDownload: () => void;
  onDownloadAudio: () => void;
  onReveal: () => void;
  /** The primary action when there is nothing to render yet. */
  onImport: () => void;
}) {
  const [confirmRestart, setConfirmRestart] = useState(false);
  const working = view === "working";
  const stage = stageIndex >= 0 ? stages[stageIndex] : null;

  return (
    <div className="raised shrink-0 border-t border-c-edge">
    <div className="flex flex-wrap items-center gap-3 px-2.5 py-2">
      <div className="flex min-w-0 flex-1 items-center gap-2.5">
        <Lamp
          state={working ? "run" : view === "done" ? "good" : view === "failed" ? "bad" : "idle"}
          pulse={working}
        />
        <div className="min-w-0 flex-1">
          <div className="flex items-baseline gap-2">
            <span className="truncate text-[12px] text-c-text">
              {/* A stale render is still finished, but saying "complete" over a
                  picture that no longer matches the audio would be a lie. */}
              {working
                ? cancelling ? "Stopping…" : stage?.label ?? "Queued"
                : view === "failed" ? "Render failed"
                  : view === "cancelled" ? "Stopped"
                    : stale ? (staleNote ?? "Audio changed — picture is out of date")
                      : view === "done" ? "Render complete"
                        : "Ready"}
            </span>
            {working && (
              <span className="tnum shrink-0 text-[11.5px] text-c-accent">{percent(progress.fraction)}%</span>
            )}
            {working && (
              <span className="tnum ml-auto shrink-0 text-[11px] text-c-mute">
                {timecode(elapsed).slice(0, 8)}
              </span>
            )}
          </div>
          <div
            className={cx(
              "mt-1.5 h-[3px] overflow-hidden rounded-[2px] bg-c-well",
              view === "idle" && "invisible"
            )}
          >
            <div
              className={cx(
                "h-full origin-left transition-transform duration-700 ease-out",
                view === "failed" ? "bg-c-bad" : view === "done" ? "bg-c-good" : "bg-c-accent"
              )}
              style={{ width: `${Math.max(0.4, progress.fraction * 100)}%` }}
            />
          </div>
        </div>
      </div>

      <div className="flex min-w-0 flex-wrap items-center gap-1.5">
        {working ? (
          <>
            <span className="tnum mr-1 text-[11px] text-c-mute">
              stage {Math.max(0, stageIndex) + 1} of {stages.length}
            </span>
            <Tool icon={<Prohibit size={12} />} onClick={onCancel} disabled={cancelling} danger>
              {cancelling ? "Stopping" : "Stop render"}
            </Tool>
          </>
        ) : action === "current" ? (
          <Tool primary disabled title="The render matches the current audio. Edit a phrase to make it stale.">
            Up to date
          </Tool>
        ) : action === "rerender" ? (
          <Tool
            primary
            onClick={onRerender}
            icon={<ArrowClockwise size={12} />}
            title="Re-runs lip sync against the edited audio. Minutes, not the whole pipeline."
          >
            Re-render picture
          </Tool>
        ) : !canRender ? (
          // Nothing to render is not a failure state; the useful action is the
          // one that gets a clip in. A disabled Render button explains nothing.
          <Tool primary onClick={onImport} icon={<FilePlus size={12} />} data-testid="render">
            Import a clip
          </Tool>
        ) : (
          <Tool
            primary
            onClick={onRender}
            icon={<Play size={12} weight="fill" />}
            data-testid="render"
          >
            Render {outputLabel}
          </Tool>
        )}

        {!working && view === "done" && jobUrl && (
          <>
            <Tool icon={<DownloadSimple size={12} />} onClick={onDownload}>Download</Tool>
            <Tool icon={<ArrowSquareOut size={12} />} onClick={onReveal} title="Show in the desktop file manager">
              Show
            </Tool>
          </>
        )}
        {!working && view === "done" && !jobUrl && hasAudio && (
          <Tool icon={<DownloadSimple size={12} />} onClick={onDownloadAudio}>Download audio</Tool>
        )}

        {!working && view !== "idle" && action !== "switch" && (
          <Tool
            icon={<FilmStrip size={12} />}
            onClick={() => setConfirmRestart(true)}
            disabled={!canRestart}
            title={canRestart
              ? "Run the whole pipeline again from the source clip"
              : "The source clip is not loaded in this session"}
          >
            From source
          </Tool>
        )}
      </div>
    </div>

      {view === "failed" && error && (
        <p role="alert" className="console-text mx-2.5 mb-2 rounded-[3px] bg-c-bad/10 px-2 py-1.5 text-[11.5px] leading-relaxed text-c-bad">
          {error}
        </p>
      )}

      <Dialog
        open={confirmRestart}
        onOpenChange={setConfirmRestart}
        title="Render from the source again?"
        description="This discards every phrase edit and runs the whole pipeline from the beginning. The current output stays where it is filed."
        footer={
          <>
            <Button
              variant="danger"
              size="sm"
              onClick={() => { setConfirmRestart(false); onRestart(); }}
            >
              Start again
            </Button>
            <Button variant="ghost" size="sm" onClick={() => setConfirmRestart(false)}>
              Keep this
            </Button>
          </>
        }
      />
    </div>
  );
}
