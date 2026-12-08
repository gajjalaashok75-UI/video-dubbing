/* ===========================================================================
   Dialogue — every phrase, at once.

   The old editor showed one phrase at a time inside a 262px inspector, which
   made the script impossible to read and a bad line impossible to find. This
   is the whole timeline as a list: speaker, source line, translated line, how
   the take sits in its slot, and the actions that already exist on the server.

   Nothing here retimes, splits or merges a phrase. The slot boundaries come
   from the pipeline and there is no endpoint to change them, so the geometry
   is read-only and the editing surface is the text and the take.
   =========================================================================== */

import { useMemo, useState } from "react";
import {
  Play, PencilSimple, Shuffle, Scissors, ArrowUUpLeft, ArrowsInLineHorizontal,
  Check, X, Warning, SpeakerHigh, Copy, Clipboard,
} from "@phosphor-icons/react";
import { Tool } from "@/components/console";
import { Badge, Meter, type Tone } from "@/ui/Display";
import { Hint } from "@/ui/Tooltip";
import { fitOf, type Phrase, type SpeakerProfile } from "@/lib/api";
import { cx } from "@/lib/cx";

const FIT_TONE: Record<string, Tone> = {
  fits: "good",
  tight: "warn",
  overruns: "bad",
  silent: "mute",
  unknown: "mute",
};

const FIT_LABEL: Record<string, string> = {
  fits: "fits",
  tight: "tight",
  overruns: "overruns",
  silent: "silent",
  unknown: "—",
};

const SPEAKER_TONE = ["#4f8cf7", "#5cbf92", "#e0aa46", "#a78bfa", "#f08fb0", "#5ec8d8"];

function speakerColour(label?: string) {
  if (!label) return SPEAKER_TONE[0];
  let n = 0;
  for (const ch of label) n = (n + ch.charCodeAt(0)) % 997;
  return SPEAKER_TONE[n % SPEAKER_TONE.length];
}

const clock = (s: number) => {
  const m = Math.floor(s / 60);
  const sec = s % 60;
  return `${m}:${sec.toFixed(1).padStart(4, "0")}`;
};

export function DialoguePanel({
  phrases, speakers, selected, busy, note, fitEnabled, dirty, canUndo,
  onSelect, onPlay, onRevise, onCut, onUndo, onFit, onCopy, onPaste, clip,
}: {
  phrases: Phrase[];
  speakers: SpeakerProfile[] | null;
  selected: number | null;
  busy: boolean;
  note: string;
  fitEnabled: boolean;
  /** The picture is behind the audio: an edit has not been rendered. */
  dirty: boolean;
  /** Edits the server can still undo. The button used to stay enabled after
      the last one and fail with a 409 instead of saying so. */
  canUndo: number;
  onSelect: (index: number) => void;
  onPlay: (index: number) => void;
  onRevise: (index: number, body: { text?: string; seed?: number }) => void;
  onCut: (index: number) => void;
  onUndo: () => void;
  onFit: (index: number) => void;
  onCopy: (index: number) => void;
  onPaste: (index: number) => void;
  /** The phrase lifted by Copy, if any. */
  clip: { text: string; seed: number | null } | null;
}) {
  const [onlyProblems, setOnlyProblems] = useState(false);
  const [editing, setEditing] = useState<number | null>(null);
  const [draft, setDraft] = useState("");

  const flagged = useMemo(
    () => phrases.filter((p) => fitOf(p) === "overruns" || fitOf(p) === "tight").length,
    [phrases]
  );

  const shown = useMemo(() => {
    if (!onlyProblems) return phrases;
    return phrases.filter((p) => fitOf(p) === "overruns" || fitOf(p) === "tight");
  }, [phrases, onlyProblems]);

  const nameOf = (label?: string) =>
    speakers?.find((s) => s.label === label)?.name ?? label ?? "Speaker";

  function begin(index: number, text: string) {
    onSelect(index);
    setEditing(index);
    setDraft(text);
  }

  function save(index: number, text: string, reseed = false) {
    const body: { text?: string; seed?: number } = {};
    if (text.trim() && text !== phrases.find((p) => p.index === index)?.text) body.text = text.trim();
    if (reseed) body.seed = Math.floor(Math.random() * 100000);
    if (!body.text && !reseed) { setEditing(null); return; }
    onRevise(index, body);
    setEditing(null);
  }

  return (
    <div className="flex min-h-0 flex-1 flex-col">
      <div className="raised flex h-[32px] shrink-0 items-center gap-2 border-b border-c-edge px-2.5">
        <span className="tnum text-[11.5px] text-c-mute">
          {phrases.length} phrase{phrases.length === 1 ? "" : "s"}
          {flagged > 0 && <> · <span className="text-c-warn">{flagged} need attention</span></>}
        </span>

        <div className="ml-auto flex items-center gap-1">
          <Tool active={!onlyProblems} onClick={() => setOnlyProblems(false)}>All</Tool>
          <Tool active={onlyProblems} onClick={() => setOnlyProblems(true)} disabled={!flagged}>
            Problems{flagged ? ` (${flagged})` : ""}
          </Tool>
          <Hint label="Copy the words and the delivery (⌘C)">
            <Tool
              icon={<Copy size={12} />}
              onClick={() => selected != null && onCopy(selected)}
              disabled={busy || selected == null}
              aria-label="Copy the selected phrase"
            />
          </Hint>
          <Hint label={clip ? `Paste “${clip.text.slice(0, 28)}” into the selected phrase (⌘V)` : "Nothing copied yet"}>
            <Tool
              icon={<Clipboard size={12} />}
              onClick={() => selected != null && onPaste(selected)}
              disabled={busy || selected == null || !clip}
              aria-label="Paste into the selected phrase"
            />
          </Hint>
          <Hint
            label={canUndo
              ? `Undo the last phrase edit (⌘Z) — ${canUndo} left`
              : "Nothing to undo yet"}
          >
            <Tool
              icon={<ArrowUUpLeft size={12} />}
              onClick={onUndo}
              disabled={busy || canUndo === 0}
              aria-label={canUndo ? `Undo the last phrase edit, ${canUndo} left` : "Nothing to undo"}
            />
          </Hint>
          {canUndo > 0 && (
            <span className="tnum text-[10.5px] text-c-mute" title={`${canUndo} edit(s) can be undone`}>
              {canUndo}
            </span>
          )}
        </div>
      </div>

      <ul className="min-h-0 flex-1 overflow-y-auto" data-testid="dialogue-list">
        {shown.length === 0 && (
          <li className="px-3 py-10 text-center text-[12.5px] text-c-mute">
            {onlyProblems ? "Nothing overruns its slot." : "No phrases yet — render a dub to get a timeline."}
          </li>
        )}

        {shown.map((p) => {
          const fit = fitOf(p);
          const tone = FIT_TONE[fit];
          const ratio = p.spoken && p.duration ? p.spoken / p.duration : 0;
          const isSelected = selected === p.index;
          const isEditing = editing === p.index;
          const colour = speakerColour(p.speaker);

          return (
            <li
              key={p.index}
              data-testid="dialogue-row"
              className={cx(
                "border-b border-c-edge transition-colors",
                isSelected ? "bg-c-accent-dim/25" : "hover:bg-c-hover/40"
              )}
            >
              <div className="flex items-start gap-2 px-2.5 py-2">
                <button
                  type="button"
                  onClick={() => onSelect(p.index)}
                  className="tnum mt-0.5 w-6 shrink-0 text-right text-[11px] text-c-mute hover:text-c-text"
                  aria-label={`Select phrase ${p.index + 1}`}
                >
                  {String(p.index + 1).padStart(2, "0")}
                </button>

                <div className="min-w-0 flex-1">
                  <div className="flex flex-wrap items-center gap-x-2 gap-y-1">
                    <span className="inline-flex items-center gap-1 text-[11px] text-c-dim">
                      <span className="size-1.5 rounded-full" style={{ background: colour }} />
                      {nameOf(p.speaker)}
                    </span>
                    <span className="tnum text-[10.5px] text-c-mute">
                      {clock(p.start)} – {clock(p.start + p.duration)}
                    </span>
                    <Badge tone={tone}>{FIT_LABEL[fit]}</Badge>
                    {p.cleared && <Badge tone="mute">cut</Badge>}
                    {p.spoken != null && !p.cleared && (
                      <span className="tnum text-[10.5px] text-c-mute">
                        {p.spoken.toFixed(2)}s / {p.duration.toFixed(2)}s
                      </span>
                    )}
                  </div>

                  {isEditing ? (
                    <div className="mt-1.5">
                      <label className="sr-only" htmlFor={`phrase-${p.index}`}>Phrase text</label>
                      <textarea
                        id={`phrase-${p.index}`}
                        autoFocus
                        value={draft}
                        onChange={(e) => setDraft(e.target.value)}
                        onKeyDown={(e) => {
                          if (e.key === "Escape") setEditing(null);
                          if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) save(p.index, draft);
                        }}
                        rows={2}
                        spellCheck={false}
                        className="console-text font-indic w-full resize-y rounded-[3px] border border-c-accent/60 bg-c-input px-2 py-1.5 text-[13.5px] leading-relaxed text-c-text outline-none"
                      />
                      <div className="mt-1.5 flex flex-wrap items-center gap-1.5">
                        <Tool primary icon={<Check size={11} />} onClick={() => save(p.index, draft)} disabled={busy}>
                          {busy ? "Speaking…" : "Re-speak"}
                        </Tool>
                        <Tool icon={<Shuffle size={12} />} onClick={() => save(p.index, draft, true)} disabled={busy}>
                          New take
                        </Tool>
                        <Tool icon={<X size={11} />} onClick={() => setEditing(null)}>Cancel</Tool>
                        <span className="ml-auto text-[10.5px] text-c-mute">⌘↵ to re-speak</span>
                      </div>
                    </div>
                  ) : (
                    <>
                      <button
                        type="button"
                        onClick={() => begin(p.index, p.text)}
                        className={cx(
                          "console-text font-indic mt-1 block w-full text-left text-[13.5px] leading-relaxed",
                          p.cleared ? "text-c-mute line-through" : "text-c-text"
                        )}
                        title="Edit this phrase"
                      >
                        {p.text}
                      </button>
                      {p.source_text && (
                        <p className="console-text mt-0.5 line-clamp-2 text-[11.5px] leading-snug text-c-mute">
                          {p.source_text}
                        </p>
                      )}
                    </>
                  )}

                  <div className="mt-1.5 flex flex-wrap items-center gap-2">
                    <Meter
                      value={ratio}
                      tone={tone}
                      className="max-w-[240px] flex-1"
                      label={`Phrase ${p.index + 1} fills ${Math.round(ratio * 100)}% of its slot`}
                    />
                    <span className="tnum text-[10px] text-c-mute">{Math.round(ratio * 100)}%</span>

                    <div className="ml-auto flex items-center gap-1">
                      <Hint label="Play this phrase">
                        <Tool icon={<Play size={12} weight="fill" />} onClick={() => onPlay(p.index)} aria-label="Play this phrase" />
                      </Hint>
                      <Hint label="Edit the words">
                        <Tool icon={<PencilSimple size={12} />} onClick={() => begin(p.index, p.text)} aria-label="Edit the words" />
                      </Hint>
                      <Hint label="Another take of the same words">
                        <Tool
                          icon={<Shuffle size={12} />}
                          onClick={() => onRevise(p.index, { seed: Math.floor(Math.random() * 100000) })}
                          disabled={busy || p.cleared}
                          aria-label="Another take"
                        />
                      </Hint>
                      <Hint label="Cut — silence it and keep the words">
                        <Tool
                          icon={<Scissors size={12} />}
                          onClick={() => onCut(p.index)}
                          disabled={busy || p.cleared}
                          aria-label="Cut this phrase"
                        />
                      </Hint>
                      {fitEnabled && (
                        <Hint label="Rewrite shorter so it fits at a natural pace">
                          <Tool
                            icon={<ArrowsInLineHorizontal size={12} />}
                            onClick={() => onFit(p.index)}
                            disabled={busy}
                            aria-label="Fit to slot"
                          />
                        </Hint>
                      )}
                    </div>
                  </div>
                </div>
              </div>
            </li>
          );
        })}
      </ul>

      <div className="raised flex h-[28px] shrink-0 items-center gap-2 border-t border-c-edge px-2.5 text-[11px]">
        {dirty ? (
          <span className="flex items-center gap-1.5 text-c-warn">
            <Warning size={11} /> Audio changed — re-render the picture from the bar under the viewer
          </span>
        ) : (
          <span className="flex items-center gap-1.5 text-c-mute">
            <SpeakerHigh size={11} /> Select a phrase to seek to it; edit to re-speak just that line
          </span>
        )}
        {note && <span className="console-text ml-auto truncate text-c-dim" title={note}>{note}</span>}
      </div>
    </div>
  );
}
