/* ===========================================================================
   Studio — the editor workspace.

   Laid out the way a non-linear editor is: media pool on the left, viewer and
   the primary action in the middle, inspector on the right, and a dock along
   the bottom holding the timeline, the dialogue list, the speakers and the run
   report. Panels are separated by a 1px gutter and the window never scrolls as
   a page.

   This file owns the state and the requests. Everything visual is a component:
   MediaPool, Viewer, ActionBar, Dock (Timeline / Dialogue / Speakers / Report).
   The inspector stays here because it is this page's form, not a reusable view.

   No endpoint or payload changed in this rewrite. Every control that existed
   still exists; the ones that moved are listed in docs/UI-MODERNIZATION.md.
   =========================================================================== */

import { useCallback, useEffect, useRef, useState } from "react";
import { useNavigate, useSearchParams } from "react-router-dom";
import {
  FilePlus, DownloadSimple, MusicNotes, X, Info, FolderSimple, FilmStrip,
} from "@phosphor-icons/react";
import {
  getLanguages, getHealth, submitVideo, submitVoiceover, cancelJob, getJob,
  getArtifacts, sourceUrl, type JobArtifacts,
  getPhrases, revisePhrase, phraseAudioUrl, rerenderVideo, fitPhrase, clearPhrase,
  downloadUrl, downloadAudioUrl, revealRender, getProjectOutputs, renameProject,
  type ProjectOutput,
  undoPhrase, speakerAudioUrl,
  getReferenceWindows, chooseReference, getSpeakers, getAdvanced,
  EXPORTS, exportUrl, langName,
  type Language, type JobStatus, type Health, type Phrase,
  type ReferenceWindow,
  type SpeakerProfile,
} from "@/lib/api";
import {
  Panel, Tool, Row, Sel, Sub, Stat, Lamp, TitleBar, StatusBar, PageTabs,
  timecode, type StudioPage,
} from "@/components/console";
import { Dialog } from "@/ui/Dialog";
import { Button } from "@/ui/Button";
import { Tabs, TabsList, Tab, TabPanel } from "@/ui/Tabs";
import { Badge } from "@/ui/Display";
import { Hint } from "@/ui/Tooltip";
import { useToast } from "@/ui/Toast";
import { NavRail } from "@/app/shell/NavRail";
import { MediaPool } from "@/features/studio/MediaPool";
import { Viewer } from "@/features/studio/Viewer";
import { ActionBar, type Action } from "@/features/studio/ActionBar";
import { Dock, type DockTab } from "@/features/studio/dock/Dock";
import { FilesPanel } from "@/features/studio/dock/FilesPanel";
import { TimelinePanel } from "@/features/studio/dock/TimelinePanel";
import { DialoguePanel } from "@/features/studio/dock/DialoguePanel";
import { ReportPanel } from "@/features/studio/dock/ReportPanel";
import { Speakers } from "@/components/speakers";
import { Settings } from "@/components/Settings";
import { stagesFor, readProgress, percent, type JobKind } from "@/lib/pipeline";
import { inWindow, pickFolder } from "@/lib/native";
import { useMediaQuery } from "@/lib/useMediaQuery";
import { cx } from "@/lib/cx";
import {
  Panel as RPanel, PanelGroup, PanelResizeHandle,
} from "react-resizable-panels";

const FALLBACK: Language[] = [
  { code: "hi", name: "Hindi", engine: "indicf5" },
  { code: "mr", name: "Marathi", engine: "indicf5" },
  { code: "ta", name: "Tamil", engine: "indicf5" },
  { code: "te", name: "Telugu", engine: "indicf5" },
  { code: "kn", name: "Kannada", engine: "indicf5" },
  { code: "en", name: "English", engine: "xtts" },
];

type View = "idle" | "working" | "done" | "failed" | "cancelled";
type InspTab = "source" | "voice" | "soundtrack" | "output";

/**
 * What a run can produce. Everything but the voice-over is the same pipeline
 * stopped at a different stage, so the cost differences below are real: a
 * subtitle pass is Whisper alone.
 */
const OUTPUTS: { kind: JobKind; label: string; runs: string }[] = [
  { kind: "dub", label: "Dub video",
    runs: "Transcribe, translate, clone the voice, re-sync the lips" },
  { kind: "audio", label: "Dub audio only",
    runs: "The same, without lip sync — for a speaker off camera" },
  { kind: "subtitled", label: "Subtitled video",
    runs: "Your video back with translated subtitles on it, timed to the "
          + "dialogue. No voice cloning" },
  { kind: "voiceover", label: "Voice-over",
    runs: "Speak your own script in the cloned voice" },
];

/**
 * Labels for every kind the engine can report, including the two subtitle
 * kinds that are no longer offered as standalone runs. A project made before
 * they were folded into the dub still opens and still needs a name in the
 * media pool.
 */
const OUTPUT_LABELS: Record<JobKind, string> = {
  dub: "Dub video",
  audio: "Dub audio only",
  subtitled: "Subtitled video",
  subtitles_translated: "Translated subtitles",
  subtitles: "Subtitles, source language",
  voiceover: "Voice-over",
};

const labelOf = (kind: JobKind) => OUTPUT_LABELS[kind] ?? kind;

/**
 * The models a chosen output will actually run.
 *
 * This used to be a fixed four-row list, so choosing "translated subtitles"
 * still claimed a voice was cloned from the reference clip. A pipeline summary
 * that names stages the run never executes is worse than none.
 */
function pipelineRows(kind: JobKind, voiceEngine: string): { k: string; v: string }[] {
  const transcribe = { k: "Transcribe", v: "faster-whisper" };
  const translate = { k: "Translate", v: "NLLB-200" };
  const clone = { k: "Clone", v: voiceEngine };
  const lip = { k: "Lip sync", v: "Wav2Lip" };
  switch (kind) {
    case "dub": return [transcribe, translate, clone, lip];
    case "audio": return [transcribe, translate, clone];
    case "subtitled": return [transcribe, translate, { k: "Captions", v: "ffmpeg" }];
    case "subtitles_translated": return [transcribe, translate];
    case "subtitles": return [transcribe];
    case "voiceover": return [clone];
  }
}

const PIPELINE_NOTE: Record<JobKind, string> = {
  dub: "All four run on this machine. Synthesis is the slow stage, at roughly seven times realtime; the whole render lands near ten.",
  audio: "Three run on this machine. No lip sync, so this is the faster dub — for a speaker off camera.",
  subtitled: "Captions are drawn on the picture. No voice is cloned and nothing is spoken.",
  subtitles_translated: "Whisper transcribes, NLLB translates, and the subtitle file is the output. No voice is cloned.",
  subtitles: "Whisper alone. The reference clip is not read at all.",
  voiceover: "Only the voice is synthesized. Your clip is read for its voice, never for its words.",
};

type CompactTab = "media" | "inspector" | "panels";

const COMPACT_TABS: { key: CompactTab; label: string }[] = [
  { key: "media", label: "Media" },
  { key: "inspector", label: "Inspector" },
  { key: "panels", label: "Panels" },
];

const GUTTER_V = "h-px shrink-0 bg-c-edge transition-colors hover:bg-c-accent/70 data-[resize-handle-state=drag]:bg-c-accent";
const GUTTER_H = "w-px shrink-0 bg-c-edge transition-colors hover:bg-c-accent/70 data-[resize-handle-state=drag]:bg-c-accent";

export default function Studio() {
  const [langs, setLangs] = useState<Language[] | null>(null);
  const [health, setHealth] = useState<Health | null>(null);
  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState("");
  const [fileError, setFileError] = useState("");
  const [source, setSource] = useState("auto");
  const [target, setTarget] = useState("hi");
  const [view, setView] = useState<View>("idle");
  const [job, setJob] = useState<JobStatus | null>(null);
  const [error, setError] = useState("");
  const [dragging, setDragging] = useState(false);
  // Two jobs share this workspace: dub a video, or speak a typed script in the
  // same cloned voice. They differ only in what the inspector asks for.
  const [mode, setMode] = useState<JobKind>("dub");
  const [page, setPage] = useState<StudioPage>("media");
  const [inspTab, setInspTab] = useState<InspTab>("source");
  const [dock, setDock] = useState<DockTab>("timeline");
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [name, setName] = useState("");
  const [subtitleLang, setSubtitleLang] = useState("");
  const [projectId, setProjectId] = useState<string | null>(null);
  const [outputs, setOutputs] = useState<ProjectOutput[]>([]);
  const [naming, setNaming] = useState<{ jobId: string; kind: JobKind } | null>(null);
  const [outputName, setOutputName] = useState("");
  const [outputDir, setOutputDir] = useState("");
  const [clip, setClip] = useState<{ text: string; seed: number | null } | null>(null);
  const [script, setScript] = useState("");
  const [cancelling, setCancelling] = useState(false);
  const jobId = useRef<string>("");
  const toast = useToast();

  const [phrases, setPhrases] = useState<Phrase[] | null>(null);
  const [selected, setSelected] = useState<number | null>(null);
  const [phraseBusy, setPhraseBusy] = useState(false);
  const [phraseNote, setPhraseNote] = useState("");
  const [windows, setWindows] = useState<ReferenceWindow[] | null>(null);
  const [speakers, setSpeakers] = useState<SpeakerProfile[] | null>(null);
  const [stale, setStale] = useState(false);
  /** Edits the server can still undo. Zero disables the button rather than
      letting it fail with a 409. */
  const [canUndo, setCanUndo] = useState(0);
  const [files, setFiles] = useState<JobArtifacts | null>(null);
  const [filesLoading, setFilesLoading] = useState(false);
  const [filesError, setFilesError] = useState("");
  const phrasePlayer = useRef<HTMLAudioElement | null>(null);

  const [trimIn, setTrimIn] = useState<number | null>(null);
  const [trimOut, setTrimOut] = useState<number | null>(null);
  const [music, setMusic] = useState<File | null>(null);
  const [musicGain, setMusicGain] = useState(-18);
  const [bgLevel, setBgLevel] = useState(-26);
  const [duck, setDuck] = useState(false);
  const [bgTouched, setBgTouched] = useState(false);
  const [duckTouched, setDuckTouched] = useState(false);

  const [opened, setOpened] = useState<{ name: string } | null>(null);
  const [params] = useSearchParams();
  const navigate = useNavigate();
  /** Direct /studio has no project yet. The gate below asks for one before
      the workspace can be used, so a dub never starts without a home. */
  const [projectReady, setProjectReady] = useState(false);
  const creatingProject = useRef(false);

  const [tab, setTab] = useState<"source" | "dub">("source");
  const [current, setCurrent] = useState(0);
  const [duration, setDuration] = useState(0);
  const [clipDuration, setClipDuration] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [elapsed, setElapsed] = useState(0);

  const video = useRef<HTMLMediaElement | null>(null);
  const poll = useRef<number | null>(null);
  const clock = useRef<number | null>(null);

  const compact = useMediaQuery("(max-width: 1180px)");
  /* Which of the three stacked regions a narrow window is showing. */
  const [compactTab, setCompactTab] = useState<CompactTab>("media");

  // Named on the way in from Projects, before there is anything to render.
  useEffect(() => {
    const given = params.get("name");
    if (given) setName(given);
  }, [params]);

  /* --- lifecycle ---------------------------------------------------------- */

  useEffect(() => {
    getLanguages().then((l) => setLangs(l.length ? l : FALLBACK)).catch(() => setLangs(FALLBACK));
    getHealth().then(setHealth).catch(() => setHealth(null));
  }, []);

  // The background controls start from the engine's own defaults. The
  // soundtrack itself is preserved automatically; these only tune its level.
  useEffect(() => {
    const truthy = (v: unknown) => v === true || v === "true" || v === 1 || v === "1";
    getAdvanced()
      .then((a) => {
        const level = a.tunables?.BACKGROUND_LUFS;
        if (level && level.value !== undefined) setBgLevel(Number(level.value));
        const ducking = a.tunables?.BACKGROUND_DUCK;
        if (ducking) setDuck(truthy(ducking.value));
      })
      .catch(() => { /* engine not up yet; the defaults above are fine */ });
  }, []);

  // Reopen a saved project. Its audio, phrase cache and rendered video are
  // already on disk; only the index had to be restored.
  useEffect(() => {
    const id = params.get("job");
    if (!id) return;
    let live = true;
    (async () => {
      try {
        const s = await getJob(id);
        if (!live) return;
        jobId.current = id;
        setJob(s);
        setMode(s.kind ?? "dub");
        if (s.target_language) setTarget(s.target_language);
        setSubtitleLang(
          s.subtitle_language && s.subtitle_language !== s.target_language
            ? s.subtitle_language : "");
        setOpened({ name: s.job_id });
        setStale(Boolean(s.video_stale));
        setBgTouched(false); setDuckTouched(false);
        void loadFiles(id);
        const running = s.status === "processing" || s.status === "queued";
        if (s.status === "failed") {
          setError(s.error ?? "The run failed without reporting a reason.");
        }
        setView(running ? "working"
          : s.status === "done" ? "done"
            : s.status === "failed" ? "failed" : "idle");
        setTab(s.url || s.dub_audio ? "dub" : "source");
        if (s.status === "done") {
          setPage("deliver"); setInspTab("output"); setDock("report");
          setCompactTab("panels");
        }
        const pid = s.project_id ?? id;
        setProjectId(pid);
        getProjectOutputs(pid).then((r) => live && setOutputs(r.outputs)).catch(() => {});
        if (running) {
          setElapsed(0);
          clock.current = window.setInterval(() => setElapsed((n) => n + 1), 1000);
          watch(id);
        }
        if (s.editable) {
          getPhrases(id).then((t) => live && setPhrases(t.segments)).catch(() => {});
          getReferenceWindows(id).then((r) => live && setWindows(r.candidates)).catch(() => {});
          getSpeakers(id).then((r) => live && setSpeakers(r.speakers)).catch(() => {});
        }
      } catch (err) {
        if (live) { setError((err as Error).message); setView("failed"); }
      }
    })();
    return () => { live = false; };
  }, [params]);

  useEffect(() => () => {
    if (poll.current) clearInterval(poll.current);
    if (clock.current) clearInterval(clock.current);
  }, []);

  // Phrase keyboard shortcuts work anywhere on the timeline.
  useEffect(() => {
    function onKey(e: KeyboardEvent) {
      const el = e.target as HTMLElement | null;
      if (el && (el.tagName === "INPUT" || el.tagName === "TEXTAREA" || el.isContentEditable)) {
        return;
      }
      if (!phrases?.length || view === "working") return;
      const meta = e.metaKey || e.ctrlKey;

      if (meta && e.key.toLowerCase() === "z") { e.preventDefault(); undoEdit(); return; }
      if (selected == null) return;
      if (meta && e.key.toLowerCase() === "c") { e.preventDefault(); copyPhrase(selected); return; }
      if (meta && e.key.toLowerCase() === "x") { e.preventDefault(); cutPhrase(selected); return; }
      if (meta && e.key.toLowerCase() === "v") { e.preventDefault(); pastePhrase(selected); return; }
      if (e.key === "Delete" || e.key === "Backspace") { e.preventDefault(); cutPhrase(selected); }
    }
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  });

  useEffect(() => {
    if (page === "edit" && !phrases?.length) setPage("media");
    if (page === "deliver" && !file && !opened) setPage("media");
  }, [page, phrases, file, opened]);

  // Object URLs leak one blob per pick unless the previous one is revoked.
  useEffect(() => () => { if (preview) URL.revokeObjectURL(preview); }, [preview]);

  /* --- transport ---------------------------------------------------------- */

  const seek = useCallback((s: number) => {
    const v = video.current;
    if (!v) return;
    v.currentTime = s;
    setCurrent(s);
  }, []);

  const toggle = useCallback(() => {
    const v = video.current;
    if (!v || !v.src) return;
    if (v.paused) void v.play(); else v.pause();
  }, []);

  const stop = useCallback(() => {
    const v = video.current;
    if (!v) return;
    v.pause();
    v.currentTime = 0;
    setCurrent(0);
  }, []);

  // Space toggles playback, as it does in every editor — but not while the
  // caret is in a control, where space means "activate".
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const el = e.target as HTMLElement | null;
      if (el && /^(INPUT|SELECT|TEXTAREA|BUTTON)$/.test(el.tagName)) return;
      if (e.code === "Space") { e.preventDefault(); toggle(); }
      if (e.code === "Home") { e.preventDefault(); seek(0); }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [toggle, seek]);

  /* --- media -------------------------------------------------------------- */

  const pick = useCallback((f: File | null) => {
    setFileError("");
    if (!f) return;
    if (f.size > 200 * 1024 * 1024) {
      setFileError(`${(f.size / 1048576).toFixed(0)} MB exceeds the 200 MB limit.`);
      return;
    }
    setFile(f);
    setTab("source");
    setPreview((old) => { if (old) URL.revokeObjectURL(old); return URL.createObjectURL(f); });
  }, []);

  function reset() {
    if (poll.current) clearInterval(poll.current);
    if (clock.current) clearInterval(clock.current);
    setView("idle"); setJob(null); setError(""); setElapsed(0);
    setFile(null); setTab("source"); setCancelling(false); setClipDuration(0);
    setPhrases(null); setSelected(null); setWindows(null); setStale(false);
    setCanUndo(0); setFiles(null); setFilesError("");
    setOpened(null);
    setTrimIn(null); setTrimOut(null); setMusic(null); setPhraseNote("");
    setBgTouched(false); setDuckTouched(false);
    setPage("media"); setInspTab("source"); setDock("timeline");
    setName("");
    setScript(""); setSubtitleLang(""); setOutputName(""); setOutputDir("");
    setProjectId(null); setOutputs([]); setNaming(null);
    setPreview((old) => { if (old) URL.revokeObjectURL(old); return ""; });
  }

  async function stopRun() {
    if (!jobId.current) return;
    setCancelling(true);
    try {
      await cancelJob(jobId.current);
    } catch (err) {
      setError((err as Error).message);
    }
  }

  /** Follow a running job to its conclusion. Shared by render, re-clone and
      re-render, which all produce the same kind of job. */
  function watch(job_id: string) {
    if (poll.current) clearInterval(poll.current);
    poll.current = window.setInterval(async () => {
      try {
        const s = await getJob(job_id);
        setJob(s);
        if (s.status === "done") {
          clearInterval(poll.current!);
          clearInterval(clock.current!);
          setView("done");
          setTab(s.url || s.dub_audio ? "dub" : "source");
          setPage("deliver"); setInspTab("output"); setDock("report");
          const pid = s.project_id ?? job_id;
          setProjectId(pid);
          getProjectOutputs(pid).then((r) => setOutputs(r.outputs)).catch(() => {});
          setOutputName(s.name || "");
          setNaming({ jobId: job_id, kind: (s.kind ?? "dub") as JobKind });
          setStale(Boolean(s.video_stale));
          void loadFiles(job_id);
          if (s.editable) {
            getPhrases(job_id)
              .then((t) => { setPhrases(t.segments); setCanUndo(t.can_undo ?? 0); })
              .catch(() => setPhrases(null));
            getReferenceWindows(job_id).then((r) => setWindows(r.candidates)).catch(() => setWindows(null));
            getSpeakers(job_id).then((r) => setSpeakers(r.speakers)).catch(() => setSpeakers(null));
          }
          getHealth().then(setHealth).catch(() => {});
          toast.show({ tone: "good", title: `${labelOf((s.kind ?? "dub") as JobKind)} finished` });
        }
        if (s.status === "failed") {
          clearInterval(poll.current!);
          clearInterval(clock.current!);
          const why = s.error ?? "The run failed without reporting a reason.";
          setError(why);
          setView("failed");
          toast.show({ tone: "bad", title: "Render failed", body: why });
        }
        if (s.status === "cancelled") {
          clearInterval(poll.current!);
          clearInterval(clock.current!);
          setView("cancelled");
          setCancelling(false);
          toast.show({ title: "Render stopped" });
        }
      } catch (err) {
        clearInterval(poll.current!);
        clearInterval(clock.current!);
        setError((err as Error).message);
        setView("failed");
      }
    }, 1600);
  }

  function selectPhrase(index: number) {
    const phrase = phrases?.find((ph) => ph.index === index);
    if (!phrase) return;
    setSelected(index);
    setPhraseNote("");
    seek(phrase.start);
  }

  function playPhrase(index: number) {
    if (!jobId.current) return;
    phrasePlayer.current?.pause();
    const audio = new Audio(phraseAudioUrl(jobId.current, index));
    phrasePlayer.current = audio;
    void audio.play().catch(() => setPhraseNote("That phrase has no audio yet."));
  }

  async function openOutput(o: ProjectOutput) {
    if (job?.job_id === o.job_id) return;
    try {
      const s = await getJob(o.job_id);
      jobId.current = o.job_id;
      setJob(s);
      setMode(s.kind ?? "dub");
      if (s.target_language) setTarget(s.target_language);
      setSubtitleLang(
        s.subtitle_language && s.subtitle_language !== s.target_language
          ? s.subtitle_language : "");
      setError(s.status === "failed" ? (s.error ?? "The run failed without reporting a reason.") : "");
      setView(s.status === "failed" ? "failed" : "done");
      setStale(Boolean(s.video_stale));
      setTab(s.url || s.dub_audio ? "dub" : "source");
      setSelected(null);
      setPhraseNote("");
      setOutputName(s.name ?? "");
      setBgTouched(false); setDuckTouched(false);
      setPhrases(null); setCanUndo(0); setWindows(null); setSpeakers(null);
      setPage("deliver"); setInspTab("output"); setDock("report");
      void loadFiles(o.job_id);
      if (s.editable) {
        getPhrases(o.job_id)
          .then((t) => { setPhrases(t.segments); setCanUndo(t.can_undo ?? 0); })
          .catch(() => setPhrases(null));
        getReferenceWindows(o.job_id)
          .then((r) => setWindows(r.candidates))
          .catch(() => setWindows(null));
        getSpeakers(o.job_id)
          .then((r) => setSpeakers(r.speakers))
          .catch(() => setSpeakers(null));
      } else {
        setPhrases(null);
        setCanUndo(0);
        setWindows(null);
        setSpeakers(null);
      }
    } catch (err) {
      setError((err as Error).message);
    }
  }

  async function nameOutput() {
    if (!naming) return;
    const id = naming.jobId;
    const nm = outputName.trim();
    const dir = outputDir.trim();
    try {
      if (nm || dir) {
        const r = await renameProject(id, nm || (job?.name ?? "output"), dir || undefined);
        setJob((j) => (j && j.job_id === id
          ? { ...j, name: r.name, filed_at: r.filed_at ?? j.filed_at } : j));
        if (projectId) {
          getProjectOutputs(projectId).then((x) => setOutputs(x.outputs)).catch(() => {});
        }
        toast.show({ tone: "good", title: "Saved", body: r.filed_at ?? undefined });
      }
    } catch (err) {
      setError((err as Error).message);
      toast.show({ tone: "bad", title: "Could not save", body: (err as Error).message });
    } finally {
      setNaming(null);
    }
  }

  async function refreshPhrases() {
    if (!jobId.current) return;
    try {
      const t = await getPhrases(jobId.current);
      setPhrases(t.segments);
      setCanUndo(t.can_undo ?? 0);
    } catch { /* the timeline is still usable without the refresh */ }
  }

  /** The file list for a job. Read-only, and cheap: it stats what the job
      recorded rather than walking a folder. */
  async function loadFiles(id: string) {
    if (!id) { setFiles(null); return; }
    setFilesLoading(true);
    setFilesError("");
    try {
      setFiles(await getArtifacts(id));
    } catch (err) {
      setFilesError((err as Error).message);
    } finally {
      setFilesLoading(false);
    }
  }

  async function undoEdit() {
    if (!jobId.current) return;
    setPhraseBusy(true);
    setPhraseNote("");
    try {
      const result = await undoPhrase(jobId.current);
      await refreshPhrases();
      setSelected(result.index);
      setStale(true);
      setPhraseNote(result.audio_restored
        ? "Undone — the previous take is back."
        : "Undone.");
      setJob((j) => (j ? { ...j, dub_audio: `${j.dub_audio}?v=${Date.now()}` } : j));
    } catch (err) {
      setPhraseNote((err as Error).message);
    } finally {
      setPhraseBusy(false);
    }
  }

  function copyPhrase(index: number) {
    const phrase = phrases?.find((ph) => ph.index === index);
    if (!phrase) return;
    setClip({ text: phrase.text, seed: phrase.seed ?? null });
    setPhraseNote(`Copied “${phrase.text.slice(0, 40)}”.`);
  }

  async function cutPhrase(index: number) {
    const phrase = phrases?.find((ph) => ph.index === index);
    if (!phrase || !jobId.current || phrase.cleared) return;
    setClip({ text: phrase.text, seed: phrase.seed ?? null });
    setPhraseBusy(true);
    setPhraseNote("");
    try {
      await clearPhrase(jobId.current, phrase.index);
      await refreshPhrases();
      setStale(true);
      setPhraseNote(`Cut. The slot holds ${phrase.duration.toFixed(2)}s of silence.`);
      setJob((j) => (j ? { ...j, dub_audio: `${j.dub_audio}?v=${Date.now()}` } : j));
    } catch (err) {
      setPhraseNote((err as Error).message);
    } finally {
      setPhraseBusy(false);
    }
  }

  async function pastePhrase(index: number) {
    if (!clip) return;
    await applyPhrase(index, { text: clip.text, ...(clip.seed != null ? { seed: clip.seed } : {}) });
  }

  async function applyPhrase(index: number, body: { text?: string; seed?: number }) {
    if (!jobId.current) return;
    setPhraseBusy(true);
    setPhraseNote("");
    try {
      const result = await revisePhrase(jobId.current, index, body);
      setPhrases((list) =>
        list?.map((ph) =>
          ph.index === result.index
            ? { ...ph, text: result.text, seed: result.seed ?? null }
            : ph
        ) ?? null
      );
      setStale(true);
      setPhraseNote(
        result.overruns
          ? `Spoken in ${result.spoken_seconds.toFixed(2)}s, which fills the ${result.slot_seconds.toFixed(2)}s slot. It was shortened to fit.`
          : `Spoken in ${result.spoken_seconds.toFixed(2)}s of a ${result.slot_seconds.toFixed(2)}s slot.`
      );
      setJob((j) => (j ? { ...j, dub_audio: `${j.dub_audio}?v=${Date.now()}` } : j));
      refreshPhrases();
    } catch (err) {
      setPhraseNote((err as Error).message);
    } finally {
      setPhraseBusy(false);
    }
  }

  async function fitToSlot(index: number) {
    if (!jobId.current) return;
    setPhraseBusy(true);
    setPhraseNote("");
    try {
      const r = await fitPhrase(jobId.current, index);
      if (!r.changed) {
        setPhraseNote(r.detail ?? "Nothing to shorten.");
        return;
      }
      setPhrases((list) =>
        list?.map((ph) => (ph.index === r.index ? { ...ph, text: r.text } : ph)) ?? null
      );
      setStale(true);
      await refreshPhrases();
      setPhraseNote(
        `${r.was_seconds?.toFixed(2)}s to ${r.spoken_seconds.toFixed(2)}s in a ` +
        `${r.slot_seconds.toFixed(2)}s slot, over ${r.attempts.length - 1} rewrite` +
        `${r.attempts.length === 2 ? "" : "s"}.` +
        (r.fits ? "" : " Still long; edit it by hand or run it again.") +
        (r.check?.length ? ` Check it still says: ${r.check.join(", ")}.` : "")
      );
      setJob((j) => (j ? { ...j, dub_audio: `${j.dub_audio}?v=${Date.now()}` } : j));
    } catch (err) {
      setPhraseNote((err as Error).message);
    } finally {
      setPhraseBusy(false);
    }
  }

  async function applyReference(w: ReferenceWindow) {
    if (!jobId.current) return;
    setView("working");
    setElapsed(0);
    setPhraseNote("");
    clock.current = window.setInterval(() => setElapsed((n) => n + 1), 1000);
    try {
      await chooseReference(jobId.current, w.start, w.duration);
      watch(jobId.current);
    } catch (err) {
      if (clock.current) clearInterval(clock.current);
      setError((err as Error).message);
      setView("failed");
    }
  }

  async function rerender() {
    if (!jobId.current) return;
    setView("working");
    setElapsed(0);
    clock.current = window.setInterval(() => setElapsed((n) => n + 1), 1000);
    try {
      await rerenderVideo(jobId.current);
      watch(jobId.current);
    } catch (err) {
      if (clock.current) clearInterval(clock.current);
      setError((err as Error).message);
      setView("failed");
    }
  }

  async function render() {
    if (!file && !fromProject) { setFileError("Import a clip first."); return; }
    if (mode === "voiceover" && !file) {
      setFileError("Import a clip whose voice to copy.");
      return;
    }
    if (mode === "voiceover" && !script.trim()) {
      setFileError("Write a script for the voice to read.");
      return;
    }
    setView("working"); setJob(null); setError(""); setElapsed(0);
    setCancelling(false);

    clock.current = window.setInterval(() => setElapsed((n) => n + 1), 1000);

    try {
      const { job_id } = mode === "voiceover"
        ? await submitVoiceover(file as File, script, target, name || undefined,
                                projectId ?? undefined)
        : await submitVideo(file, source, target, {
            trimStart: trimIn,
            trimEnd: trimOut,
            music,
            musicGain,
            // The engine preserves a soundtrack by default. These only tune
            // that preserved bed; they are not an on/off switch.
            backgroundLevel: mode === "dub" || mode === "audio" ? bgLevel : undefined,
            duckBackground: mode === "dub" || mode === "audio" ? duck : undefined,
            kind: mode,
            name: name || undefined,
            subtitleLanguage: mode === "subtitled" && subtitleLang
              ? subtitleLang : undefined,
            projectId: projectId ?? undefined,
          });
      jobId.current = job_id;
      watch(job_id);
    } catch (err) {
      if (clock.current) clearInterval(clock.current);
      setError((err as Error).message);
      setView("failed");
      toast.show({ tone: "bad", title: "Could not start the render", body: (err as Error).message });
    }
  }

  /* --- derived ------------------------------------------------------------ */

  const kind: JobKind = job?.kind ?? mode;
  const projectName =
    job?.name || name || opened?.name || file?.name || "Untitled project";

  const rendered = view === "done" && !!job;
  const wantsOther = rendered && job?.kind !== undefined && (
    mode !== job.kind
    || (job.target_language != null && mode !== "subtitles"
        && target !== job.target_language)
    || (mode === "subtitled"
        && (subtitleLang || target) !== (job.subtitle_language ?? job.target_language)));
  /* A setting that moved after the render makes the picture out of date just
     as surely as an edited phrase does. Only settings the user actually
     touched count: the sound defaults come from the engine and are not known
     here, so an untouched control is not a difference. And only a spoken
     output has a soundtrack to compare — a subtitle run carries no background
     or music decision, so those toggles cannot make it stale. */
  const speaks = mode === "dub" || mode === "audio";
  const settingsDiffer = Boolean(rendered && speaks && job?.render && (
    (!!music && !job.render.music)
    || (music != null && job.render.music_gain != null
        && Math.abs(musicGain - job.render.music_gain) > 0.5)
    || (bgTouched && job.render.background_lufs != null
        && Math.abs(bgLevel - job.render.background_lufs) > 0.5)
    || (duckTouched && job.render.background_duck != null
        && duck !== job.render.background_duck)
  ));
  const fromProject = !file && !!projectId && !!job?.has_input && mode !== "voiceover";
  const hasProjectContext = Boolean(
    params.get("job") || params.get("name") || params.get("new")
    || projectId || projectReady
  );
  const outputLabel = labelOf(mode).toLowerCase();
  const action: Action =
    !rendered ? "render"
      : wantsOther || settingsDiffer ? "switch"
        : stale ? "rerender"
          : "current";
  const staleNote = settingsDiffer
    ? "Settings changed since this render"
    : stale ? "Audio changed — picture is out of date" : null;
  const stages = stagesFor(kind);
  const progress = readProgress(job?.step, view === "done" ? "done" : undefined, kind);
  const stageIndex = progress.index;
  const engine = (langs ?? FALLBACK).find((l) => l.code === target)?.active_engine
    ?? (langs ?? FALLBACK).find((l) => l.code === target)?.engine
    ?? "—";
  const targetUnavailable = (langs ?? FALLBACK).find(
    (l) => l.code === target && l.available === false);
  // The blob is gone after a reload, but the engine still has the clip, so a
  // reopened project can be watched instead of showing an empty viewer.
  const sourceSrc = preview || (job?.has_input ? sourceUrl(job.job_id) : "");
  const src = tab === "dub" ? (job?.url ?? "") : sourceSrc;
  const audioOnlyDub = !job?.url && !!job?.dub_audio && tab === "dub";
  const voiceTrack = audioOnlyDub ? (job?.dub_audio ?? "") : "";
  const badRange = trimIn != null && trimOut != null && trimOut - trimIn < 1;
  const selectedSpeaker =
    speakers?.find((s) => s.label === phrases?.find((p) => p.index === selected)?.speaker && s.reference)
    ?? null;
  const referenceUrl = selectedSpeaker && job
    ? speakerAudioUrl(job.job_id, selectedSpeaker.label)
    : job?.reference_audio;
  const referenceSeconds = selectedSpeaker?.reference?.duration ?? job?.reference_seconds;

  const state: { lamp: "idle" | "run" | "good" | "bad"; text: string } =
    view === "working"
      ? { lamp: "run", text: cancelling ? "Stopping" : stageIndex >= 0 ? stages[stageIndex].label : "Queued" }
      : view === "done" ? { lamp: "good", text: "Render complete" }
      : view === "failed" ? { lamp: "bad", text: "Render failed" }
      : view === "cancelled" ? { lamp: "idle", text: "Stopped" }
      : { lamp: "idle", text: file ? "Ready to render" : "No clip imported" };

  const openImport = () => document.getElementById("clip")?.click();

  /** The studio works inside a project. A direct visit names one before the
      workspace can render anything; Projects → New project already did. */
  function startProject() {
    creatingProject.current = true;
    setProjectReady(true);
    setName(name.trim());
  }

  /* --- inspector ---------------------------------------------------------- */

  const inspector = (
    <Tabs
      value={inspTab}
      onValueChange={(v) => setInspTab(v as InspTab)}
      orientation="vertical"
      className="flex min-h-0 flex-1"
    >
      <TabsList
        label="Inspector sections"
        className="raised flex w-[68px] shrink-0 flex-col border-r border-c-edge"
      >
        {([
          ["source", "Source"],
          ["voice", "Voice"],
          ["soundtrack", "Sound"],
          ["output", "Output"],
        ] as [InspTab, string][]).map(([key, label]) => (
          <Tab
            key={key}
            value={key}
            className={cx(
              "h-[34px] w-full min-w-0 truncate px-2 text-left text-[10px] font-semibold uppercase tracking-[0.08em] text-c-mute transition-colors",
              "hover:bg-c-hover hover:text-c-text",
              "data-[state=active]:bg-c-accent-dim data-[state=active]:text-c-accent-ink"
            )}
          >
            {label}
          </Tab>
        ))}
      </TabsList>

      <div className="flex min-h-0 min-w-0 flex-1 flex-col">
      {/* ---- Source ---- */}
      <TabPanel value="source" className="min-h-0 flex-1 overflow-y-auto pb-2">
        <Sub>Input</Sub>
        {mode === "dub" ? (
          <Row label="Spoken" hint="Override only when detection gets it wrong">
            <Sel value={source} onChange={(e) => setSource(e.target.value)}>
              <option value="auto">Detect automatically</option>
              {(langs ?? FALLBACK).map((l) => (
                <option key={l.code} value={l.code}>{l.name}</option>
              ))}
            </Sel>
          </Row>
        ) : mode === "voiceover" ? (
          <p className="px-2.5 py-1 text-[11.5px] leading-relaxed text-c-mute">
            The clip in the media pool is only the voice to copy. Its words are
            ignored; the script below is what gets spoken.
          </p>
        ) : (
          <p className="px-2.5 py-1 text-[11.5px] leading-relaxed text-c-mute">
            Spoken language is detected automatically. Nothing is spoken back in
            this output — the transcript is what leaves the studio.
          </p>
        )}

        {mode === "voiceover" && (
          <>
            <Sub>Script</Sub>
            <div className="px-2.5 py-1.5">
              <label htmlFor="script" className="sr-only">Script to speak</label>
              <textarea
                id="script"
                value={script}
                onChange={(e) => setScript(e.target.value)}
                rows={10}
                spellCheck={false}
                placeholder="Type what the voice should say. A blank line becomes a longer pause."
                className="console-text recessed font-indic w-full resize-y rounded-[3px] border border-c-edge p-2 text-[12.5px] leading-relaxed text-c-text placeholder:text-c-mute"
              />
              <p className="tnum mt-1 text-right text-[11px] text-c-mute">
                {script.trim().length} characters
              </p>
            </div>
          </>
        )}

        {mode === "dub" && (
          <>
            <Sub>Source range</Sub>
            <div className="flex items-center gap-1.5 px-2.5 py-1.5">
              <Tool onClick={() => setTrimIn(current)} disabled={!file}>Set in</Tool>
              <Tool onClick={() => setTrimOut(current)} disabled={!file}>Set out</Tool>
              {(trimIn != null || trimOut != null) && (
                <Hint label="Use the whole clip">
                  <Tool
                    onClick={() => { setTrimIn(null); setTrimOut(null); }}
                    aria-label="Clear in and out points"
                    icon={<X size={11} />}
                  />
                </Hint>
              )}
            </div>
            <Stat k="In" v={trimIn != null ? timecode(trimIn) : "start"} />
            <Stat k="Out" v={trimOut != null ? timecode(trimOut) : "end"} />
            {badRange && (
              <p className="px-2.5 py-1 text-[11px] leading-relaxed text-c-bad">
                That range is under a second. Widen it before rendering.
              </p>
            )}
            <p className="px-2.5 pb-2 pt-1 text-[11px] leading-relaxed text-c-mute">
              In and out points are positions in the source clip. Set them from
              the playhead — the ruler is already scrubbable.
            </p>
          </>
        )}
      </TabPanel>

      {/* ---- Voice ---- */}
      <TabPanel value="voice" className="min-h-0 flex-1 overflow-y-auto pb-2">
        <Sub>Output language</Sub>
        <Row label="Language">
          <Sel value={target} onChange={(e) => setTarget(e.target.value)}
               disabled={langs === null || view === "working"}>
            {(langs ?? FALLBACK).map((l) => (
              <option key={l.code} value={l.code}>
                {l.name}{l.available === false ? " — not installed" : ""}
              </option>
            ))}
          </Sel>
        </Row>
        {targetUnavailable && (
          <p role="alert" className="mx-2 mb-2 rounded-[3px] bg-c-bad/10 px-2 py-1.5 text-[11px] leading-snug text-c-bad">
            {langName(target)} cannot be spoken on this machine yet.{" "}
            {targetUnavailable.needs ?? "Install the engine that speaks it, then try again."}
          </p>
        )}
        {mode === "subtitled" && (
          <Row label="Subtitles in"
               hint="Choose the source language to subtitle the clip in the language it is already spoken in — that skips translation">
            <Sel value={subtitleLang || target}
                 onChange={(e) => setSubtitleLang(e.target.value)}
                 disabled={langs === null || view === "working"}>
              {(langs ?? FALLBACK).map((l) => (
                <option key={l.code} value={l.code}>{l.name}</option>
              ))}
            </Sel>
          </Row>
        )}
        {mode !== "subtitled" && mode !== "subtitles" && mode !== "subtitles_translated" && (
          <Stat k="Voice model" v={engine} />
        )}

        {windows && windows.length > 0 && view !== "working" && (
          <>
            <Sub>Reference window</Sub>
            <p className="px-2.5 pb-1 pt-1.5 text-[11px] leading-relaxed text-c-mute">
              The voice is cloned from one window of the original. Pick a
              different one and every phrase is spoken again.
            </p>
            <ul className="space-y-1.5 px-2.5 pb-2">
              {windows.map((w) => (
                <li key={`${w.start}-${w.duration}`}>
                  <div className="recessed rounded-[3px] border border-c-edge p-2">
                    <div className="flex items-baseline gap-2">
                      <span className="tnum text-[11.5px] text-c-text">{timecode(w.start)}</span>
                      <span className="tnum text-[10.5px] text-c-mute">+{w.duration.toFixed(2)}s</span>
                      <span className="tnum ml-auto text-[10.5px] text-c-mute">
                        score {Number(w.score).toFixed(2)}
                      </span>
                    </div>
                    <p className="console-text mt-1 line-clamp-2 text-[11px] leading-relaxed text-c-dim">
                      {w.text}
                    </p>
                    <div className="mt-1.5 flex gap-1.5">
                      <Tool onClick={() => { setTab("source"); seek(w.start); }}>Hear it</Tool>
                      <Tool onClick={() => applyReference(w)} className="flex-1">Clone from this</Tool>
                    </div>
                  </div>
                </li>
              ))}
            </ul>
          </>
        )}

        {(!windows || windows.length === 0) && (
          <p className="flex items-start gap-1.5 px-2.5 pt-3 text-[11px] leading-relaxed text-c-mute">
            <Info size={12} className="mt-px shrink-0" />
            Alternative reference windows appear here once a dub has been
            rendered — they are scored from the clip itself.
          </p>
        )}
      </TabPanel>

      {/* ---- Soundtrack ---- */}
      <TabPanel value="soundtrack" className="min-h-0 flex-1 overflow-y-auto pb-2">
        <Sub>Original soundtrack</Sub>
        <p className="px-2.5 py-1.5 text-[11px] leading-relaxed text-c-mute">
          The clip&rsquo;s own music and sound effects are kept under the new
          dialogue automatically. If it has none, there is nothing to keep — no
          switch is needed.
        </p>
        <Row label="Background">
          <input
            type="range" min={-40} max={-12} step={1}
            value={bgLevel}
            onChange={(e) => { setBgLevel(Number(e.target.value)); setBgTouched(true); }}
            className="w-full accent-[var(--color-c-accent)]"
            aria-label="Preserved background level in LUFS"
          />
        </Row>
        <Stat k="" v={`${bgLevel} LUFS`} />
        <Row label="Duck">
          <label className="flex cursor-pointer items-center gap-2 text-[11.5px] text-c-dim">
            <input
              type="checkbox"
              checked={duck}
              onChange={(e) => { setDuck(e.target.checked); setDuckTouched(true); }}
              aria-label="Duck the background while someone is talking"
              className="accent-[var(--color-c-accent)]"
            />
            {duck ? "On" : "Off"}
          </label>
        </Row>
        <p className="px-2.5 pb-1.5 text-[11px] leading-relaxed text-c-mute">
          {duck
            ? "The music steps back only while someone is speaking. Off by default: ducking hard makes a score sound switched on and off."
            : "The music plays at a steady level throughout."}
        </p>

        <Sub>Music bed</Sub>
        <div className="px-2.5 py-1.5">
          <input
            id="music" type="file" className="sr-only"
            accept="audio/*,.mp3,.wav,.m4a,.aac"
            onChange={(e) => setMusic(e.target.files?.[0] ?? null)}
          />
          <label
            htmlFor="music"
            className="raised flex h-[26px] cursor-pointer items-center gap-1.5 rounded-[3px] border border-c-rule px-2 text-[11.5px] text-c-dim transition-colors hover:bg-c-hover hover:text-c-text"
          >
            <MusicNotes size={11} />
            <span className="min-w-0 flex-1 truncate">{music ? music.name : "Add a bed"}</span>
          </label>
        </div>
        {music && (
          <>
            <Row label="Level">
              <input
                type="range" min={-40} max={-6} step={1}
                value={musicGain}
                onChange={(e) => setMusicGain(Number(e.target.value))}
                className="w-full accent-[var(--color-c-accent)]"
                aria-label="Music level in decibels"
              />
            </Row>
            <Stat k="" v={`${musicGain} dB under the voice`} />
            <div className="px-2.5 pb-1.5">
              <Tool onClick={() => setMusic(null)} className="w-full">Remove bed</Tool>
            </div>
          </>
        )}
        <p className="px-2.5 pt-2 text-[11px] leading-relaxed text-c-mute">
          A bed does not replace a preserved soundtrack — both are kept, with
          the bed underneath.
        </p>
      </TabPanel>

      {/* ---- Output ---- */}
      <TabPanel value="output" className="min-h-0 flex-1 overflow-y-auto pb-2">
        <Sub>What to produce</Sub>
        <div className="grid gap-px bg-c-edge">
          {OUTPUTS.map((o) => (
            <button
              key={o.kind}
              type="button"
              disabled={view === "working"}
              onClick={() => setMode(o.kind)}
              className={cx(
                "px-2.5 py-2 text-left transition-colors disabled:opacity-50",
                mode === o.kind ? "bg-c-accent-dim/50" : "bg-c-panel hover:bg-c-hover"
              )}
            >
              <span className={cx("block text-[12px]", mode === o.kind ? "text-c-accent-ink" : "text-c-text")}>
                {o.label}
              </span>
              <span className="block text-[10.5px] leading-snug text-c-mute">{o.runs}</span>
            </button>
          ))}
        </div>
        <p className="px-2.5 pb-1 pt-1.5 text-[11px] leading-relaxed text-c-mute">
          Source-language and translated subtitle files are written with every
          dub, so they are not separate choices here. Download them under
          Export once a run finishes.
        </p>

        {view === "done" && job && (
          <>
            <Sub>Result</Sub>
            <Stat k="Produced" v={labelOf(kind)} />
            {job.subtitle_mode === "muxed" ? (
              <p className="px-2.5 pb-1 pt-0.5 text-[11px] leading-relaxed text-c-mute">
                Subtitles are a track in the file — turn them on in your player.
                Drawing them onto the picture needs an ffmpeg built with libass;
                this one is not.
              </p>
            ) : job.subtitle_mode === "burned" ? (
              <p className="px-2.5 pb-1 pt-0.5 text-[11px] leading-relaxed text-c-mute">
                Subtitles are drawn onto the picture.
              </p>
            ) : job.url ? (
              <p className="px-2.5 pb-1 pt-0.5 text-[11px] leading-relaxed text-c-mute">
                Playing in the viewer above.
              </p>
            ) : job.dub_audio ? (
              <p className="px-2.5 pb-1 pt-0.5 text-[11px] leading-relaxed text-c-mute">
                Audio only — play it from the viewer above.
              </p>
            ) : (
              <p className="px-2.5 pb-1 pt-0.5 text-[11px] leading-relaxed text-c-mute">
                Text only. Download it below, or read it under Pipeline.
              </p>
            )}

            {job.voice_match && (
              <Stat
                k="Voice match"
                v={`${Math.round(job.voice_match.score * 100)}%`}
                tone={job.voice_match.score >= 0.7 ? "good" : job.voice_match.score >= 0.45 ? "warn" : "bad"}
              />
            )}
            {job.filed_error && (
              <p className="px-2.5 pb-1 pt-0.5 text-[11px] leading-relaxed text-c-warn">
                {job.filed_error} It is still here and still playable.
              </p>
            )}
            {job.filed_at && (
              <Stat
                k="Saved to"
                v={job.filed_at.split("/").slice(-2).join("/") + (stale ? "  (previous take)" : "")}
                tone={stale ? "warn" : "good"}
              />
            )}
            {job.sync && (
              <Stat
                k="A/V drift"
                v={job.sync.delta != null
                  ? `${job.sync.delta > 0 ? "+" : ""}${job.sync.delta.toFixed(2)}s`
                  : job.sync.reason}
                tone={job.sync.ok ? "good" : "warn"}
              />
            )}
            {(job.dialogue_coverage?.uncovered?.length ?? 0) > 0 && (
              <p className="px-2.5 pb-1 pt-0.5 text-[11px] leading-relaxed text-c-warn">
                {job.dialogue_coverage!.uncovered_s.toFixed(1)}s of the original
                speech has no dubbed line over it — the dub is silent where
                someone was talking. Edit those phrases and re-render.
              </p>
            )}

            <Sub>Export</Sub>
            {job.has_transcript ? (
              <div className="grid gap-1 px-2.5 py-1.5">
                {EXPORTS.map((e) => (
                  <a
                    key={e.kind}
                    href={exportUrl(job.job_id, e.kind)}
                    download
                    className="raised flex h-[26px] items-center gap-1.5 rounded-[3px] px-2 text-[11.5px] text-c-dim transition-colors hover:bg-c-hover hover:text-c-text active:translate-y-px"
                  >
                    <DownloadSimple size={11} /> {e.label}
                  </a>
                ))}
              </div>
            ) : (
              <p className="px-2.5 py-1 text-[11px] leading-relaxed text-c-mute">
                This run finished before transcript export existed, so it has no
                stored timings. Re-render to enable it.
              </p>
            )}
          </>
        )}

        <Sub>Pipeline</Sub>
        {pipelineRows(mode, engine).map((r) => (
          <Stat key={r.k} k={r.k} v={r.v} />
        ))}
        <p className="px-2.5 pb-1 pt-1.5 text-[11px] leading-relaxed text-c-mute">
          {PIPELINE_NOTE[mode]}
        </p>

        {job?.reference_text && (
          <>
            <Sub>Reference transcript</Sub>
            <p className="console-text px-2.5 py-1.5 text-[11.5px] leading-relaxed text-c-dim">
              {job.reference_text}
            </p>
          </>
        )}
        {job?.translated_script && (
          <>
            <Sub>Translated script</Sub>
            <p className="console-text font-indic px-2.5 py-1.5 text-[12.5px] leading-relaxed text-c-dim">
              {job.translated_script}
            </p>
          </>
        )}
      </TabPanel>
      </div>
    </Tabs>
  );

  /* --- render ------------------------------------------------------------- */

  const media = (
    <Panel
      title="Media"
      right={
        <Hint label="Import a clip">
          <Tool icon={<FilePlus size={12} />} onClick={openImport} aria-label="Import a clip" />
        </Hint>
      }
    >
      <MediaPool
        file={file}
        preview={preview}
        job={job}
        outputs={outputs}
        clipDuration={clipDuration}
        fileError={fileError}
        dragging={dragging}
        tab={tab}
        onTab={setTab}
        onPick={pick}
        onDragging={setDragging}
        onReset={reset}
        onOpenOutput={openOutput}
        outputLabel={labelOf}
      />
    </Panel>
  );

  const centre = (
    <div className="flex h-full min-h-0 min-w-0 flex-col bg-c-void">
      <Viewer
        tab={tab}
        onTab={setTab}
        src={src}
        voiceTrack={voiceTrack}
        voiceLabel={kind === "voiceover" ? "Voice-over" : "Dub audio"}
        target={target}
        duration={duration}
        current={current}
        playing={playing}
        mediaRef={video}
        hasDub={!!job?.url || !!job?.dub_audio}
        onToggle={toggle}
        onSeek={seek}
        onStop={stop}
        onMeta={(d) => { setDuration(d); if (tab === "source") setClipDuration(d); }}
        onTime={setCurrent}
        onPlay={() => setPlaying(true)}
        onPause={() => setPlaying(false)}
        onEnded={() => setPlaying(false)}
        onImport={openImport}
      />
      <ActionBar
        action={action}
        view={view}
        progress={progress}
        stages={stages}
        stageIndex={stageIndex}
        outputLabel={outputLabel}
        elapsed={elapsed}
        cancelling={cancelling}
        canRender={!!file || fromProject}
        canRestart={!!file || fromProject}
        stale={stale || settingsDiffer}
        staleNote={staleNote}
        jobUrl={job?.url}
        hasAudio={!!job?.dub_audio}
        error={error}
        onRender={render}
        onRerender={rerender}
        onCancel={stopRun}
        onRestart={render}
        onDownload={() => job && window.location.assign(downloadUrl(job.job_id))}
        onDownloadAudio={() => job && window.location.assign(downloadAudioUrl(job.job_id))}
        onImport={openImport}
        onReveal={async () => {
          if (!job) return;
          try { await revealRender(job.job_id); }
          catch (err) { toast.show({ tone: "bad", title: "Could not reveal the file", body: (err as Error).message }); }
        }}
      />
    </div>
  );

  const inspectorPanel = (
    <Panel title="Inspector" bodyClassName="flex flex-col overflow-hidden" scroll={false}>
      {inspector}
    </Panel>
  );

  const dockNode = (
    <Dock
      tab={dock}
      onTab={setDock}
      badges={{
        dialogue: phrases?.length ? (
          <span className="tnum rounded-full bg-c-well px-1.5 text-[10px] text-c-dim">{phrases.length}</span>
        ) : undefined,
        speakers: speakers?.length ? (
          <span className="tnum rounded-full bg-c-well px-1.5 text-[10px] text-c-dim">{speakers.length}</span>
        ) : undefined,
        files: files?.artifacts.length ? (
          <span className="tnum rounded-full bg-c-well px-1.5 text-[10px] text-c-dim">{files.artifacts.length}</span>
        ) : undefined,
      }}
      panels={{
        timeline: (
          <TimelinePanel
            duration={duration || job?.video_duration || 0}
            current={current}
            onSeek={seek}
            sourceName={file?.name ?? projectName}
            referenceUrl={referenceUrl}
            referenceSeconds={referenceSeconds}
            dubUrl={job?.dub_audio}
            segments={job?.segment_count}
            stageIndex={stageIndex}
            stages={stages.map((st) => st.block)}
            finished={view === "done"}
            phrases={phrases ?? undefined}
            selected={selected}
            onSelectPhrase={selectPhrase}
            trimStart={tab === "source" ? trimIn : null}
            trimEnd={tab === "source" ? trimOut : null}
          />
        ),
        dialogue: phrases?.length ? (
          <DialoguePanel
            phrases={phrases}
            speakers={speakers}
            selected={selected}
            busy={phraseBusy}
            note={phraseNote}
            fitEnabled={Boolean(health?.script_intelligence)}
            dirty={stale}
            onSelect={selectPhrase}
            onPlay={playPhrase}
            onRevise={applyPhrase}
            onCut={cutPhrase}
            onUndo={undoEdit}
            canUndo={canUndo}
            onFit={fitToSlot}
            onCopy={copyPhrase}
            onPaste={pastePhrase}
            clip={clip}
          />
        ) : (
          <div className="grid flex-1 place-content-center justify-items-center gap-2 px-6 text-center">
            <FilmStrip size={18} className="text-c-mute" />
            <p className="text-[12.5px] text-c-dim">No phrase timeline yet</p>
            <p className="max-w-[42ch] text-[11.5px] leading-relaxed text-c-mute">
              A dub or a voice-over produces one. Each phrase can then be
              re-spoken on its own, without re-running the pipeline.
            </p>
          </div>
        ),
        speakers: speakers?.length ? (
          <div className="min-h-0 flex-1 overflow-y-auto">
            <Speakers
              jobId={jobId.current ?? ""}
              speakers={speakers}
              onRecloned={() => {
                setStale(true);
                if (jobId.current) {
                  getSpeakers(jobId.current)
                    .then((r) => setSpeakers(r.speakers))
                    .catch(() => undefined);
                }
                watch(jobId.current ?? "");
              }}
              onRenamed={setSpeakers}
            />
          </div>
        ) : (
          <div className="grid flex-1 place-content-center justify-items-center gap-2 px-6 text-center">
            <p className="text-[12.5px] text-c-dim">No speakers detected yet</p>
            <p className="max-w-[44ch] text-[11.5px] leading-relaxed text-c-mute">
              Multi-speaker detection needs the optional pyannote package and a
              Hugging Face token. Without them a video gets one cloned voice.
            </p>
          </div>
        ),
        files: (
          <FilesPanel
            data={files}
            loading={filesLoading}
            error={filesError}
            onRefresh={() => void loadFiles(jobId.current)}
          />
        ),
        report: (
          <ReportPanel
            jobId={jobId.current ?? ""}
            job={job}
            view={view}
            progress={progress}
            stages={stages}
            stageIndex={stageIndex}
          />
        ),
      }}
    />
  );

  return (
    <div className="console flex" data-testid="studio">
      <NavRail active="studio" onSettings={() => setSettingsOpen(true)} />

      <div className="flex min-w-0 flex-1 flex-col">
        <TitleBar
          active="Studio"
          onSettings={() => setSettingsOpen(true)}
          right={
            <span className="hidden max-w-[260px] truncate text-[12px] text-c-dim md:inline-block" title={projectName}>
              {projectName}
            </span>
          }
        >
          <PageTabs
            page={page}
            onPage={(p) => {
              setPage(p);
              if (p === "media") { setInspTab("source"); setDock("timeline"); }
              if (p === "edit") { setInspTab("voice"); setDock("dialogue"); }
              if (p === "deliver") { setInspTab("output"); setDock("report"); }
            }}
            disabled={{
              edit: !phrases?.length
                ? "Render something first — there are no phrases to edit yet"
                : undefined,
              deliver: !file && !opened ? "Import a clip first" : undefined,
            }}
          />
        </TitleBar>

        {compact ? (
          // Stacking all four regions makes a page three screens long with the
          // editor at the bottom. Below 1180px they take turns instead.
          <div className="flex min-h-0 flex-1 flex-col">
            <div className="flex h-[38vh] min-h-[220px] shrink-0 flex-col">{centre}</div>
            <div className="raised flex h-[34px] shrink-0 items-stretch border-y border-c-edge">
              {COMPACT_TABS.map((t) => (
                <button
                  key={t.key}
                  type="button"
                  onClick={() => setCompactTab(t.key)}
                  aria-pressed={compactTab === t.key}
                  data-testid={`compact-${t.key}`}
                  className={cx(
                    "flex flex-1 items-center justify-center gap-1.5 text-[11px] font-semibold uppercase tracking-[0.1em] transition-colors",
                    compactTab === t.key
                      ? "bg-c-accent-dim text-c-accent-ink"
                      : "text-c-mute hover:text-c-text"
                  )}
                >
                  {t.label}
                  {t.key === "panels" && phrases?.length ? (
                    <span className="tnum rounded-full bg-c-well px-1.5 text-[10px] text-c-dim">
                      {phrases.length}
                    </span>
                  ) : null}
                </button>
              ))}
            </div>
            <div className="flex min-h-0 flex-1 flex-col">
              {compactTab === "media" ? media
                : compactTab === "inspector" ? inspectorPanel
                  : dockNode}
            </div>
          </div>
        ) : (
          <PanelGroup direction="vertical" autoSaveId="videotrans.studio.v" className="min-h-0 flex-1">
            <RPanel defaultSize={70} minSize={42}>
              <PanelGroup direction="horizontal" autoSaveId="videotrans.studio.h" className="h-full">
                <RPanel defaultSize={18} minSize={13} maxSize={30}>
                  {media}
                </RPanel>
                <PanelResizeHandle className={GUTTER_H} />
                <RPanel defaultSize={58} minSize={32}>
                  {centre}
                </RPanel>
                <PanelResizeHandle className={GUTTER_H} />
                <RPanel defaultSize={24} minSize={19} maxSize={38}>
                  {inspectorPanel}
                </RPanel>
              </PanelGroup>
            </RPanel>
            <PanelResizeHandle className={GUTTER_V} />
            <RPanel defaultSize={30} minSize={18} maxSize={62}>
              {dockNode}
            </RPanel>
          </PanelGroup>
        )}

        <StatusBar>
          <span className="flex items-center gap-1.5 text-c-dim">
            <Lamp state={state.lamp} pulse={view === "working"} />
            {state.text}
          </span>

          {view === "working" && (
            <span className="tnum">
              {percent(progress.fraction)}% · stage {Math.max(0, stageIndex) + 1} of {stages.length}
            </span>
          )}

          <span className="ml-auto flex items-center gap-3">
            {view !== "idle" && <span className="tnum">elapsed {timecode(elapsed).slice(0, 8)}</span>}
            {health && <span className="tnum">jobs {health.active_jobs}</span>}
            {health && <span className="tnum">{health.projects} saved</span>}
            {stale && <Badge tone="warn">audio newer than picture</Badge>}
          </span>
        </StatusBar>
      </div>

      {settingsOpen && <Settings onClose={() => setSettingsOpen(false)} />}

      {/* Direct /studio has no project yet. Ask for one before the workspace
          can be used, so a render never starts without a project to belong to. */}
      <Dialog
        open={!hasProjectContext}
        onOpenChange={(open) => {
          if (!open && !creatingProject.current) navigate("/");
        }}
        title="Start a project"
        description="The studio edits one project at a time. Name this one, or open an existing project from Projects."
        footer={
          <>
            <Button variant="primary" size="sm" onClick={startProject} data-testid="create-studio-project">
              Create and open
            </Button>
            <Button variant="ghost" size="sm" onClick={() => navigate("/")}>
              Go to projects
            </Button>
            <span className="ml-auto text-[11px] text-c-mute">Blank uses the clip&rsquo;s name</span>
          </>
        }
      >
        <label htmlFor="studio-project-name" className="sr-only">Project name</label>
        <input
          id="studio-project-name"
          autoFocus
          value={name}
          onChange={(e) => setName(e.target.value)}
          onKeyDown={(e) => { if (e.key === "Enter") startProject(); }}
          placeholder="Republic Day address"
          maxLength={120}
          className="h-9 w-full rounded-[3px] border border-c-rule bg-c-input px-2.5 text-[13px] text-c-text outline-none focus:border-c-accent"
        />
      </Dialog>

      {/* Name what just finished, and say where it should live. */}
      <Dialog
        open={!!naming}
        onOpenChange={(open) => !open && setNaming(null)}
        title={naming ? `${labelOf(naming.kind)} finished` : "Output finished"}
        description="Give it a name you will recognise in the media pool and in Finder."
        footer={
          <>
            <Button variant="primary" size="sm" onClick={nameOutput}>Save</Button>
            <Button variant="ghost" size="sm" onClick={() => setNaming(null)}>Keep as is</Button>
          </>
        }
      >
        <label htmlFor="output-name" className="block text-[10.5px] font-semibold uppercase tracking-[0.12em] text-c-mute">
          Name
        </label>
        <input
          id="output-name"
          autoFocus
          value={outputName}
          onChange={(e) => setOutputName(e.target.value)}
          onKeyDown={(e) => { if (e.key === "Enter") nameOutput(); }}
          placeholder={projectName}
          maxLength={120}
          className="mt-1 h-9 w-full rounded-[3px] border border-c-rule bg-c-input px-2.5 text-[13px] text-c-text outline-none focus:border-c-accent"
        />

        <label htmlFor="output-dir" className="mt-3 block text-[10.5px] font-semibold uppercase tracking-[0.12em] text-c-mute">
          Save to
        </label>
        <div className="mt-1 flex gap-1.5">
          <input
            id="output-dir"
            value={outputDir}
            onChange={(e) => setOutputDir(e.target.value)}
            onKeyDown={(e) => { if (e.key === "Enter") nameOutput(); }}
            placeholder={job?.filed_at
              ? job.filed_at.split("/").slice(0, -1).join("/")
              : "Your output folder from setup"}
            className="h-9 min-w-0 flex-1 rounded-[3px] border border-c-rule bg-c-input px-2.5 font-mono text-[11.5px] text-c-text outline-none focus:border-c-accent"
          />
          {inWindow() && (
            <Tool
              className="h-9"
              icon={<FolderSimple size={12} />}
              onClick={async () => {
                const picked = await pickFolder(
                  outputDir || (job?.filed_at
                    ? job.filed_at.split("/").slice(0, -1).join("/")
                    : undefined));
                if (picked) setOutputDir(picked);
              }}
            >
              Browse
            </Tool>
          )}
        </div>
        <p className="mt-1.5 text-[11px] leading-relaxed text-c-mute">
          Leave blank to keep it in your output folder. A folder here copies it
          there as well.
        </p>
      </Dialog>
    </div>
  );
}
