/* ===========================================================================
   Typed client for the FastAPI service.

   Same-origin in production (FastAPI mounts the build at /app), proxied in dev
   by vite.config.ts. Nothing here needs a base URL or a CORS shim.
   =========================================================================== */

import type { JobKind } from "@/lib/pipeline";

export type ProcessingStatus =
  | "uploaded"
  | "processing"
  | "done"
  | "failed"
  | string;

export interface VideoRecord {
  video_id?: string;
  id?: string;
  /** How many outputs this project holds: a dub, a subtitled video, ... */
  outputs?: number;
  user_id?: string;
  title?: string;
  original_language?: string;
  target_language?: string;
  duration?: string;
  processing_status?: ProcessingStatus;
  original_url?: string;
  dubbed_url?: string;
  error_message?: string;
  created_at?: string;
  /** The local project behind this row, when its working files still exist. */
  job_id?: string | null;
  openable?: boolean;
}

export interface Language {
  code: string;
  name: string;
  /** The language's house engine. */
  engine: string;
  /** The engine the current voice-engine setting will actually use. */
  active_engine?: string;
  /** Every engine that can speak this language, house engine first. */
  engines?: string[];
  /** Whether an installed engine can speak this language right now. */
  available?: boolean;
  /** What to install or set to make it available, when it is not. */
  needs?: string;
}

export interface SyncReport {
  ok: boolean;
  video: number | null;
  audio: number | null;
  delta: number | null;
  reason: string;
}

export interface DialogueCoverage {
  source_speech_s: number;
  dubbed_s: number;
  uncovered_s: number;
  uncovered: { start: number; end: number; gap_s: number }[];
}

export interface JobStatus {
  /** What the project is called. Falls back to the source file name. */
  name?: string;
  /** Set when the render finished but could not be copied to the output
      folder — an unmounted drive, a permissions change. */
  filed_error?: string | null;
  /** "burned" onto the picture, or "muxed" as a switchable track. */
  subtitle_mode?: "burned" | "muxed" | null;
  /** Which language was put on the picture. */
  subtitle_language?: string | null;
  /** The project this output belongs to. Several outputs share one. */
  project_id?: string;
  job_id: string;
  status: "queued" | "processing" | "done" | "failed" | "cancelled";
  step: string;
  /** Which pipeline produced this job. */
  kind?: JobKind;
  /** The language this output was asked for. */
  target_language?: string | null;
  original_language?: string | null;
  /** Whether the clip it was made from is still on disk, so another output
      can be rendered from the project without importing it again. */
  has_input?: boolean;
  /** Length of a rendered voice-over, in seconds. */
  voiceover_seconds?: number | null;
  url?: string | null;
  video_id?: string | null;
  translated_script?: string | null;
  original_text?: string | null;
  sync?: SyncReport;
  source_language?: string;
  segment_count?: number;
  /** Transcript of the clip the voice was cloned from. */
  reference_text?: string;
  reference_seconds?: number;
  /** How close the dub sounds to the reference speaker, 0..1, normalised
      between a same-speaker ceiling and a different-speaker floor. */
  voice_match?: { score: number; cosine: number } | null;
  /** Where the original speaks and the dub does not — a dropped clause. The
      track is still the right length, so this is the only signal that a line
      went unspoken. */
  dialogue_coverage?: DialogueCoverage | null;
  /** Whether this run stored the timings that transcript export needs. */
  has_transcript?: boolean;
  /** Whether the phrase timeline was kept, so the script can be revised. */
  editable?: boolean;
  /** The picture is behind the audio until it is re-rendered. */
  video_stale?: boolean;
  /** Length of the clip this project was built from. */
  video_duration?: number | null;
  /** Where the finished render was filed, if the copy succeeded. */
  filed_at?: string | null;
  /** Playback URLs, present once the job finishes. */
  reference_audio?: string;
  dub_audio?: string;
  error?: string;
  /** What the render was made with, so the studio can tell when a setting has
      moved since and the picture no longer matches it. */
  render?: RenderSettings;
}

export interface RenderSettings {
  /** A music bed was mixed in. */
  music: boolean;
  music_gain?: number | null;
  /** The original soundtrack was separated and kept under the dub. */
  background: boolean;
  /** Level the preserved background was mixed at, when the run recorded it. */
  background_lufs?: number | null;
  /** Whether the preserved background ducked under speech. */
  background_duck?: boolean | null;
  /** In and out points the clip was cut to, if it was. */
  trim?: [number | null, number | null] | null;
}

export interface Health {
  status: string;
  /** Finished projects on this machine. There is no remote store. */
  projects: number;
  active_jobs: number;
  /** Whether script rewriting is configured. Off unless a key is set, and the
      only stage that sends text off this machine. */
  script_intelligence?: boolean;
}

export interface FitResult {
  index: number;
  changed: boolean;
  text: string;
  slot_seconds: number;
  spoken_seconds: number;
  was_seconds?: number;
  fits?: boolean;
  attempts: Array<{ text: string; seconds: number; source: string }>;
  /** Words that may have been dropped rather than rephrased. Advisory. */
  check?: string[];
  detail?: string;
}

export class ApiError extends Error {
  // Declared as a field rather than a constructor parameter property: the
  // project builds with `erasableSyntaxOnly`, which bans syntax that emits
  // runtime code from a type position.
  status?: number;

  constructor(message: string, status?: number) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(path, init);
  } catch {
    throw new ApiError(
      "Cannot reach the API. Start it with: ../venv/bin/python -m uvicorn app:app --port 8000"
    );
  }
  if (!res.ok) {
    let detail = `${res.status} ${res.statusText}`;
    try {
      const body = (await res.json()) as { detail?: string };
      if (body?.detail) detail = body.detail;
    } catch {
      /* response had no JSON body */
    }
    throw new ApiError(detail, res.status);
  }
  return res.status === 204 ? (null as T) : ((await res.json()) as T);
}

/* --- identity --------------------------------------------------------------
   The backend previously attributed every job to the literal string
   "user-123", so all visitors shared one library. A per-browser id keeps
   libraries separate. This is scoping, not authentication: the app runs
   locally and there is no login. */
const ID_KEY = "videotrans.uid";
const NAME_KEY = "videotrans.name";

export function userId(): string {
  let id = localStorage.getItem(ID_KEY);
  if (!id) {
    id = crypto.randomUUID?.() ?? String(Date.now());
    localStorage.setItem(ID_KEY, id);
  }
  return id;
}
export const userName = () => localStorage.getItem(NAME_KEY) ?? "";
export const setUserName = (v: string) => localStorage.setItem(NAME_KEY, v);

/* --- endpoints ------------------------------------------------------------ */
export const getHealth = () => request<Health>("/api/health");
export const getLanguages = () => request<Language[]>("/languages");
export const getJob = (id: string) => request<JobStatus>(`/jobs/${id}/status`);

export const listVideos = () =>
  request<VideoRecord[]>(`/videos/?user_id=${encodeURIComponent(userId())}`);

export const removeVideo = (id: string) =>
  request<{ status: string }>(`/videos/${encodeURIComponent(id)}`, {
    method: "DELETE",
  });

export interface RenderOptions {
  /** In and out points on the source, in seconds. */
  trimStart?: number | null;
  trimEnd?: number | null;
  /** A bed laid under the finished dub. */
  music?: File | null;
  musicGain?: number;
  /**
   * Keep the film's own music, sound effects and ambience under the new
   * dialogue, via Demucs. Omit to follow the PRESERVE_BACKGROUND setting.
   * If the user also attached a `music` bed, both are kept: the film's
   * soundtrack stays, and the uploaded bed sits under it.
   */
  preserveBackground?: boolean | null;
  /** Preserved-background level in LUFS. Omitted uses the engine default. */
  backgroundLevel?: number;
  /** Lower the music while someone is speaking. Off by default. */
  duckBackground?: boolean;
  /** What this run should produce. Omitted means a full dub. */
  kind?: JobKind;
  /** What to call the project. Defaults to the file name. */
  name?: string;
  /** For a subtitled video: which language goes on the picture. Defaults to
      the target; the source language skips translation entirely. */
  subtitleLanguage?: string;
  /** Join an existing project instead of founding a new one. */
  projectId?: string;
}

/**
 * Start a render. With no file, `options.projectId` must name a project
 * whose clip is still on disk; the engine renders from that.
 */
export async function submitVideo(
  file: File | null,
  sourceLang: string,
  targetLang: string,
  options: RenderOptions = {}
): Promise<{ job_id: string }> {
  const params = new URLSearchParams({
    original_language: sourceLang,
    target_language: targetLang,
    user_id: userId(),
  });
  if (options.trimStart != null) params.set("trim_start", String(options.trimStart));
  if (options.trimEnd != null) params.set("trim_end", String(options.trimEnd));
  if (options.music) params.set("music_gain", String(options.musicGain ?? -18));
  if (options.preserveBackground != null) {
    params.set("preserve_background", String(options.preserveBackground));
  }
  if (options.backgroundLevel != null) {
    params.set("background_lufs", String(options.backgroundLevel));
  }
  if (options.duckBackground != null) {
    params.set("background_duck", String(options.duckBackground));
  }
  if (options.kind && options.kind !== "dub") params.set("kind", options.kind);
  if (options.name) params.set("name", options.name);
  if (options.subtitleLanguage) {
    params.set("subtitle_language", options.subtitleLanguage);
  }
  if (options.projectId) params.set("project_id", options.projectId);

  const body = new FormData();
  if (file) body.append("file", file);
  if (options.music) body.append("music", options.music);

  return request<{ job_id: string }>(`/process_video/?${params}`, {
    method: "POST",
    body,
  });
}

/* --- revising a finished dub ---------------------------------------------- */

export interface Phrase {
  index: number;
  start: number;
  duration: number;
  text: string;
  source_text: string;
  seed?: number | null;
  /** Silenced by a cut. The words are kept so the cut stays readable. */
  cleared?: boolean;
  /** What the current take actually takes to say, in seconds. */
  spoken?: number | null;
  /**
   * Who speaks this phrase. `SPEAKER_00` on a single-speaker video, which is
   * every run made before diarization existed.
   */
  speaker?: string;
  /** Where this phrase's speaker sits in the job's registry. */
  ref_index?: number | null;
}

/** How a phrase sits in its slot. */
export type Fit = "fits" | "tight" | "overruns" | "silent" | "unknown";

export function fitOf(p: Phrase): Fit {
  if (p.cleared) return "silent";
  if (!p.spoken || !p.duration) return "unknown";
  const ratio = p.spoken / p.duration;
  // Under the slot is fine. A little over is absorbed by the pause that
  // follows. Well over is what makes the pipeline compress, and compression
  // is what reads as robotic.
  if (ratio <= 1.0) return "fits";
  return ratio <= 1.1 ? "tight" : "overruns";
}

export interface PhraseTimeline {
  video_duration: number;
  video_stale: boolean;
  /** How many edits can still be undone. The server keeps twenty. */
  can_undo?: number;
  target_language: string;
  segments: Phrase[];
  /** The voice registry: one entry per detected speaker. */
  speakers?: SpeakerProfile[];
}

/** One detected speaker, and the reference their phrases are spoken in. */
export interface SpeakerProfile {
  /** The stable id. Everything keys on this; an alias never replaces it. */
  label: string;
  /** What a person sees: the alias if they gave one, else the label. */
  name: string;
  alias?: string | null;
  /**
   * `cloned` — a clean same-speaker reference.
   * `short_reference` — usable, but under the preferred length.
   * `generic_fallback` — an explicit generic voice.
   * `unresolved` — no usable reference at all.
   */
  status: "cloned" | "short_reference" | "generic_fallback" | "unresolved";
  /** One sentence naming the problem, or null when the clone is clean. */
  warning?: string | null;
  fallback: boolean;
  total_speech: number;
  segment_count: number;
  /** How many phrases this speaker actually speaks. */
  phrase_count?: number;
  reference: SpeakerReference | null;
  reference_score?: number | null;
}

/** How a speaker's clone turned out, in the words the UI shows. */
export const speakerStatusLabel = (status: SpeakerProfile["status"]) =>
  ({
    cloned: "Cloned",
    short_reference: "Short reference",
    generic_fallback: "Fallback voice",
    unresolved: "Unresolved",
  }[status] ?? status);

/**
 * The clip a speaker's voice was cloned from. Unlike `ReferenceWindow`, this is
 * a clip that has already been cut, so it carries a path and a real duration
 * rather than a score.
 */
export interface SpeakerReference {
  path: string;
  text: string;
  start?: number | null;
  end?: number | null;
  duration: number;
}

export interface PhraseResult {
  index: number;
  text: string;
  seed?: number | null;
  spoken_seconds: number;
  slot_seconds: number;
  /** The phrase filled its slot and was shortened to fit. */
  overruns: boolean;
  track_seconds: number;
}

export const getPhrases = (id: string) =>
  request<PhraseTimeline>(`/jobs/${encodeURIComponent(id)}/segments`);

export const revisePhrase = (
  id: string,
  index: number,
  body: { text?: string; seed?: number }
) =>
  request<PhraseResult>(`/jobs/${encodeURIComponent(id)}/segments/${index}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });

/* --- the pipeline's knobs --------------------------------------------------- */

export interface Tunable {
  value: number | string;
  default: number | string;
  kind: "int" | "float" | "str";
  label: string;
  why: string;
  /** False when it belongs to a model this project is not using. */
  applies: boolean;
  /** Fixed by an environment variable; the studio cannot change it. */
  pinned: boolean;
}

export interface AdvancedSettings {
  tunables: Record<string, Tunable>;
  workdir: string;
  workdir_bytes: number;
  output_dir: string;
}

export const getAdvanced = () => request<AdvancedSettings>("/api/settings/advanced");

export const saveAdvanced = (values: Record<string, number | string>) =>
  request<{ tunables: Record<string, Tunable> }>("/api/settings/advanced", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(values),
  });

export const sweepNow = () =>
  request<{ removed: number; workdir_bytes: number }>("/api/settings/sweep",
    { method: "POST" });

/* --- models on this machine ------------------------------------------------ */

export interface ModelRow {
  id: string;
  label: string;
  why: string;
  size: string;
  required: boolean;
  kind: "hub" | "file";
  /** A Hub repo behind a licence gate; needs HF_TOKEN to download. */
  gated: boolean;
  present: boolean;
}

export interface ModelSkipped {
  id: string;
  label: string;
  reason: string;
}

export interface ModelProgress {
  running: boolean;
  label: string;
  index: number;
  total: number;
  bytes: number;
  of: number;
  error: string | null;
  finished: boolean;
  /** Gated models that were skipped this run, and why. */
  skipped: ModelSkipped[];
}

export interface ModelInventory {
  models: ModelRow[];
  missing: number;
  cache: string;
  free_gb: number;
  progress: ModelProgress;
}

export const getModels = () => request<ModelInventory>("/api/models");

/** Start fetching. Omit ids for everything missing. */
export const downloadModels = (ids?: string[]) =>
  request<ModelProgress>("/api/models/download", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(ids ? { ids } : {}),
  });

export const modelProgress = () => request<ModelProgress>("/api/models/progress");

export const cancelModels = () =>
  request<ModelProgress>("/api/models/cancel", { method: "POST" });

/** Walk back the last phrase edit, restoring the take that was there. */
export const undoPhrase = (id: string) =>
  request<PhraseResult & { audio_restored: boolean }>(
    `/jobs/${encodeURIComponent(id)}/undo`, { method: "POST" });

/** Silence a phrase, keeping its slot and its words. Where Cut puts it. */
export const clearPhrase = (id: string, index: number) =>
  request<PhraseResult & { cleared: true }>(
    `/jobs/${encodeURIComponent(id)}/segments/${index}`, { method: "DELETE" });

/** Name an output, and optionally say which folder it should be saved to. */
export const renameProject = (id: string, name: string, outputDir?: string) =>
  request<{ job_id: string; name: string; filed_at?: string | null }>(
    `/jobs/${encodeURIComponent(id)}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(outputDir ? { name, output_dir: outputDir } : { name }),
    });

/* --- everything a project has produced ------------------------------------ */

export interface ProjectOutput {
  job_id: string;
  kind: JobKind;
  name: string;
  url: string | null;
  audio: string | null;
  filed_at: string | null;
  target_language: string | null;
  subtitle_language: string | null;
  saved_at: number | null;
}

export const getProjectOutputs = (projectId: string) =>
  request<{ project_id: string; outputs: ProjectOutput[] }>(
    `/projects/${encodeURIComponent(projectId)}/outputs`);

/** Rewrite a phrase until it fits its slot when spoken. */
export const fitPhrase = (id: string, index: number) =>
  request<FitResult>(`/jobs/${encodeURIComponent(id)}/segments/${index}/fit`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({}),
  });

export const phraseAudioUrl = (id: string, index: number) =>
  `/jobs/${encodeURIComponent(id)}/segments/${index}/audio`;

/** A URL the browser will save rather than play. */
export const downloadUrl = (id: string) =>
  `/jobs/${encodeURIComponent(id)}/video?download=1`;

/** The same for an output that is audio only: a voice-over, or an audio dub. */
export const downloadAudioUrl = (id: string) =>
  `/jobs/${encodeURIComponent(id)}/audio/dub?download=1`;

/** Show the finished file in Finder / Explorer / the desktop file manager. */
export const revealRender = (id: string) =>
  request<{ revealed: string }>(`/jobs/${encodeURIComponent(id)}/reveal`,
    { method: "POST" });

export const rerenderVideo = (id: string) =>
  request<{ job_id: string; status: string }>(
    `/jobs/${encodeURIComponent(id)}/rerender`, { method: "POST" });

export interface ReferenceWindow {
  start: number;
  duration: number;
  score: number;
  text: string;
}

export const getReferenceWindows = (id: string, speaker?: string) =>
  request<{ current: { start?: number; duration?: number; text: string };
            speaker?: string | null;
            speakers?: SpeakerProfile[];
            candidates: ReferenceWindow[] }>(
    `/jobs/${encodeURIComponent(id)}/reference/candidates`
    + (speaker ? `?speaker=${encodeURIComponent(speaker)}` : ""));

/**
 * Clone from a different window. With `speaker`, only that speaker's phrases
 * are re-spoken; without it, the whole script is.
 */
export const chooseReference = (id: string, start: number, duration: number,
                                speaker?: string) =>
  request<{ job_id: string; status: string }>(
    `/jobs/${encodeURIComponent(id)}/reference`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(speaker ? { start, duration, speaker }
                                   : { start, duration }),
    });

/* --- readiness ------------------------------------------------------------ */

/** The four states a feature can be in. */
export type FeatureStatus =
  | "ready"
  | "fallback_available"
  | "optional_missing"
  | "blocked";

export interface Feature {
  status: FeatureStatus;
  tier: "core" | "optional";
  /** Why, in a sentence a person can act on. */
  reason?: string | null;
  /** What happens without it, when it is optional. */
  fallback?: string | null;
  [key: string]: unknown;
}

export interface Readiness {
  /** A dub can be rendered here. Missing optional features do not change it. */
  ready: boolean;
  blocking: string[];
  /** Features that work, but in a reduced form. */
  degraded: string[];
  hardware: {
    device: string;
    cuda: boolean;
    mps: boolean;
    gpu_name?: string | null;
    vram_gb?: number | null;
    cpus?: number | null;
    free_disk_gb?: number | null;
  };
  /**
   * Whether a token is configured. Never the token itself, and never any part
   * of it — the API reports presence and nothing else.
   */
  secrets: { HF_TOKEN: "present" | "missing" };
  features: Record<string, Feature>;
}

export const getReadiness = (targetLanguage?: string, sourceLanguage?: string) => {
  const params = new URLSearchParams();
  if (targetLanguage) params.set("target_language", targetLanguage);
  if (sourceLanguage) params.set("source_language", sourceLanguage);
  const q = params.toString();
  return request<Readiness>(`/api/readiness${q ? `?${q}` : ""}`);
};

/* --- run summary ---------------------------------------------------------- */

export interface RunSummary {
  status: string;
  kind: string;
  languages: { source?: string | null; target?: string | null };
  video_duration?: number | null;
  segments: { transcribed: number; translated: number; synthesized: number };
  speakers: {
    count: number;
    labels: string[];
    fallback: string[];
    detail: SpeakerProfile[];
  };
  diarization: { ran: boolean; turns: number; source?: string | null };
  /** `skipped` means the clip has no visible face, so the dub plays over the
   *  original picture. The stage row carries the same answer in words. */
  lip_sync?: { skipped: boolean; reason?: string | null };
  overlap: { regions: number; seconds: number; max_speakers: number };
  background: {
    enabled: boolean; separated: boolean; ducking: boolean;
    mixed: boolean; model?: string | null;
  };
  models: Record<string, string | null>;
  artifacts: Record<string, string | null>;
  stages: { key: string; label: string; state: string; detail?: string | null }[];
  warnings: string[];
  verification: {
    sync?: { ok: boolean; reason: string } | null;
    voice_match?: { score: number; cosine: number } | null;
    per_speaker: { label: string; score?: number | null;
                   cosine?: number | null; status: string }[];
  };
  environment?: {
    device?: string | null;
    ready?: boolean;
    degraded?: string[];
    secrets?: Record<string, string>;
  };
}

export const getRunSummary = (id: string) =>
  request<{ summary: RunSummary; text: string }>(
    `/jobs/${encodeURIComponent(id)}/summary`);

/* --- speakers ------------------------------------------------------------- */

export const getSpeakers = (id: string) =>
  request<{ speakers: SpeakerProfile[]; warnings: string[];
            voice_match: { label: string; score?: number | null;
                           cosine?: number | null; status: string }[] }>(
    `/jobs/${encodeURIComponent(id)}/speakers`);

/**
 * Name a speaker.
 *
 * The alias is a display overlay: `label` stays the stable id, so renaming
 * cannot invalidate a phrase or move a reference.
 */
export const renameSpeaker = (id: string, label: string, alias: string) =>
  request<{ label: string; alias: string | null; speakers: SpeakerProfile[] }>(
    `/jobs/${encodeURIComponent(id)}/speakers/${encodeURIComponent(label)}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ alias }),
    });

/**
 * A URL for an intermediate artifact, for debugging by ear.
 *
 * Relative, like every other request here: FastAPI serves the built studio from
 * the same origin, so there is no base URL to prepend.
 */
export const artifactUrl = (id: string, name: string) =>
  `/jobs/${encodeURIComponent(id)}/artifact/${encodeURIComponent(name)}`;

/** The clip the project was imported from, for watching it after a reopen. */
export const sourceUrl = (id: string) =>
  `/jobs/${encodeURIComponent(id)}/source`;

/** The clip one speaker's voice was cloned from, for the A1 lane. */
export const speakerAudioUrl = (id: string, label: string) =>
  `/jobs/${encodeURIComponent(id)}/speakers/${encodeURIComponent(label)}/audio`;

/** What a change to one input would re-run. */
export interface CacheState {
  present: Record<string, boolean>;
  reclone: Record<string, string[]>;
  change_costs: Record<string, { invalidates: string[]; worst: string | null }>;
}

export const getJobCache = (id: string) =>
  request<CacheState>(`/jobs/${encodeURIComponent(id)}/cache`);

/* --- engines -------------------------------------------------------------- */

export interface EngineOption {
  id: string;
  label: string;
  size: string;
  note?: string;
  /** A reason not to pick this, shown in place of the note. */
  warn?: string;
  /** False means it is not on disk yet. */
  ready: boolean;
  /** How it is obtained: fetched from the Hub, or placed by hand. */
  source: "download" | "manual" | "builtin";
  /** Where a manual file belongs, relative to engine/. */
  local?: string;
}

export interface EngineStage {
  label: string;
  why: string;
  default: string;
  current: string;
  /** Fixed by an environment variable; the UI cannot change it. */
  pinned: boolean;
  options: EngineOption[];
  /**
   * For each option id, the inventory row the studio must fetch to make it
   * ready. A Hub model is its repo id; a checkpoint with a mirror is its path
   * in the weights manifest. Missing an id means the option needs no download.
   */
  download_ids?: Record<string, string>;
}

export interface EngineSettings {
  configured: boolean;
  stages: Record<string, EngineStage>;
  /** Where finished videos are filed. */
  output_dir: string;
  default_output_dir: string;
}

export const getEngines = () => request<EngineSettings>("/api/settings/engines");

export const saveEngines = (choices: Record<string, string>) =>
  request<EngineSettings & {
    /** Always false now: stage changes are applied to the running engine. */
    restart_required: boolean;
    /** Which stages were reloaded in place. */
    applied?: string[];
    /** A job is rendering, so the change lands on the next one. */
    takes_effect_after_current_job?: boolean;
  }>(
    "/api/settings/engines", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(choices),
    });

/* --- script intelligence -------------------------------------------------- */

export interface LlmProvider {
  label: string;
  needs_key: boolean;
  /** Needs a base URL as well as a key: any OpenAI-compatible endpoint. */
  needs_url?: boolean;
  default_model: string;
  suggested: string[];
  note: string;
}

export interface LlmStatus {
  enabled: boolean;
  provider: string;
  model: string;
  /** True when the model runs on this machine and nothing is sent anywhere. */
  local: boolean;
  has_key: boolean;
  ollama_host: string;
  custom_url: string;
  providers: Record<string, LlmProvider>;
  /** Models Ollama has actually pulled. Empty for hosted providers. */
  installed: string[];
}

export const getLlmSettings = () => request<LlmStatus>("/api/settings/llm");

export const saveLlmSettings = (body: {
  provider: string;
  model: string;
  /** Omit to keep the stored key; send "" to delete it. */
  api_key?: string;
  ollama_host?: string;
  custom_url?: string;
}) =>
  request<LlmStatus>("/api/settings/llm", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });

export const testLlmSettings = () =>
  request<LlmStatus & { ok: boolean; reply: string }>(
    "/api/settings/llm/test", { method: "POST" });

/** Ask a running job to stop. Cooperative: it lands at the next stage report. */
export const cancelJob = (id: string) =>
  request<{ status: string; cancelled: boolean }>(
    `/jobs/${encodeURIComponent(id)}/cancel`, { method: "POST" });

/** Speak a typed script in the voice of an uploaded reference clip. */
export async function submitVoiceover(
  file: File,
  script: string,
  language: string,
  name?: string,
  projectId?: string
): Promise<{ job_id: string }> {
  const params = new URLSearchParams({
    language,
    user_id: userId(),
  });
  if (name) params.set("name", name);
  if (projectId) params.set("project_id", projectId);
  const body = new FormData();
  body.append("file", file);
  body.append("script", script);
  return request<{ job_id: string }>(`/voiceover/?${params}`, {
    method: "POST",
    body,
  });
}

/* --- display helpers ------------------------------------------------------ */
const LANG_NAMES: Record<string, string> = {
  hi: "Hindi", mr: "Marathi", ta: "Tamil", te: "Telugu", kn: "Kannada",
  bn: "Bengali", gu: "Gujarati", ml: "Malayalam", pa: "Punjabi", or: "Odia",
  as: "Assamese", ur: "Urdu", en: "English", es: "Spanish", fr: "French",
  de: "German", zh: "Chinese", ja: "Japanese", ko: "Korean", ar: "Arabic",
};
export const langName = (code?: string) =>
  (code && LANG_NAMES[code]) || code?.toUpperCase() || "Unknown";

/** File kinds the backend can build from a finished job's stored timings. */
export const EXPORTS = [
  { kind: "dub.srt", label: "Subtitles (SRT)", needsTranslation: true },
  { kind: "dub.vtt", label: "Subtitles (VTT)", needsTranslation: true },
  { kind: "source.srt", label: "Source subtitles", needsTranslation: false },
  { kind: "translation.txt", label: "Translated script", needsTranslation: true },
  { kind: "transcript.txt", label: "Source transcript", needsTranslation: false },
] as const;

export const exportUrl = (jobId: string, kind: string) =>
  `/jobs/${encodeURIComponent(jobId)}/export/${encodeURIComponent(kind)}`;

/** "4 minutes ago" reads better than a date on a project you just made. */
export function relativeTime(iso?: string): string {
  if (!iso) return "";
  const then = new Date(iso).getTime();
  if (Number.isNaN(then)) return "";
  const mins = Math.round((Date.now() - then) / 60000);
  if (mins < 1) return "just now";
  if (mins < 60) return `${mins} min ago`;
  const hours = Math.round(mins / 60);
  if (hours < 24) return `${hours} hr ago`;
  const days = Math.round(hours / 24);
  if (days < 30) return `${days} day${days === 1 ? "" : "s"} ago`;
  return formatDate(iso);
}

export const formatDate = (iso?: string) => {
  if (!iso) return "";
  const d = new Date(iso);
  return Number.isNaN(d.getTime())
    ? ""
    : d.toLocaleDateString(undefined, {
        day: "numeric", month: "short", year: "numeric",
      });
};

/* --- what a job left on disk ---------------------------------------------- */

export interface JobArtifact {
  key: string;
  label: string;
  group: "Deliverables" | "Audio" | "Stems" | "Voice" | "Text" | "Source";
  kind: "video" | "audio" | "text";
  /** Plays or opens it. */
  url: string;
  /** Saves it, which needs the server to set a filename. */
  download_url: string;
  /** Null for text, which is generated on request rather than stored. */
  bytes: number | null;
  seconds: number | null;
  stage: string;
  note?: string | null;
}

export interface JobArtifacts {
  job_id: string;
  kind?: JobKind;
  artifacts: JobArtifact[];
  total_bytes: number;
  groups: JobArtifact["group"][];
}

export const getArtifacts = (id: string) =>
  request<JobArtifacts>(`/jobs/${encodeURIComponent(id)}/artifacts`);
