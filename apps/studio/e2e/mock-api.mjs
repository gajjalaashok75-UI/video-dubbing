/**
 * A stand-in for the FastAPI engine, for the browser tests and for working on
 * the interface without loading 7 GB of weights.
 *
 * It answers the endpoints the studio calls with fixtures that match the real
 * response shapes, and it advances a submitted job through the pipeline on a
 * timer so progress, the phrase timeline and the run report can be exercised.
 * It never touches the network.
 *
 *   node e2e/mock-api.mjs [port]      (default 8000, the vite proxy target)
 *
 * The media is a generated WAV served for both the video and the audio routes:
 * the viewer needs a decodable source to exercise transport state, the
 * waveform needs something to draw, and synthesising it here keeps a binary
 * out of the repository (and out of .gitignore's way).
 */
import { createServer } from "node:http";

const PORT = Number(process.argv[2] ?? 8000);

/** 22.4s of speech-shaped bursts at 8 kHz, matching the demo project. */
function tone(seconds = 22.39) {
  const rate = 8000;
  const n = Math.round(rate * seconds);
  const data = Buffer.alloc(n, 128);
  const slots = [[1.2, 4.6], [5.0, 7.3], [7.6, 10.9], [11.3, 14.2], [14.6, 17.8], [18.2, 21.9]];
  for (const [from, to] of slots) {
    for (let i = Math.round(from * rate); i < Math.round(to * rate); i++) {
      const t = i / rate;
      const env = Math.sin(Math.PI * ((t - from) / (to - from))) ** 0.6;
      const v = (Math.sin(2 * Math.PI * 180 * t) * 0.6 + Math.sin(2 * Math.PI * 430 * t) * 0.25) * 0.55 * env;
      data[i] = 128 + Math.max(-127, Math.min(127, Math.round(v * 127)));
    }
  }
  const h = Buffer.alloc(44);
  h.write("RIFF", 0); h.writeUInt32LE(36 + n, 4); h.write("WAVE", 8);
  h.write("fmt ", 12); h.writeUInt32LE(16, 16); h.writeUInt16LE(1, 20);
  h.writeUInt16LE(1, 22); h.writeUInt32LE(rate, 24);
  h.writeUInt32LE(rate, 28); h.writeUInt16LE(1, 32);
  h.writeUInt16LE(8, 34); h.write("data", 36); h.writeUInt32LE(n, 40);
  return Buffer.concat([h, data]);
}

const TONE = tone();

const LANGS = [
  { code: "hi", name: "Hindi", engine: "indicf5", active_engine: "indicf5", available: true },
  { code: "mr", name: "Marathi", engine: "indicf5", active_engine: "indicf5", available: true },
  { code: "bn", name: "Bengali", engine: "indicf5", active_engine: "indicf5", available: true },
  { code: "ta", name: "Tamil", engine: "indicf5", active_engine: "indicf5", available: true },
  { code: "te", name: "Telugu", engine: "indicf5", active_engine: "indicf5", available: true },
  { code: "kn", name: "Kannada", engine: "indicf5", active_engine: "indicf5", available: true },
  { code: "gu", name: "Gujarati", engine: "indicf5", active_engine: "indicf5", available: true },
  { code: "ml", name: "Malayalam", engine: "indicf5", active_engine: "indicf5", available: true },
  { code: "pa", name: "Punjabi", engine: "indicf5", active_engine: "indicf5", available: true },
  { code: "or", name: "Odia", engine: "indicf5", active_engine: "indicf5", available: true },
  { code: "as", name: "Assamese", engine: "indicf5", active_engine: "indicf5", available: true },
  { code: "ur", name: "Urdu", engine: "indicf5", active_engine: "indicf5", available: true },
  {
    code: "en", name: "English", engine: "xtts", active_engine: "xtts",
    available: false, needs: "Install the xtts extra and accept its licence.",
  },
];

const PHRASE_TEXTS = [
  ["हमारे देश में हर साल यह त्योहार बनाया जाता है", "Every year this festival is celebrated across our country", 3.4, 3.1],
  ["और यह बहुत खास होता है", "and it is a very special one", 2.3, 2.4],
  ["लोग इसे बड़े उत्साह से मनाते हैं", "People celebrate it with great enthusiasm", 2.6, 3.0],
  ["बच्चे और बड़े सब शामिल होते हैं", "Children and adults all take part", 2.5, 2.5],
  ["यह हमारी संस्कृति की पहचान है", "This is the identity of our culture", 2.7, 2.6],
  ["धन्यवाद", "Thank you", 1.2, 1.1],
];

const SPEAKERS = [
  {
    label: "SPEAKER_00", name: "Speaker 1", alias: null, status: "cloned", warning: null,
    fallback: false, total_speech: 9.4, segment_count: 4, phrase_count: 4,
    reference: { path: "/tmp/ref_00.wav", text: "हमारे देश में हर साल यह त्योहार", duration: 8.4, score: 0.91 },
    reference_score: 0.91,
  },
  {
    label: "SPEAKER_01", name: "Speaker 2", alias: null, status: "short_reference",
    warning: "Only 4.1s of clean speech; the clone is usable but thinner.",
    fallback: false, total_speech: 4.9, segment_count: 2, phrase_count: 2,
    reference: { path: "/tmp/ref_01.wav", text: "और यह बहुत खास होता है", duration: 4.1, score: 0.72 },
    reference_score: 0.72,
  },
];

function phrasesFor() {
  let t = 1.2;
  return PHRASE_TEXTS.map(([text, source_text, duration, spoken], i) => {
    const p = {
      index: i, start: Number(t.toFixed(2)), duration,
      text, source_text, seed: 1000 + i, cleared: false, spoken,
      speaker: i % 2 === 0 ? "SPEAKER_00" : "SPEAKER_01",
      ref_index: i % 2 === 0 ? 0 : 1,
    };
    t += duration + 0.35;
    return p;
  });
}

const STEPS = [
  "transcribe", "translate", "clone_voice", "synthesize", "assemble", "mix", "lipsync", "mux",
];

const jobs = new Map();
const projects = new Map();

function makeJob(id, { kind = "dub", target = "hi", name = "Republic Day address" } = {}) {
  const job = {
    id, kind, target, name, phrases: phrasesFor(), duration: 22.4,
    polls: 0, done: false, cancelled: false, edited: false,
  };
  jobs.set(id, job);
  projects.set(id, [{
    job_id: id, kind, name, url: `/jobs/${id}/video`, audio: null,
    filed_at: null, target_language: target, subtitle_language: null,
    saved_at: Date.now() / 1000,
  }]);
  return job;
}

// One finished project, so the projects page lists something real.
const seed = makeJob("demo-hindi-dub", { kind: "dub", target: "hi", name: "Republic Day address" });
seed.done = true;
seed.polls = STEPS.length;
projects.get(seed.id)[0].filed_at = "/home/user/Videos/VideoTrans/Republic Day address.mp4";

// A text-only run, so the studio can be checked against an output that speaks
// nothing: no voice, no soundtrack, and therefore no sound settings to drift.
const subs = makeJob("demo-subtitles", { kind: "subtitles_translated", target: "hi", name: "Budget notice" });
subs.done = true;
subs.polls = STEPS.length;

function jobStatus(job) {
  if (job.cancelled) {
    return { job_id: job.id, status: "cancelled", step: "cancelled", kind: job.kind };
  }
  if (!job.done) {
    // Tests need a job to finish in a few polls, not twenty; the number of
    // steps per poll is the only lever the client's poll interval leaves.
    job.polls += Number(process.env.MOCK_STEPS_PER_POLL ?? 2);
    if (job.polls > STEPS.length + 1) {
      job.done = true;
      projects.get(job.id)[0].filed_at = `/home/user/Videos/VideoTrans/${job.name}.mp4`;
    }
  }
  const step = job.done ? "done" : STEPS[Math.min(job.polls - 1, STEPS.length - 1)];
  return {
    job_id: job.id,
    name: job.name,
    status: job.done ? "done" : "processing",
    step,
    kind: job.kind,
    project_id: job.id,
    target_language: job.target,
    original_language: "hi",
    has_input: true,
    video_duration: job.duration,
    duration: `0:${Math.round(job.duration)}`,
    url: job.done && job.kind !== "audio" ? `/jobs/${job.id}/video` : null,
    dub_audio: job.done ? `/jobs/${job.id}/audio/dub` : null,
    segment_count: job.phrases.length,
    editable: job.done,
    has_transcript: job.done,
    video_stale: job.done && job.edited,
    filed_at: job.done ? `/home/user/Videos/VideoTrans/${job.name}.mp4` : null,
    reference_seconds: 8.4,
    reference_text: "हमारे देश में हर साल यह त्योहार बनाया जाता है और यह बहुत खास होता है",
    voice_match: job.done ? { score: 0.878, cosine: 0.61 } : null,
    sync: job.done
      ? { ok: true, video: job.duration, audio: job.duration, delta: 0.02, reason: "in sync" }
      : null,
    subtitle_mode: job.done ? "muxed" : null,
    render: job.done
      ? {
          music: false, music_gain: -18, background: true,
          background_lufs: -26, background_duck: false, trim: null,
        }
      : undefined,
    dialogue_coverage: job.done
      ? {
          source_speech_s: 18.1, dubbed_s: 17.4, uncovered_s: 0.7,
          uncovered: [{ start: 19.2, end: 19.9, gap_s: 0.7 }],
        }
      : null,
  };
}

/**
 * The files a finished job leaves behind, as the engine describes them.
 *
 * Deliberately includes a text export with no size and one optional file that
 * this mock does not produce, so the panel is exercised on both.
 */
function artifacts(job) {
  const size = 4_718_592;
  const rows = [
    ["output", "Final video", "Deliverables", "video", `/jobs/${job.id}/video`, size, job.duration, "uploading_result"],
    ["dialogue", "Dubbed dialogue", "Audio", "audio", `/jobs/${job.id}/audio/dub`, 812_344, job.duration, "assembling_dialogue"],
    ["vocals", "Isolated vocals", "Stems", "audio", `/jobs/${job.id}/artifact/vocals`, 690_112, job.duration, "separating_audio"],
    ["background", "Background and effects", "Stems", "audio", `/jobs/${job.id}/artifact/background`, 701_004, job.duration, "separating_audio"],
    ["reference", "Voice reference", "Voice", "audio", `/jobs/${job.id}/audio/reference`, 402_112, 8.4, "selecting_reference"],
    ["source", "Source clip", "Source", "video", `/jobs/${job.id}/source`, 6_204_800, job.duration, "extracting_audio"],
  ].map(([key, label, group, kind, url, bytes, seconds, stage]) => ({
    key, label, group, kind, url,
    download_url: `${url}?download=1`,
    bytes, seconds, stage, note: null,
  }));
  for (const [key, label, kind, stage] of [
    ["source.srt", "Source subtitles (SRT)", "source.srt", "transcribing"],
    ["dub.srt", "Translated subtitles (SRT)", "dub.srt", "translating"],
    ["dub.vtt", "Translated subtitles (VTT)", "dub.vtt", "translating"],
  ]) {
    rows.push({
      key, label, group: "Text", kind: "text",
      url: `/jobs/${job.id}/export/${kind}`,
      download_url: `/jobs/${job.id}/export/${kind}`,
      bytes: null, seconds: null, stage, note: "generated on request",
    });
  }
  return {
    job_id: job.id,
    kind: job.kind,
    artifacts: rows,
    total_bytes: rows.reduce((n, r) => n + (r.bytes ?? 0), 0),
    groups: ["Deliverables", "Audio", "Stems", "Voice", "Text", "Source"],
  };
}

function summary(job) {
  return {
    status: job.done ? "done" : "processing",
    kind: job.kind,
    languages: { source: "hi", target: job.target },
    video_duration: job.duration,
    segments: {
      transcribed: job.phrases.length, translated: job.phrases.length,
      synthesized: job.phrases.length,
    },
    speakers: { count: 2, labels: SPEAKERS.map((s) => s.label), fallback: [], detail: SPEAKERS },
    diarization: { ran: true, turns: 14, source: "pyannote" },
    lip_sync: { skipped: false, reason: null },
    overlap: { regions: 2, seconds: 1.3, max_speakers: 2 },
    background: { enabled: true, separated: true, ducking: true, mixed: true, model: "htdemucs" },
    models: {
      asr: "faster-whisper large-v3", mt: "nllb-200-distilled-600M",
      tts: "indicf5", lipsync: "wav2lip", diarization: "pyannote 3.1",
    },
    artifacts: { dialogue: "/tmp/dialogue.wav", reference: "/tmp/reference.wav" },
    stages: [
      { key: "transcribe", label: "Transcribe", state: "done", detail: "6 segments" },
      { key: "translate", label: "Translate", state: "done", detail: "6 segments, 0 dropped" },
      { key: "clone", label: "Clone voice", state: "done", detail: "2 speakers" },
      { key: "synthesize", label: "Synthesize", state: "done", detail: "6 phrases" },
      { key: "assemble", label: "Assemble", state: "done", detail: null },
      { key: "mix", label: "Mix soundtrack", state: "done", detail: "demucs" },
      { key: "lipsync", label: "Lip sync", state: "done", detail: null },
      { key: "mux", label: "Write video", state: "done", detail: "h264 + aac" },
    ],
    warnings: [
      "SPEAKER_01 had 4.1s of clean speech; the clone is thinner than the others.",
      "0.7s of original speech has no dubbed line over it.",
    ],
    verification: {
      sync: { ok: true, reason: "in sync" },
      voice_match: { score: 0.878, cosine: 0.61 },
      per_speaker: [
        { label: "SPEAKER_00", score: 0.91, cosine: 0.64, status: "cloned" },
        { label: "SPEAKER_01", score: 0.72, cosine: 0.5, status: "cloned" },
      ],
    },
    environment: { device: "cuda:0", ready: true, degraded: [], secrets: { HF_TOKEN: "present" } },
  };
}

function send(res, code, body, type = "application/json") {
  const payload = type === "application/json" ? JSON.stringify(body) : body;
  res.writeHead(code, {
    "Content-Type": type,
    "Access-Control-Allow-Origin": "*",
    "Access-Control-Allow-Methods": "GET,POST,PATCH,DELETE,OPTIONS",
    "Access-Control-Allow-Headers": "Content-Type",
    "Cache-Control": "no-store",
  });
  res.end(payload);
}

function readBody(req) {
  return new Promise((resolve) => {
    let raw = "";
    req.on("data", (c) => (raw += c));
    req.on("end", () => {
      try { resolve(raw ? JSON.parse(raw) : {}); } catch { resolve({}); }
    });
  });
}

const server = createServer(async (req, res) => {
  const url = new URL(req.url, `http://127.0.0.1:${PORT}`);
  const path = url.pathname;
  if (req.method === "OPTIONS") return send(res, 204, "");

  /* --- media -------------------------------------------------------------- */
  if (/^\/jobs\/[^/]+\/video$/.test(path)) return send(res, 200, TONE, "audio/wav");
  if (/^\/jobs\/[^/]+\/audio\/dub$/.test(path)) return send(res, 200, TONE, "audio/wav");
  if (/^\/jobs\/[^/]+\/segments\/\d+\/audio$/.test(path)) return send(res, 200, TONE, "audio/wav");
  if (/^\/jobs\/[^/]+\/artifact\/[^/]+$/.test(path)) return send(res, 200, TONE, "audio/wav");
  if (/^\/jobs\/[^/]+\/speakers\/[^/]+\/audio$/.test(path)) return send(res, 200, TONE, "audio/wav");
  if (/^\/jobs\/[^/]+\/export\/[^/]+$/.test(path)) {
    return send(res, 200, "1\n00:00:01,000 --> 00:00:03,000\nनमस्ते\n", "text/plain");
  }

  /* --- engine ------------------------------------------------------------- */
  // Tests run one at a time against this one process, so a reset between them
  // is what keeps a cut phrase from one test out of the next.
  if (path === "/__reset") {
    jobs.clear();
    projects.clear();
    const fresh = makeJob("demo-hindi-dub", { kind: "dub", target: "hi", name: "Republic Day address" });
    fresh.done = true;
    fresh.polls = STEPS.length;
    projects.get(fresh.id)[0].filed_at = "/home/user/Videos/VideoTrans/Republic Day address.mp4";
    return send(res, 200, { ok: true });
  }

  if (path === "/api/health") {
    return send(res, 200, { status: "ok", projects: 3, active_jobs: 0, script_intelligence: true });
  }
  if (path === "/languages") return send(res, 200, LANGS);
  if (path === "/api/engines" || path === "/api/settings/engines") {
    return send(res, 200, {
      configured: true,
      output_dir: "/home/user/Videos/VideoTrans",
      default_output_dir: "/home/user/Videos/VideoTrans",
      stages: {
        asr: {
          label: "Speech recognition", why: "Words and timings for every phrase.",
          default: "large-v3", current: "large-v3", pinned: false,
          options: [
            { id: "large-v3", label: "faster-whisper large-v3", size: "1.5 GB", ready: true, source: "download", note: "Most accurate; the default everywhere." },
            { id: "small", label: "faster-whisper small", size: "0.5 GB", ready: true, source: "download", note: "Roughly three times faster, less accurate on names." },
          ],
        },
        mt: {
          label: "Translation", why: "One segment at a time, with code-switching repaired after.",
          default: "nllb-600m", current: "nllb-600m", pinned: false,
          options: [
            { id: "nllb-600m", label: "NLLB-200 distilled 600M", size: "1.2 GB", ready: true, source: "download", note: "Covers all twelve Indian languages." },
          ],
        },
        tts: {
          label: "Voice synthesis quality",
          why: "How much work the voice engine does per phrase.",
          default: "16", current: "16", pinned: false,
          options: [
            { id: "8", label: "8 steps - fastest", size: "-", ready: true, source: "download", note: "About half the synthesis time." },
            { id: "16", label: "16 steps - balanced", size: "-", ready: true, source: "download", note: "The default." },
            { id: "32", label: "32 steps - highest quality", size: "-", ready: true, source: "download", note: "Roughly double the synthesis time." },
          ],
        },
        voice: {
          label: "Voice cloning model", why: "Which cloning model speaks the dub.",
          default: "auto", current: "auto", pinned: false,
          options: [
            { id: "auto", label: "Automatic", size: "-", ready: true, source: "download", note: "Uses the house engine for the chosen language." },
            { id: "indicf5", label: "IndicF5", size: "1.8 GB", ready: true, source: "download", note: "Gated: accept its licence on Hugging Face." },
            { id: "xtts", label: "XTTS v2", size: "1.9 GB", ready: false, source: "download", note: "Adds sixteen non-Indian languages. Non-commercial licence." },
          ],
        },
        lipsync: {
          label: "Lip sync", why: "Redraws the mouth to match the new audio.",
          default: "wav2lip", current: "wav2lip", pinned: false,
          options: [
            { id: "wav2lip", label: "Wav2Lip", size: "0.4 GB", ready: true, source: "download", note: "Weights have to be placed by hand." },
          ],
        },
      },
    });
  }
  if (path === "/api/settings/advanced") {
    return send(res, 200, {
      tunables: {
        PRESERVE_BACKGROUND: {
          value: true, default: false, kind: "int", label: "Preserve background",
          why: "", applies: true, pinned: false,
        },
        BACKGROUND_LUFS: {
          value: -26, default: -26, kind: "float", label: "Background level",
          why: "", applies: true, pinned: false,
        },
        BACKGROUND_DUCK: {
          value: false, default: false, kind: "bool", label: "Duck background",
          why: "", applies: true, pinned: false,
        },
      },
    });
  }
  if (path === "/api/settings/llm") {
    return send(res, 200, {
      enabled: false, provider: "ollama", model: "llama3.2", custom_url: null,
      has_key: false, installed: [], reachable: false, reply: null,
      providers: {
        ollama: {
          label: "Ollama", needs_key: false, default_model: "llama3.2",
          suggested: ["llama3.2", "qwen2.5:7b"],
          note: "Local. Nothing leaves the machine.",
        },
        openai: {
          label: "OpenAI", needs_key: true, default_model: "gpt-4o-mini",
          suggested: ["gpt-4o-mini"], note: "Sends one line of text per rewrite.",
        },
        custom: {
          label: "Any OpenAI-compatible", needs_key: true, needs_url: true,
          default_model: "local-model", suggested: [],
          note: "Your own endpoint.",
        },
      },
    });
  }
  if (path === "/api/readiness") {
    return send(res, 200, {
      ready: true,
      hardware: {
        device: "cuda:0", cuda: true, mps: false, gpu_name: "Tesla T4",
        vram_gb: 15.6, cpus: 8, free_disk_gb: 41.2,
      },
      secrets: { HF_TOKEN: "present" },
      blocking: [], degraded: [],
      features: {
        dub: { status: "ready", reason: "" },
        diarization: { status: "ready", reason: "" },
        background: { status: "ready", reason: "" },
      },
    });
  }
  if (path === "/api/models") {
    return send(res, 200, {
      free_gb: 41.2, missing: 0, cache: "/home/user/.cache/huggingface",
      progress: { running: false, label: "", index: 0, total: 0, bytes: 0, of: 0, error: null, skipped: [] },
      models: [
        { id: "whisper-large-v3", label: "faster-whisper large-v3", size: "1.5 GB", present: true, required: true, gated: false, why: "Speech recognition" },
        { id: "nllb-600m", label: "NLLB-200 distilled 600M", size: "1.2 GB", present: true, required: true, gated: false, why: "Translation" },
        { id: "indicf5", label: "IndicF5", size: "1.8 GB", present: true, required: true, gated: true, why: "Voice cloning" },
        { id: "wav2lip", label: "Wav2Lip", size: "0.4 GB", present: true, required: true, gated: false, why: "Lip sync" },
        { id: "demucs", label: "Demucs htdemucs", size: "0.3 GB", present: true, required: false, gated: false, why: "Background separation" },
      ],
    });
  }
  if (path === "/api/models/progress") {
    return send(res, 200, {
      running: false, label: "", index: 0, total: 0, bytes: 0, of: 0, error: null, skipped: [],
    });
  }

  /* --- projects ----------------------------------------------------------- */
  if (path === "/videos/" || path === "/videos") {
    return send(res, 200, [
      {
        video_id: "demo-hindi-dub", id: "demo-hindi-dub", title: "Republic Day address",
        original_language: "hi", target_language: "hi", duration: "0:22",
        processing_status: "done", dubbed_url: "/jobs/demo-hindi-dub/video",
        created_at: new Date(Date.now() - 86400000).toISOString(),
        job_id: "demo-hindi-dub", openable: true, outputs: 2,
      },
      {
        video_id: "demo-tamil-audio", id: "demo-tamil-audio", title: "Product walkthrough",
        original_language: "en", target_language: "ta", duration: "1:14",
        processing_status: "done", dubbed_url: null,
        created_at: new Date(Date.now() - 3 * 86400000).toISOString(),
        job_id: null, openable: false, outputs: 1,
      },
      {
        video_id: "demo-failed", id: "demo-failed", title: "Conference keynote",
        original_language: "en", target_language: "hi", duration: "4:02",
        processing_status: "failed", error_message: "No speech found in the clip.",
        created_at: new Date(Date.now() - 6 * 86400000).toISOString(),
        job_id: null, openable: false, outputs: 0,
      },
    ]);
  }
  if (/^\/videos\/.+$/.test(path) && req.method === "DELETE") {
    return send(res, 200, { status: "deleted" });
  }

  /* --- jobs --------------------------------------------------------------- */
  const status = path.match(/^\/jobs\/([^/]+)\/status$/);
  if (status) {
    const job = jobs.get(status[1]);
    if (!job) return send(res, 404, { detail: "No such job" });
    return send(res, 200, jobStatus(job));
  }

  const src = path.match(/^\/jobs\/([^/]+)\/source$/);
  if (src) {
    if (!jobs.get(src[1])) return send(res, 404, { detail: "No such job" });
    return send(res, 200, TONE, "video/mp4");
  }

  const art = path.match(/^\/jobs\/([^/]+)\/artifacts$/);
  if (art) {
    const job = jobs.get(art[1]);
    if (!job) return send(res, 404, { detail: "No such job" });
    return send(res, 200, artifacts(job));
  }

  const segs = path.match(/^\/jobs\/([^/]+)\/segments$/);
  if (segs) {
    const job = jobs.get(segs[1]);
    if (!job) return send(res, 404, { detail: "No such job" });
    return send(res, 200, {
      video_duration: job.duration, video_stale: job.edited,
      can_undo: job.undo ?? 0,
      target_language: job.target, segments: job.phrases, speakers: SPEAKERS,
    });
  }

  const seg = path.match(/^\/jobs\/([^/]+)\/segments\/(\d+)$/);
  if (seg) {
    const job = jobs.get(seg[1]);
    if (!job) return send(res, 404, { detail: "No such job" });
    const index = Number(seg[2]);
    const phrase = job.phrases.find((p) => p.index === index);
    if (!phrase) return send(res, 404, { detail: "No such phrase" });

    if (req.method === "DELETE") {
      phrase.cleared = true;
      phrase.spoken = 0;
      job.edited = true;
      job.undo = (job.undo ?? 0) + 1;
      return send(res, 200, { index, cleared: true, duration: phrase.duration });
    }

    const body = await readBody(req);
    if (body.text) phrase.text = body.text;
    if (body.seed != null) phrase.seed = body.seed;
    phrase.cleared = false;
    phrase.spoken = Math.min(phrase.duration * 1.02, 1.4 + phrase.text.length * 0.032);
    job.edited = true;
    job.undo = (job.undo ?? 0) + 1;
    return send(res, 200, {
      index, text: phrase.text, seed: phrase.seed,
      spoken_seconds: phrase.spoken, slot_seconds: phrase.duration,
      overruns: phrase.spoken > phrase.duration * 1.1, track_seconds: job.duration,
    });
  }

  const fit = path.match(/^\/jobs\/([^/]+)\/segments\/(\d+)\/fit$/);
  if (fit) {
    const job = jobs.get(fit[1]);
    const phrase = job.phrases.find((p) => p.index === Number(fit[2]));
    const was = phrase.spoken ?? phrase.duration * 1.2;
    phrase.text = phrase.text.split(" ").slice(0, 4).join(" ");
    phrase.spoken = phrase.duration * 0.94;
    job.edited = true;
    job.undo = (job.undo ?? 0) + 1;
    return send(res, 200, {
      index: phrase.index, changed: true, text: phrase.text,
      slot_seconds: phrase.duration, spoken_seconds: phrase.spoken,
      was_seconds: was, fits: true,
      attempts: [{ text: phrase.text, seconds: phrase.spoken, source: "local" }],
      check: [], detail: "Shortened.",
    });
  }

  if (/^\/jobs\/[^/]+\/undo$/.test(path)) {
    const job = jobs.get(path.split("/")[2]);
    job.undo = Math.max(0, (job.undo ?? 0) - 1);
    job.edited = job.undo > 0;
    return send(res, 200, { index: 0, audio_restored: true, text: job.phrases[0].text });
  }

  const summaryPath = path.match(/^\/jobs\/([^/]+)\/summary$/);
  if (summaryPath) {
    const job = jobs.get(summaryPath[1]);
    if (!job) return send(res, 404, { detail: "No such job" });
    return send(res, 200, {
      summary: summary(job),
      text: "VideoTrans run report\n\nAll stages complete.",
    });
  }

  if (/^\/jobs\/[^/]+\/speakers$/.test(path)) {
    return send(res, 200, {
      speakers: SPEAKERS, warnings: [],
      voice_match: SPEAKERS.map((s) => ({
        label: s.label, score: s.reference_score, cosine: 0.6, status: "cloned",
      })),
    });
  }
  if (/^\/jobs\/[^/]+\/reference\/candidates$/.test(path)) {
    return send(res, 200, {
      candidates: [
        { start: 1.2, duration: 8.4, score: 0.94, text: "हमारे देश में हर साल यह त्योहार बनाया जाता है" },
        { start: 9.8, duration: 7.1, score: 0.88, text: "और यह बहुत खास होता है" },
        { start: 16.0, duration: 6.2, score: 0.81, text: "लोग इसे बड़े उत्साह से मनाते हैं" },
      ],
      chosen: { start: 1.2, duration: 8.4 },
    });
  }
  if (/^\/jobs\/[^/]+\/rerender$/.test(path)) {
    const job = jobs.get(path.split("/")[2]);
    job.done = false; job.polls = 5; job.edited = false;
    return send(res, 200, { status: "queued" });
  }
  if (/^\/jobs\/[^/]+\/cancel$/.test(path)) {
    const job = jobs.get(path.split("/")[2]);
    job.cancelled = true;
    return send(res, 200, { status: "cancelled" });
  }
  if (/^\/jobs\/[^/]+\/reveal$/.test(path)) {
    return send(res, 200, { revealed: "/home/user/Videos/VideoTrans" });
  }

  const outputs = path.match(/^\/projects\/([^/]+)\/outputs$/);
  if (outputs) {
    return send(res, 200, { project_id: outputs[1], outputs: projects.get(outputs[1]) ?? [] });
  }

  const rename = path.match(/^\/jobs\/([^/]+)$/);
  if (rename && req.method === "PATCH") {
    const job = jobs.get(rename[1]);
    const body = await readBody(req);
    if (job && body.name) job.name = body.name;
    return send(res, 200, {
      job_id: rename[1], name: body.name ?? job?.name,
      filed_at: `/home/user/Videos/VideoTrans/${body.name ?? job?.name}.mp4`,
    });
  }

  if (path === "/process_video/" || path === "/process_video") {
    const id = `mock-${Date.now().toString(36)}`;
    makeJob(id, { kind: url.searchParams.get("kind") ?? "dub", target: url.searchParams.get("target_language") ?? "hi" });
    return send(res, 200, { job_id: id });
  }
  if (path === "/voiceover/" || path === "/voiceover") {
    const id = `mock-${Date.now().toString(36)}`;
    makeJob(id, { kind: "voiceover", target: url.searchParams.get("target_language") ?? "hi" });
    return send(res, 200, { job_id: id });
  }

  if (path.startsWith("/api/")) return send(res, 200, {});
  return send(res, 404, { detail: `mock has no ${req.method} ${path}` });
});

server.listen(PORT, "127.0.0.1", () => {
  console.log(`mock engine on http://127.0.0.1:${PORT}`);
});
