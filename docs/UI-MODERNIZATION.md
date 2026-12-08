# UI modernization — audit and plan

**Status:** audit only. No application code has been changed.
**Original branch / commit:** `main` @ `10b2617` (2026-11-13, "Hosted-runtime memory and the S2 Pro engine").
**Scope:** the studio interface (`apps/studio/`) and the build artefact it produces (`web/`). The engine, the pipeline and every API contract are treated as fixed.

Legend: **[verified]** means read from the code, built, or measured in this checkout. **[assumption]** means inferred and still needs confirming.

---

## 0. Executive summary

Five findings change the shape of the work:

1. **The frontend is already the modern stack you asked to migrate to.** React 19.2, TypeScript 6.0, Vite 8.2, Tailwind 4.3, React Router 7.18, Phosphor icons. **[verified]** A "refactor to modern React/TypeScript" would be a rewrite of a working, already-modern app — the exact risk you asked to avoid. The work is a **redesign and re-organisation on top of the existing stack**, not a migration.

2. **A professional editor already exists.** `Studio.tsx` is a 1,852-line docked NLE: media pool, viewer, inspector, four-track timeline with real decoded waveforms, Media/Edit/Deliver pages, per-phrase editing, speakers, reference windows. **[verified]** The bottom "edit section" is not a form to be replaced — it is a timeline plus a one-phrase inspector. The gap is **readability, discoverability and editing throughput**, not missing machinery.

3. **The landing page genuinely does not exist, and that is the real additive work.** The app opens on Projects; an unconfigured machine is redirected to Models. **[verified]** Your Experience A is the one part of the brief that is new build rather than redesign.

4. **The UI is harder to read than it looks, and it is measurable.** Most secondary text is 9.5–10px at 2.6–3.3:1 contrast — below WCAG AA. **[verified, measured]** The inspector is one 400px-wide scrolling column holding input, trim, soundtrack, music, output, language, result and export. That density, not the visual style, is what makes it feel dated.

5. **CI is already red on `main`, and it is the exact gate this project depends on.** The `interface builds, and web/ is current` job fails at `web/ matches the source`. **[verified via the GitHub API]** Cause, reproduced here: a fresh build produces **byte-identical JavaScript** but two `oklab()` literals in the CSS differ in the 8th decimal (`-.000433169` vs `-.00043314`), so the asset hashes change. That is platform rounding in Tailwind's native compiler, not a source change. Any UI work must fix this gate first or every commit will look broken.

**Recommendation in one line:** keep the stack, keep every endpoint, rebuild the interface as *landing → projects → studio* with a readable type/contrast scale, a tabbed inspector, a bottom dock (Timeline / Dialogue / Speakers / Report), and a real Results page — and fix the build gate in phase 0.

---

## 1. Repository architecture

```
video-dubbing/
├── apps/studio/                 the interface
│   ├── src/                     React 19 + TS + Tailwind v4 (15 files, 5,625 lines)
│   ├── src-tauri/               desktop shell (Rust): starts the engine, shows splash, opens /app
│   └── vite.config.ts           base "/app/", outDir ../../web, dev proxy to :8000
├── engine/                      FastAPI service (17,924 lines)
│   ├── app.py                   45 routes, job store, pipeline (3,835 lines)
│   ├── dubbing.py               phrase synthesis + assembly
│   ├── speech_to_text_v2.py     faster-whisper
│   ├── translation_v2.py        NLLB-200
│   ├── tts_engines.py           IndicF5 / XTTS / S2 Pro
│   ├── lip_sync.py              Wav2Lip
│   ├── subtitles.py             burned / muxed subtitles
│   ├── speakers.py, speaker_diarization.py, reference_audio.py
│   ├── source_separation.py     Demucs (optional)
│   ├── readiness.py, run_summary.py, artifact_cache.py, stage_log.py
│   └── vendor/                  f5_tts fork, wav2lip source
├── web/                         the built interface, committed (index.html + assets/)
├── deploy/                      docker/ + notebooks/ (Colab, Kaggle)
├── tests/                       30 unittest modules (engine only)
├── scripts/                     selftest.py (136 checks), download_models.py, checks
├── docs/                        ARCHITECTURE, TESTING, AUDIT, PLAN, VALIDATION-MATRIX
└── run.sh                       the one command (env, models, build web/, build window)
```

**The important structural fact:** `web/` is a **committed build artefact**, and it is the only thing any deployment serves. Docker does not build it (`Dockerfile:80-84`), the notebooks do not build it, and Tauri does not bundle it (`tauri.conf.json` → `frontendDist: "splash"`). The engine mounts it at `/app` with an SPA fallback (`app.py:1437-1464`). **[verified]**

Consequences for this project:

- Every UI change ends with `cd apps/studio && npm run build`, committing `web/`.
- Nothing may depend on a dev server, a CDN, an env var or an absolute URL. Fetches are same-origin relative paths by design.
- The SPA fallback means new routes need no server change.

### Deployment matrix

| Target | How the interface arrives | Build needed? | Notes |
|---|---|---|---|
| Local desktop (Tauri) | Rust starts uvicorn, splash polls `/api/boot`, then navigates to `/app` | No (uses committed `web/`; `run.sh` rebuilds if sources are newer) | Window is 900×420 during splash, then resized |
| Docker | `/app` served by the same FastAPI image | No (`Dockerfile:80-84`) | CUDA 12.4 image |
| Colab | `start_server` in a kernel thread, Colab port proxy prints the URL | No | The user lands on the app's first screen — currently **Models**, not a landing page |
| Kaggle | Same, through a cloudflared tunnel | No | Internet must be enabled |
| Dev | `npm run dev` on :5173 with `/process_video`, `/jobs`, `/videos`, `/languages`, `/api` proxied to :8000 | — | `base: "/app/"`, so the dev URL is `http://127.0.0.1:5173/app/` |

---

## 2. Frontend architecture (current)

**Files (15, 5,625 lines):**

| File | Lines | Role |
|---|---|---|
| `pages/Studio.tsx` | 1,852 | The whole editor: state, polling, render, editing, dialogs |
| `lib/api.ts` | 907 | Typed client for every endpoint + display helpers |
| `pages/Setup.tsx` | 510 | First-run: engine choice per stage, model downloads, output folder |
| `components/timeline.tsx` | 368 | Ruler, 4 tracks, canvas waveforms, phrase blocks |
| `pages/Home.tsx` | 351 | Project list / empty / offline states |
| `components/Settings.tsx` | 342 | Right drawer: models, script model, locations, storage, pipeline, about |
| `components/console.tsx` | 304 | Primitives: Panel, Tool, Row, Sel, Sub, Stat, Lamp, TitleBar, PageBar, StatusBar |
| `components/speakers.tsx` | 274 | Per-speaker status, reference audio, re-clone, rename |
| `components/ScriptModel.tsx` | 243 | LLM provider/key panel |
| `components/progress.tsx` | 166 | Stage list + progress bar |
| `lib/pipeline.ts` | 168 | Stage tables and progress maths per job kind |
| `index.css` | 234 | Two palettes (app + console), base layer, component layer |
| `lib/peaks.ts` | 69 | Real waveform decoding, cached per URL |
| `lib/native.ts` | 40 | Tauri folder picker, optional |
| `lib/cx.ts` | 3 | Class join |

**Routing** (`main.tsx`, basename `/app`): `/` → Home, `/studio` → Studio, `/setup` → Setup, `/library` → redirect to `/`. **[verified]**

**State:** all local. `Studio.tsx` holds ~30 `useState` hooks plus 3 refs; job progress is polled at 1.6s (`watch()`), elapsed time on a 1s clock. There is no global store and no data-fetching library — and that is fine at this size, but the file is the bottleneck.

**Design system:** two Tailwind v4 `@theme` palettes. A warm light/dark "paper" palette used by nothing except Home's shell, and a neutral "console" palette (`c-void/well/panel/raise/hover/edge/rule/text/dim/mute/accent/good/warn/bad`) used by everything else. The console is deliberately dark-only. **[verified]**

**Build:** `tsc -b && vite build` → `../../web`, 446.9 kB JS (132 kB gzip) + 34.2 kB CSS + 10 subsetted woff2 fonts. Build time ~0.5s. **[verified]**

---

## 3. Backend and API architecture

45 routes. Everything the interface does is one of these; there is no WebSocket, no SSE — progress is polling.

| Group | Routes |
|---|---|
| Render | `POST /process_video/`, `POST /voiceover/`, `POST /jobs/{id}/cancel` |
| Status | `GET /jobs/{id}/status`, `/stages`, `/summary`, `/cache`, `/api/boot`, `/api/health` |
| Outputs | `GET /jobs/{id}/video`, `/audio/{which}`, `/artifact/{name}`, `POST /jobs/{id}/reveal`, `GET /jobs/{id}/export/{kind}`, `GET /projects/{pid}/outputs` |
| Editing | `GET /jobs/{id}/segments`, `POST|DELETE /jobs/{id}/segments/{i}`, `POST /jobs/{id}/segments/{i}/fit`, `GET /jobs/{id}/segments/{i}/audio`, `POST /jobs/{id}/undo`, `POST /jobs/{id}/rerender` |
| Voice | `GET|POST /jobs/{id}/reference`, `GET /jobs/{id}/reference/candidates`, `GET /jobs/{id}/speakers`, `PATCH /jobs/{id}/speakers/{label}`, `GET /jobs/{id}/speakers/{label}/audio` |
| Projects | `GET /videos/`, `DELETE /videos/{id}`, `PATCH /jobs/{id}` |
| Files | `GET /jobs/{id}/artifacts` (everything the run left on disk, grouped, with sizes and durations), `GET /jobs/{id}/source` (the clip the engine kept, so a reopened project can still be watched), `GET /jobs/{id}/export/{name}` (subtitles and transcripts, rendered on request) |
| Config | `GET /languages`, `/api/readiness`, `/api/artifacts`, `GET|POST /api/settings/{advanced,engines,llm}`, `POST /api/settings/{sweep,llm/test}`, `GET /api/models`, `POST /api/models/{download,cancel}`, `GET /api/models/progress` |

**Job model:** an in-memory dict per job, persisted to a per-project `project.json` (`project.py`); `/videos/` merges manifests with live jobs so a running project still lists. Working files live in `temp_uploads/job_*/`, finished renders are copied to the user's output folder. No database, no object store. **[verified]**

### Capability the UI does not use yet

These client functions exist in `lib/api.ts` and are called from **zero** components: **[verified]**

| Client | Endpoint | What it would give the UI |
|---|---|---|
| `getStageLog` | `GET /jobs/{id}/stages` | Timed stage log |
| `getJobCache` | `GET /jobs/{id}/cache` | Which artefact a change would invalidate and what it would re-run |
| `getBoot` | `GET /api/boot` | Warm-up state (used by the Rust splash, not the web UI) |

`getRunSummary` and `artifactUrl` used to be on this list. They are now the
Report dock and the stem player inside the Files dock, which is why the report
below reads the same data the pipeline already wrote.

---

## 4. The pipeline as the UI sees it

`process_video_task` writes a `step` string per stage; two stages carry counters. `lib/pipeline.ts` maps them to a weighted bar.

```
validating → extracting_audio → transcribing → diarizing* → separating_audio*
   → selecting_reference → translating → synthesizing_voice (n/m)
   → assembling_dialogue → mixing_background → lip_syncing (n/m)
   → verifying → uploading_result
* optional: diarizing needs pyannote + HF_TOKEN; separating needs Demucs
```

Six output kinds are the same pipeline stopped at a stage: `dub`, `audio`, `subtitled`, `subtitles`, `subtitles_translated`, plus the separate `voiceover`. **[verified]** This is already modelled honestly in `stagesFor()`.

**Languages** (`engine/languages.py`): 12 Indian targets — 11 native IndicF5 (`as bn gu hi kn ml mr or pa ta te`) plus Urdu (translated to Devanagari, spoken as Hindi) — and 16 foreign targets via optional XTTS, plus optional S2 Pro. **[verified]** Landing copy must say "12 Indian languages, 16 more with an optional engine", never "100+ languages".

---

## 5. Complete feature inventory (what must keep working)

| # | Feature | Current UI | Endpoint(s) |
|---|---|---|---|
| 1 | List / refresh / open / delete projects | Home | `/videos/`, `DELETE /videos/{id}` |
| 2 | Name a new project before it exists | Home dialog → `/studio?name=` | — |
| 3 | First-run model choice per stage + output folder | Setup | `/api/settings/engines` |
| 4 | Model inventory, download, progress, cancel | Setup | `/api/models*` |
| 5 | Readiness (device, ffmpeg, torch, token, features) | Setup | `/api/readiness` |
| 6 | Script model (Ollama / hosted) + test | Setup, Settings | `/api/settings/llm*` |
| 7 | Advanced tunables + workdir sweep | Settings | `/api/settings/advanced`, `/sweep` |
| 8 | Import clip (drop, browse, 200 MB cap, thumb, preview) | Media pool | — |
| 9 | Source language override or auto-detect | Inspector | `/languages` |
| 10 | Trim in / out from the playhead | Inspector + ruler | `trim_start`, `trim_end` |
| 11 | Music bed + level | Inspector | `music`, `music_gain` |
| 12 | Preserve original soundtrack + LUFS + ducking | Inspector | `preserve_background`, `background_lufs`, `background_duck` |
| 13 | Six output kinds | Inspector | `kind` |
| 14 | Target language, availability-gated | Inspector | `/languages` |
| 15 | Subtitle language for a subtitled video | Inspector | `subtitle_language` |
| 16 | Render with 13-stage progress, counters, cancel, retry | Inspector + status bar + PROC track | `POST /process_video/`, `/status`, `/cancel` |
| 17 | Source/dub tabs, transport, Space/Home keys | Viewer | — |
| 18 | Ruler seek; PROC/V1/A1/A2; waveforms; trim dimming | Timeline | — |
| 19 | Select phrase, edit text, re-speak | Inspector (Edit page) | `POST /segments/{i}` |
| 20 | Re-roll delivery with a new seed | Inspector | `POST /segments/{i}` |
| 21 | Audition a single phrase | Inspector | `GET /segments/{i}/audio` |
| 22 | Cut (silence), Copy, Paste, Undo | Inspector + ⌘X/C/V/Z | `DELETE /segments/{i}`, `POST /undo` |
| 23 | Fit to slot (LLM rewrite) when enabled | Inspector | `POST /segments/{i}/fit` |
| 24 | Speaker status, warning, reference audio, re-clone, rename | Inspector | `/speakers*`, `/reference` |
| 25 | Global reference-window picker (re-speaks everything) | Inspector | `/reference/candidates`, `/reference` |
| 26 | Stale audio → re-render picture only | Inspector | `POST /rerender` |
| 27 | Render from source (discards edits, confirmed) | Inspector | `POST /process_video/` |
| 28 | Name output + choose save folder (native picker) | Modal | `PATCH /jobs/{id}` |
| 29 | Project outputs list, open one | Media pool | `/projects/{pid}/outputs`, `/status` |
| 30 | Download video / audio, reveal in folder | Inspector footer | `/video?download`, `/audio/dub?download`, `/reveal` |
| 31 | Five text exports | Deliver | `/export/{kind}` |
| 32 | Result readouts: voice match, A/V drift, filed path, dialogue coverage, subtitle mode | Deliver | `/status` |
| 33 | Voice-over: script + language + render | Inspector | `POST /voiceover/` |
| 34 | Settings drawer (6 sections) | Drawer | several |
| 35 | Status bar: lamp, %, elapsed, jobs, saved | Bottom strip | `/api/health` |
| 36 | Keyboard: ⌘Z/C/X/V, Delete, Space, Home | global | — |
| 37 | Theme via `?theme=` / localStorage | `index.html` only — **no UI toggle** | — |
| 38 | Native folder picker | Modal, Media | Tauri plugin |

**Present in the API but absent from the UI:** run summary, stage log, cache/invalidation graph, artifact playback, `/api/boot`. See §3.

---

## 6. Editing functionality, in detail

This is the part you singled out, so it is worth being precise about what exists.

**Data model** (`Phrase` in `api.ts`, produced by `dubbing.plan_timeline`):

| Field | Meaning | Editable? |
|---|---|---|
| `index` | stable phrase id | no |
| `start`, `duration` | the slot the phrase must land in | **no endpoint exists** |
| `text` | translated line | yes — `POST /segments/{i}` |
| `source_text` | original-language line, read-only reference | no |
| `seed` | sampling seed for reproducible takes | yes — same endpoint |
| `spoken` | what the current take actually takes to say | derived |
| `cleared` | silenced by a cut, words retained | `DELETE /segments/{i}` |
| `speaker`, `ref_index` | whose voice speaks it | indirectly, via reference re-clone |

**Operations that exist:** re-speak text, re-roll seed, audition one phrase, cut (silence, keeps words), copy/paste words+seed, one-step undo (server-side history, restores the previous take byte for byte), LLM "fit to slot", per-speaker re-clone, global reference change, picture-only re-render, cancel.

**Operations that do not exist, and must not be implied by the new UI:** drag a phrase to retime it, change a phrase's duration, split or merge phrases, multi-level undo history, multiple stored takes per phrase, per-phrase speaker reassignment. `docs/ARCHITECTURE.md` and `app.py` have no endpoint for any of these; `undo` pops a single history entry. **[verified]**

That constraint shapes the editor design: **the timeline is a truthful, read-only geometry with rich selection**, and the *Dialogue list* is the editing surface. A drag-and-drop NLE would promise retiming the engine cannot perform.

**Current editing UX problems, concretely:**

- Only one phrase is visible and editable at a time; the other 40 are a coloured strip. You cannot read the script, spot a bad line, or compare two phrases.
- Everything lives in a 262px inspector that also holds input, trim, soundtrack, output, result and export — you scroll past six unrelated sections to reach the phrase editor.
- Fit quality is encoded as a 2px stripe at the bottom of a timeline block (green/amber/red) with no legend.
- Cut/copy/paste/undo are four small buttons, and the keyboard shortcuts are documented only in `title` attributes.
- Re-rolling a take replaces the previous one; there is no A/B.

---

## 7. UI/UX assessment (measured)

| Dimension | Finding | Evidence |
|---|---|---|
| **Type scale** | Chrome is 10–11px; secondary text 9.5–10px; the smallest labels 9px | `console.tsx`, `timeline.tsx`, `progress.tsx` |
| **Contrast** | `c-mute` on panel = **2.85:1**, on raise = **2.59:1**; `c-bad` on raise = 4.03:1; accent label on accent-dim = 2.82:1. AA needs 4.5:1 for small text | measured from `index.css` |
| **Density** | Inspector: 8 stacked sections, ~40 controls, one scroll column | `Studio.tsx` 1100–1500 |
| **Hierarchy** | Nine different all-caps 10px labels compete; the primary action sits at the very bottom of the scroll column | `Studio.tsx` |
| **Empty states** | Studio is good (explicit "no clip" copy); **Setup is a blank page with four empty boxes when the API is unreachable** | observed in the running dev server |
| **Navigation** | Two 10px text tabs in the title bar; Media/Edit/Deliver are 10px centred at the bottom; Settings is a gear with no label | `console.tsx` |
| **Responsive** | Fixed `236px | 1fr | 262px`; fixed 170px timeline; no media queries in the console. Below ~1100px it collapses badly | `Studio.tsx:790`, `index.css` |
| **Accessibility** | Good: `aria-label` on icon buttons, `role="alert"`, focus-visible ring, `sr-only` labels, keyboard shortcuts. Weak: contrast, 9px text, custom modal/dialog without focus trap or `aria-modal` handling, `<input type=checkbox>` used as a toggle | mixed |
| **Theme** | `index.html` supports `?theme=light|dark` and localStorage; **no control sets it**, and the console ignores it. The "paper" palette is effectively dead code except Home's shell | `index.html`, `index.css` |
| **Dead weight** | `motion` and `@tauri-apps/api` are declared and never imported; `playwright` is a devDependency with no tests or config | `package.json` vs `grep` |
| **Bugs found** | Setup's title bar highlights **Projects** as the active tab; Studio's empty state offers a disabled Edit/Deliver with only a tooltip as explanation | observed |

**Verdict:** the *visual language* is coherent and worth keeping (it is a credible NLE). What reads as dated is **smallness, low contrast, one long inspector, and no narrative** — plus the absence of any first-run or landing experience. Those are fixable without touching the engine.

---

## 8. Recommended frontend architecture

**Keep:** React 19, TS, Vite, Tailwind v4, React Router, Phosphor, the `peaks.ts` waveform decoder, `lib/pipeline.ts`, `lib/api.ts` (add to it, never replace it), the console palette's *intent*.

**Change:** split the monolith, add a token/type layer, add a small primitive set, introduce a bottom dock, add the landing route.

```
apps/studio/src/
├── app/
│   ├── router.tsx              routes: /welcome, /, /studio, /setup
│   ├── shell/                  AppShell, NavRail, TitleBar, StatusBar, ToastHost, ErrorBoundary
│   └── providers/              ThemeProvider, ToastProvider, JobProvider (polling)
├── features/
│   ├── landing/                Welcome page sections (hero, how it works, languages, privacy, deploy)
│   ├── projects/               ProjectGrid, ProjectCard, NewProjectDialog, EmptyState
│   ├── setup/                  ReadinessPanel, ModelInventory, EnginePicker, OutputFolder
│   ├── studio/
│   │   ├── StudioPage.tsx      layout only: rail + panes + dock
│   │   ├── media/              MediaPool, ImportDropzone, ClipCard, OutputsList
│   │   ├── viewer/             Viewer, Transport, SourceDubTabs
│   │   ├── inspector/          SourceTab, VoiceTab, SoundtrackTab, OutputTab
│   │   ├── dock/               DockTabs, TimelinePanel, DialoguePanel, SpeakersPanel, ReportPanel
│   │   └── actions/            PrimaryActionBar, RenderDialog, NamingDialog, RestartDialog
│   └── settings/               SettingsDrawer (6 sections)
├── ui/                         Button, IconButton, Field, Select, Toggle, Slider, Tabs,
│                               Dialog, Tooltip, Badge, Meter, Progress, Split, Toolbar
├── lib/                        api.ts, pipeline.ts, peaks.ts, native.ts, format.ts, cn.ts
└── styles/                     tokens.css (primitives), console.css, landing.css
```

**Rules that keep this safe:**

- `lib/api.ts` is append-only in this project. No endpoint signature changes.
- Extract before redesign: phase 2 moves JSX out of `Studio.tsx` **without changing behaviour**, verified by identical rendered output, then phase 3 restyles.
- One `useJob(jobId)` hook owns polling, cancel and stale-detection. Today that logic is interleaved with form state in `Studio.tsx`.
- Panels are addressable by route/query (`?dock=dialogue&phrase=12`) so a link can open a project on a phrase.

---

## 9. Technology and library recommendations

| Need | Recommendation | Why / why not |
|---|---|---|
| Component primitives | **Adopt `@radix-ui/react-{dialog,tooltip,tabs,select,slider,dropdown-menu}`** (6 headless packages) | We need focus traps, roving tabindex, and anchored tooltips that the custom modals lack. Headless, unstyled, no conflict with Tailwind v4. ~15 kB gzip total. |
| Split panes | **Adopt `react-resizable-panels`** | Resizable, keyboard-accessible splitters with persistence; hand-rolling this well is a week of edge cases for 5 kB. |
| Waveforms | **Keep `lib/peaks.ts`** | It already decodes real audio and caches per URL. `wavesurfer.js` would duplicate it, add a plugin system, and pull the whole buffer per track. |
| Timeline | **Keep custom** | The phrase geometry is server-owned and read-only; no timeline library models "a fixed slot with a fit ratio". `dnd-timeline`/`react-timeline-editor` would imply retiming we cannot do. |
| Video playback | **Keep native `<video>`** | Same-origin files, no HLS, no DRM. |
| Uploads | **Keep native drop + input** | `react-dropzone` buys nothing here; the existing dropzone is 20 lines. |
| Animation | **Remove `motion`**; use CSS transitions | It is declared and never imported. The app's motion language is already CSS easing tokens. |
| Data fetching | **Do not add TanStack Query** | One polled resource per screen with a bespoke cancel/stale model. A cache library would be re-learned by the next maintainer for no gain. Revisit only if the app grows multi-screen shared state. |
| Global state | **Do not add Zustand/Redux** | State is per-project and cohesive; extract hooks instead of a store. |
| Validation | **Do not add Zod** | Same repo, typed client, server already validates. Bundle cost, no safety gain. |
| Icons | **Keep Phosphor** | Already used consistently. |
| Toasts | **Build ~40 lines** | Keeps the console styling; `sonner` would import a second visual language. |
| Class merging | `clsx` + `tailwind-merge` **only if** we build a variant API; otherwise keep `cx` | Avoid a dependency until a component system needs it. |
| Testing | **Adopt Playwright** (already a devDependency, unused) | Screenshot + smoke coverage for a pure-UI refactor with no backend risk. |

**Remove from `package.json`:** `motion`, `@tauri-apps/api` (the JS package — the plugin-dialog one stays). Both are unused. **[verified]**

---

## 10. Proposed landing page (`/welcome`)

Shown on first visit (`videotrans.seenWelcome`), always reachable from the nav rail. **Not** shown on every Tauri launch — a desktop app that opens on a marketing page is hostile. In Colab/Kaggle/Docker, a fresh browser profile means a fresh visit, so those users do get it first — which is the point.

```
┌──────────────────────────────────────────────────────────────────────┐
│  wordmark        How it works   Languages   Privacy      [Open studio]│
├──────────────────────────────────────────────────────────────────────┤
│  HERO                                                                │
│  "Dub a video into Indian languages, in the speaker's own voice."    │
│  Sub: offline · no account · no per-minute cost                      │
│  [Open the studio]  [See how it works ↓]                             │
│  visual: layered waveform/face-reel motif, CSS/SVG only              │
├──────────────────────────────────────────────────────────────────────┤
│  WHAT IT PRODUCES      6 cards: dub video · dub audio · subtitled    │
│                        video · translated subtitles · source subs ·  │
│                        voice-over                                    │
├──────────────────────────────────────────────────────────────────────┤
│  HOW IT WORKS          transcribe → translate → clone → lip-sync     │
│                        (real model names, real optional stages)      │
├──────────────────────────────────────────────────────────────────────┤
│  LANGUAGES             12 Indian (11 IndicF5 + Urdu), 16 more with   │
│                        the optional XTTS engine, S2 Pro optional     │
├──────────────────────────────────────────────────────────────────────┤
│  EDITING               phrase timeline, re-speak one line, re-roll,  │
│                        fit-to-slot, per-speaker voices, undo         │
├──────────────────────────────────────────────────────────────────────┤
│  PRIVACY               what stays on the machine, what can leave     │
│                        (one line of translated text, only if a       │
│                        hosted script model is chosen)                │
├──────────────────────────────────────────────────────────────────────┤
│  RUN IT WHERE YOU LIKE desktop · Docker · Colab · Kaggle             │
│                        requirements: Python 3.10, ffmpeg, ~7.5 GB    │
│                        models, GPU recommended, HF token for the     │
│                        gated voice model                             │
├──────────────────────────────────────────────────────────────────────┤
│  MEASURED              speaker similarity 0.878 · dub CER 0.158 over │
│                        21 clips (link to the table)                  │
├──────────────────────────────────────────────────────────────────────┤
│  FOOTER                licence, attributions, docs links, [Studio]   │
└──────────────────────────────────────────────────────────────────────┘
```

**Content rules:** every claim must map to a route or a module in this repo. No screenshots of other products. No external fonts, images or trackers — the page must render offline on a Colab VM.

**Assets:** do **not** ship `docs/media/demo.mp4` (5.9 MB, and `docs/media/README.md` reserves it) or the studio screenshots without your explicit approval. Build the hero from CSS/SVG, and if you want a product shot, capture a fresh one from the new UI at the end of phase 3.

---

## 11. Proposed studio navigation and page structure

```
┌────┬────────────────────────────────────────────────────────────────────┐
│    │  project name (editable) · Hindi ← English · ● Rendering 45%        │
│  ▣ ├──────────────┬──────────────────────────────────┬──────────────────┤
│  ▤ │ MEDIA        │            VIEWER                │ INSPECTOR        │
│  ▥ │ import       │                                  │ ┌ Source ──────┐ │
│  ⚙ │ ─────────    │        <video>                   │ │ Voice        │ │
│    │ clip         │                                  │ │ Soundtrack   │ │
│    │ outputs      │  ▶ 00:00:12 / 00:00:46   Source  │ │ Output       │ │
│    │              ├──────────────────────────────────┤ └──────────────┘ │
│    │              │  [Render dub video]  stage · 45% │  (tabbed)        │
│    │              ├──────────────────────────────────┴──────────────────┤
│    │              │  Timeline │ Dialogue │ Speakers │ Report            │
│    │              │  ┌ ruler ────────────────────────────────────────┐  │
│    │              │  │ V1  ▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓ │  │
│    │              │  │ A1  ▁▂▅▇▅▂▁ (reference)                       │  │
│    │              │  │ A2  ▁▃▅▇▅▃▁ phrase blocks, fit stripes        │  │
│    │              │  └───────────────────────────────────────────────┘  │
│    │              │  ▔▔▔▔ drag to resize ▔▔▔▔▔▔▔▔▔▔▔▔▔▔▔▔▔▔▔▔▔▔▔▔▔▔▔  │
├────┴──────────────┴────────────────────────────────────────────────────┤
│ ● Render complete · 0 jobs · 4 saved                          v0.1.0    │
└─────────────────────────────────────────────────────────────────────────┘
```

**Rail (56px):** Projects · Studio · Models · Settings · About. Icons with labels on hover and at ≥1280px.

**Pages** stay Media / Edit / Deliver (the Resolve model is right), but the bottom dock becomes the real workspace:

| Dock tab | Contents | Endpoint |
|---|---|---|
| **Timeline** | Ruler, V1/A1/A2, PROC (only while rendering), fit stripes + legend | existing |
| **Dialogue** | Every phrase as a row: speaker chip, source line, editable translation, fit meter, play, re-roll, cut. Selection syncs with the timeline and the inspector | `/segments`, `/segments/{i}`, `/undo` |
| **Speakers** | Current panel, promoted out of the inspector, with reference player and per-speaker re-clone | `/speakers*`, `/reference` |
| **Files** | Every file the run left on disk, grouped (deliverables, dialogue, stems, references, source, text exports), with size and duration, a play button for audio, a download for each. Text exports are marked "generated on request" because nothing is stored | `/artifacts`, `/source`, `/export/{name}` |
| **Report** | Run summary: stage states, warnings, overlap, per-speaker verification, models, artifacts | `/summary`, `/stages`, `/artifact` |

**Inspector tabs:** Source (language, trim) · Voice (target language, engine availability, reference window) · Soundtrack (preserve, LUFS, duck, bed) · Output (kind, subtitle language, naming, save folder). Progressive disclosure: only the active tab's controls render, and each tab header carries a one-line summary ("Hindi · cloned from 8.4s").

**Primary action bar** under the viewer: one button whose label and behaviour are the four states the code already computes (`render` / `switch` / `rerender` / `current`), with the progress percentage beside it. It stops being a control you have to scroll to find.

**Deliver page:** output cards (poster, kind, language, play/download/reveal), export list, and the Report tab. The five readouts (voice match, A/V drift, filed path, dialogue coverage, subtitle mode) move to the card, not the inspector.

---

## 12. Advanced editing workspace (proposed)

```
┌──────────────────────────── Dialogue ─────────────────────────────────┐
│  filter: [all speakers ▾]  [problems only]       42 phrases · 3 flagged │
├───────────────────────────────────────────────────────────────────────┤
│ ▸ 01  SPK_00  ●  0:02.4 – 0:05.8   fits                              │
│      हमारे देश में हर साल यह त्योहार मनाया जाता है            ▶  ↻  ✂  │
│      Every year this festival is celebrated in our country            │
├───────────────────────────────────────────────────────────────────────┤
│ ▾ 02  SPK_01  ▲  0:05.9 – 0:08.2   tight  (1.06×)                    │
│      ┌─────────────────────────────────────────────────────────────┐  │
│      │ और यह बहुत खास होता है                                      │  │
│      └─────────────────────────────────────────────────────────────┘  │
│      spoken 2.44s / slot 2.30s   seed 41822                          │
│      [Re-speak] [New take] [Fit to slot] [Play] [Cut] [Undo]         │
├───────────────────────────────────────────────────────────────────────┤
│ ▸ 03  SPK_00  ●  0:08.4 – 0:11.0   silent (cut)                      │
└───────────────────────────────────────────────────────────────────────┘
```

- **Every phrase visible at once** — read the script, find the bad line, fix it.
- **Fit is a meter with a legend** (`fits` / `tight` / `overruns` / `silent`), not a 2px stripe.
- **Inline edit** with `Enter` to re-speak, `Esc` to cancel, `⌘Z` to undo — the shortcuts already exist.
- **Selection is shared** across Dialogue ↔ Timeline ↔ Inspector ↔ viewer playhead.
- **"Problems only"** filter sorts by fit ratio — the highest-value editing affordance and pure client-side.
- **A/B a take:** the server keeps one previous take; the UI can offer "compare with previous" by keeping the old audio URL until the next edit. No new endpoint.

**Explicitly out of scope** (would need new endpoints): dragging a phrase, changing its slot, splitting/merging, per-phrase speaker reassignment, unlimited take history. The UI will not render controls for these.

---

## 13. Feature-preservation matrix

Every row: no backend change; verification is the same in all rows (typecheck + build + the phase's manual script + `scripts/selftest.py` against a live engine).

| Feature | Current UI | API | New UI | Backend change | Preserved by |
|---|---|---|---|---|---|
| Project list/open/delete | Home grid | `/videos/` | Projects page, same rows | none | Same calls; same empty/offline states |
| New project + name | Home dialog | — | Same dialog, in Projects | none | `?name=` handoff unchanged |
| First-run setup | Setup page | `/api/settings/engines` | Setup inside the shell, with readiness summary | none | Same save payload |
| Model downloads | Setup | `/api/models*` | Setup + Settings, shared component | none | Same polling |
| Readiness | Setup | `/api/readiness` | Setup hero + Report | none | Same payload rendered |
| Script model | Setup/Settings | `/api/settings/llm*` | Settings → AI | none | Same provider/test flow |
| Advanced + sweep | Settings | `/api/settings/advanced` | Settings → Advanced | none | Same fields, generated from tunables |
| Import clip | Media pool | — | Media pool (larger dropzone) | none | Same 200 MB guard |
| Trim | Inspector | query params | Source tab + ruler handles | none | Same numbers |
| Music bed / LUFS / duck | Inspector | query params | Soundtrack tab | none | Same params |
| 6 output kinds | Inspector list | `kind` | Output tab cards | none | Same values |
| Language + availability | Inspector | `/languages` | Voice/Output tabs with badge | none | Same gating message |
| Render + progress + cancel | Inspector, PROC, status bar | `/process_video/`, `/status`, `/cancel` | Action bar + dock + status | none | Same polling and stage table |
| Viewer/transport | Viewer | — | Same, plus larger default | none | Space/Home kept |
| Timeline geometry | Timeline | — | Same maths, resizable, legend | none | `peaks.ts` untouched |
| Phrase edit / re-roll / audition | Inspector | `/segments*` | Dialogue panel + inspector | none | Same calls |
| Cut/copy/paste/undo | Inspector + keys | `DELETE`, `/undo` | Dialogue row actions + keys | none | Same one-step undo |
| Fit to slot | Inspector | `/segments/{i}/fit` | Dialogue row, when enabled | none | Gated on `health.script_intelligence` |
| Speakers / re-clone / rename | Inspector | `/speakers*` | Dock → Speakers | none | Same scoped picker |
| Reference window (global) | Inspector | `/reference*` | Voice tab | none | Same "re-speaks everything" warning |
| Re-render picture | Inspector | `/rerender` | Action bar state | none | Same stale flag |
| Render from source | Inspector confirm | `/process_video/` | Same confirmation, clearer copy | none | Same destructive warning |
| Naming + save folder | Modal | `PATCH /jobs/{id}` | Post-render card in Deliver | none | Native picker kept |
| Outputs list | Media pool | `/projects/{pid}/outputs` | Media pool + Deliver cards | none | Same open behaviour |
| Downloads / reveal | Footer | `/video`, `/audio`, `/reveal` | Deliver card | none | Same URLs |
| 5 exports | Deliver | `/export/{kind}` | Deliver | none | Same links |
| Result readouts | Deliver | `/status` | Deliver card + Report | none | Same fields |
| Voice-over | Inspector | `/voiceover/` | Output tab → Voice-over mode | none | Same script field |
| Settings | Drawer | several | Drawer, same 6 sections | none | Same handlers |
| Status bar | Bottom | `/api/health` | Same, plus render state | none | Same data |
| Keyboard | global | — | Same set, documented in a shortcuts sheet | none | Manual key test |
| Native picker | Modal | Tauri plugin | Same | none | Test in the desktop build |

**New UI-only additions (no API):** landing page, dock tabs, dialogue list, fit legend, problems filter, Report tab, shortcuts sheet, theme for landing.

---

## 14. Compatibility strategy (Colab · Kaggle · Tauri · Docker · local)

1. **Build once, commit `web/`.** Same workflow as today: `npm run build` writes `../../web`; `run.sh` rebuilds when sources are newer; CI verifies.
2. **No new runtime inputs.** No `VITE_*` variables, no absolute API base, no `window.location.origin` assumptions. Everything stays relative — this is what makes Colab's port proxy and Kaggle's tunnel work unchanged.
3. **No external requests.** Fonts stay local woff2 subsets; the landing uses CSS/SVG; no analytics, no CDN, no Google Fonts. This is also a privacy claim in the product copy.
4. **Router.** Keep `createBrowserRouter` with `basename: "/app"`; the FastAPI SPA fallback already serves any path. Adding `/welcome` needs no server change.
5. **Tauri.** `frontendDist` is the splash, and the shell navigates to `/app` after boot. To keep a desktop launch fast, the shell should open `/app/projects`; the landing stays reachable from the rail. This is a one-line change in the Rust shell — flagged, not done in the UI-only phases.
6. **Cold start.** The landing must be first-paint-light: no video autoplay, no large images, no blocking fetches. Everything it shows is static.
7. **Colab/Kaggle first impression.** Today: Models page. After: landing → (Models if unconfigured) → Projects. Ordering must be preserved exactly, or a first-time Colab user loses the setup path.

---

## 15. Risks and breaking changes

| # | Risk | Severity | Mitigation |
|---|---|---|---|
| 1 | **CI gate is already red** (`web/ matches the source`) and any UI commit inherits it | High | Phase 0: rebuild `web/` on a Linux x64 runner (or normalise the 2 `oklab()` literals before diffing). JS output is byte-identical; only CSS float formatting drifts. |
| 2 | Committed build drifts from source after a partial refactor | High | Always commit `web/` in the same commit as `src/`; CI already fails otherwise |
| 3 | 1,852-line `Studio.tsx` rewritten in one pass loses behaviour | High | Strangler: extract components first (no visual change), verify, then restyle |
| 4 | A UI that implies retiming/splitting phrases promises what the engine cannot do | Medium | Editor design in §12 is selection + text + take only; no drag of phrase geometry |
| 5 | Landing page shown on every desktop launch | Medium | localStorage flag; Tauri opens `/projects` |
| 6 | Contrast/typography changes break the dense NLE feel or overflow panels | Medium | Token-driven sizes; verify at 1280×720, 1440×900, 1920×1080 |
| 7 | Radix/panels add bundle weight | Low | 6 primitives + 5 kB; measure before/after (current 132 kB gzip) |
| 8 | Keyboard shortcuts collide with new inputs | Low | Keep the existing "ignore while focused in a control" guard |
| 9 | Landing copy overclaims (languages, features) | Medium | Copy restricted to `languages.py`, `OUTPUTS`, `EXPORTS`, `readiness.features` |
| 10 | `docs/media` assets are licence-restricted | Medium | Do not ship them in `web/`; author supplies approved art or we use CSS/SVG |
| 11 | No frontend regression tests exist | Medium | Playwright smoke + screenshots against a mocked API (phase 1 onward) |

**Unchanged by this project (explicitly):** every route, every request/response shape, the job store, `project.json`, the pipeline, the notebooks, the Dockerfile, `run.sh`, `web/`'s serving path, and the Tauri capability set.

---

## 16. Phased roadmap

Each phase is independently shippable, reversible, and ends with: `tsc -b` clean, `npm run build`, `web/` committed, manual script from `docs/TESTING.md` passed.

### Phase 0 — Foundation (no visual change)
- Fix the CI build gate (rebuild on Linux x64; or normalise `oklab()` in the diff).
- Remove `motion` and the unused `@tauri-apps/api`.
- Add `styles/tokens.css`: one semantic scale (space, radius, type 11/12/13/15/20/28, contrast-fixed text ramp: `mute ≥ 4.5:1`).
- Add `ui/` primitives wrapping the existing console vocabulary (Button, IconButton, Field, Select, Toggle, Slider, Tabs, Dialog, Tooltip, Badge, Meter, Progress, Split, Toolbar).
- Add `ErrorBoundary`, `ToastHost`, `format.ts`.
- **Exit:** identical screenshots at 1440×900, green CI.

### Phase 1 — Landing + first run + Projects
- `/welcome` with the §10 sections; localStorage gate; rail entry; Tauri opens `/projects`.
- Projects page restyled on the new primitives; offline/empty/loading states.
- Setup page: real empty/error states, readiness summary, model cards.
- **Exit:** Colab path works end to end (landing → setup → projects), no external requests.

### Phase 2 — Studio shell (structure only)
- Extract `StudioPage`, Media, Viewer, Inspector, Dock, Actions from `Studio.tsx`; one `useJob` hook; no behaviour change.
- Nav rail, resizable panes, tabbed inspector, persistent action bar, status bar.
- **Exit:** every feature in §5 works; screenshots differ only in chrome.

### Phase 3 — Editing workspace
- Dock tabs: Timeline / Dialogue / Speakers / Report.
- Dialogue list with fit meters, problems filter, inline edit, per-row actions, shared selection.
- Timeline: resizable height, fit legend, selection sync, PROC only while rendering.
- Shortcuts sheet.
- **Exit:** §6 operations all verified one by one against a live engine.

### Phase 4 — Deliver / Results
- Output cards, exports, naming + save folder, downloads/reveal.
- Report tab using `/summary`, `/stages`, `/artifact` (already built, never surfaced).
- **Exit:** all 6 output kinds + 5 exports + voice-over verified.

### Phase 5 — Settings, responsive, accessibility
- Settings drawer rebuilt; Advanced generated from tunables; storage/sweep.
- Breakpoints: ≥1440 full, 1100–1440 condensed, <1100 stacked (rail collapses, dock becomes tabs).
- Contrast and focus audit; keyboard-only pass; `aria-live` for progress.
- **Exit:** Lighthouse a11y ≥ 95 on the landing and projects; axe clean on the studio.

### Phase 6 — Regression net and polish
- Playwright: 8 smoke specs (landing, projects empty/list, import, render-progress, phrase edit, speakers, deliver, settings) with a mocked API; screenshot baselines.
- Optional CI job for the smoke suite.
- Update `docs/TESTING.md` and `README` screenshots (with your approval on media).

---

## 17. Test strategy for a UI-only change

| Layer | What | When |
|---|---|---|
| Types + build | `npx tsc -b --force && npx vite build` | every commit (already in CI) |
| Build artefact | `web/` matches source | every commit (needs the phase-0 fix) |
| Component smoke | Playwright, API mocked with `page.route`, 8 specs | every PR after phase 1 |
| Visual | Playwright screenshots at 3 widths per route | local + review, not a hard gate at first |
| Behaviour | Manual script: `docs/TESTING.md` Parts 1–8 | end of each phase |
| Engine contract | `scripts/selftest.py` against a live engine (136 checks) | before merging to `main` |
| Real render | `scripts/selftest.py clip.mp4` (one full dub + edit + export) | before the final hand-off |

The point of the Playwright layer is that a pure-frontend refactor has **no engine tests to catch it** — the existing 30 unittest modules and the selftest cover the API, not the interface.

---

## 18. Decisions I need from you

1. **Landing vs desktop:** should the desktop app open on the landing page on first launch only, or never? (I recommend: first launch only, and always reachable from the rail.)
2. **Light mode:** keep the studio dark-only (NLE convention, and colour judgment needs a fixed surround) and give the landing a light/dark pair — or make everything dual-theme? (I recommend the first.)
3. **Type size:** raising the base from 10–11px to 12–13px makes the inspector taller. Are you willing to trade ~15% more scrolling for legibility? (I recommend yes.)
4. **Media:** may the landing use the existing `docs/media` screenshots/demo, or should I build CSS/SVG visuals and capture fresh screenshots after phase 3? (`docs/media/README.md` reserves them; I recommend fresh captures.)
5. **Scope of the edit upgrade:** confirm that "edit" means *better access to the operations that exist* (dialogue list, fit meters, A/B take, shared selection) and **not** retiming/splitting phrases, which would require new endpoints.
6. **Playwright in CI:** is a browser-download job acceptable, or should the smoke suite stay local?

---

## 19. Verified vs assumed

**Verified in this checkout:** stack versions; file sizes and line counts; 45 routes; 5 unused client functions; `web/` is committed and served at `/app`; the CI failure and its cause; the 2 `oklab()` literals that differ; contrast ratios; fixed grid columns and absence of console media queries; the dead dependencies; the 12+16 language split; the 6 output kinds and 5 exports; the phrase model and the absence of retiming endpoints; the Setup page's blank error state and wrong active tab.

**Assumed, needs confirming:** that the committed `web/` was built on macOS (inferred from the platform-specific rounding); that Playwright was intended for tests rather than left over; that Colab users currently see the Models page first (true from the code path, not observed on a live Colab session); that the author owns the rights to reuse `docs/media` (the README says otherwise, so I have not used it).

---

## 20. Implementation status (phases 1–4 landed)

This section was added after the audit was approved and the first four phases
were built. It records what actually shipped, where it differs from the plan
above, and what is still open.

### What is built

| Phase | Delivered |
| --- | --- |
| 0 | 5 dead packages removed, 6 added (Radix ×4, Phosphor, Playwright); `npm run build` now stamps `web/build.json` with the source commit; CI builds the studio and fails if `web/` has drifted from `src/` |
| 1 | `src/index.css` rewritten: a `@theme`-based token set for both palettes, accessible text pairs, a dark media `color-scheme`; `src/app/shell/theme.ts` reads and writes the preference |
| 2 | `src/ui/`: `Button`, `Dialog`, `Toast`, `Tooltip`, `Display`, `Tabs` |
| 3 | `src/app/shell/NavRail.tsx` (64px rail: Projects, Studio, Models, About + Settings), `src/app/router.tsx`, new `main.tsx`; `console.tsx` reduced to `Tool`, `Lamp`, `Panel` |
| 4 | `/welcome` landing page (`src/features/landing/`), first-run redirect, About entry, light/dark toggle |
| 5 | Projects page: cards with state, search, delete-with-confirmation, new-project dialog |
| 6 | Studio: MediaPool, Viewer, ActionBar, Inspector (Source · Voice · Sound · Output), dock (Timeline · Dialogue · Speakers · Report), responsive stacking under 1100px |
| 7 | Setup page refactored onto the new shell and tokens; `ScriptModel` restyled for paper |

### Where the plan changed, and why

- **The studio stayed dark-only; only paper follows the OS theme.** The audit
  recommended this and the implementation confirmed it: a video frame needs a
  fixed surround, and the rail and viewer chrome were never meant to invert.
- **The inspector is four tabs, not one long scroll.** Source, Voice, Sound and
  Output map onto the existing request fields exactly, so nothing was invented
  to fill them.
- **Phrase actions moved inline.** Stacked 26px buttons at the far right of a
  full-width dock were 1,100px from the text they act on. They now sit on the
  meter row, where the eye already is.
- **"Render" is not disabled when there is nothing to render.** It becomes
  "Import a clip", because a greyed-out primary action explains nothing.
- **Landing and Setup are lazy routes.** The first paint for a returning user
  dropped from a single 700 kB bundle to a 615 kB one, with the landing page in
  its own 72 kB chunk — worth having when the engine is behind a tunnel.
- **Below 1180px the studio's regions take turns.** Stacking the viewer, the
  media pool, the inspector and the dock made a page three screens long with
  the editor at the bottom. A segmented control (Media · Inspector · Panels)
  shows one at a time under a fixed viewer, so the dock is never a scroll away.
- **No screenshot or video assets were added to the landing page.** `docs/media`
  is reserved by its own README, so the hero uses a CSS-drawn studio preview
  (`StudioPreview.tsx`) that cannot drift from the real interface.

### Verification

- `npx tsc -b --force` clean; `npm run build` clean (615 kB main, 72 kB landing,
  58 kB CSS).
- 28 Playwright tests, ~65s, against `e2e/mock-api.mjs`: first run and routing,
  projects and search and delete, import → render → phrase list, phrase rewrite,
  re-roll, fit and cut, the problems filter, inspector tabs, page presets,
  models page, and horizontal overflow at 900px and 390px.
- The production bundle was served and driven through `/welcome` and
  `/studio?job=…` with no console errors.

### Polish pass

- **Status colour on paper.** `Badge` and `Meter` are written against the
  console's token names (`--color-c-*`), so on the projects and models pages
  they rendered mint-on-cream and failed contrast. The `.paper` scope now maps
  those names onto the paper palette, which fixes every chip and the failed
  project's error text in one place rather than per call site.
- **The timeline reads as a timeline.** The pipeline stage strip only takes a
  row while a run is in flight — afterwards it repeated what the report says.
  The source lane names the open project, and the phrase blocks and waveform
  now land inside the ruler instead of piling up past its right edge.
- **The waveform is decoded, not invented.** `lib/peaks.ts` fetches the served
  audio and reduces it to peak buckets in the browser, so no endpoint was
  needed. The landing page keeps its stylised waveform, because there it
  illustrates a claim rather than measuring a file.
- **A phone-width studio was clipping, not reflowing.** The console hides its
  overflow, so the header tabs, the action row and the dock tabs were simply
  cut off at 390px while the page itself never scrolled — which is why the
  overflow test passed. The wordmark and section name now step aside under
  `sm`, the action row wraps, the dock tabs scroll, and the report panel is
  bounded so it scrolls instead of running under the status bar. The test now
  measures the studio's own `scrollWidth`, not just the document's.
- **The suite no longer depends on local state.** It uploaded
  `e2e/fixture.wav`, which `*.wav` has always excluded, so a fresh clone could
  not run it; the clip is written at run time. The mock is one process with one
  mutable demo project, and the tests were running in parallel against it, so a
  phrase cut in one test was already cut in the next — hence the flaky phrase
  editor. The mock grew `/__reset`, every test calls it, and workers are
  serialised.

### Still open

- A real render on a machine with the voice model. The browser suite proves the
  interface, not the pipeline; `scripts/selftest.py` remains the pipeline check.
- Phase 5's optional extras (keyboard map beyond space/undo, A/B take compare,
  subtitle preview overlay) are specified in §12 but not built.
