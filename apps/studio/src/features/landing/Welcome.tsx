/* ===========================================================================
   Welcome — the first screen.

   Shown once per browser profile (a fresh Colab or Kaggle session counts as a
   new profile), then reachable from the rail. It is a real page, not a splash:
   everything it claims maps to a module in this repository.

   No network requests. No webfonts beyond the bundled subsets. No images. The
   whole page is type, CSS and one SVG-ish diagram, so it renders on an offline
   VM and on a machine that has never seen the internet.
   =========================================================================== */

import { Link, useNavigate } from "react-router-dom";
import {
  ArrowRight, Check, Sun, Moon, FilmStrip, Waveform, Subtitles, Translate,
  MicrophoneStage, ShieldCheck, Terminal, Cloud, Cube, Sparkle, Scissors,
  Users, Gauge, PlayCircle, ClockCounterClockwise, Laptop, Globe,
  CaretDown,
} from "@phosphor-icons/react";
import { Button } from "@/ui/Button";
import { Mark } from "@/components/console";
import { StudioPreview } from "./StudioPreview";
import { useTheme, markWelcomeSeen } from "@/app/shell/theme";
import { cx } from "@/lib/cx";

const OUTPUTS = [
  {
    icon: FilmStrip, title: "Dub video",
    line: "The same person saying the same thing in another language, with the mouth re-synced to match.",
  },
  {
    icon: Waveform, title: "Dub audio only",
    line: "The cloned voice without lip sync — for a speaker who is off camera.",
  },
  {
    icon: Subtitles, title: "Subtitled video",
    line: "Your video back with translated subtitles drawn on, timed to the dialogue. No voice cloning.",
  },
  {
    icon: Translate, title: "Translated subtitles",
    line: "An .srt or .vtt on its own, to use in another editor.",
  },
  {
    icon: PlayCircle, title: "Subtitles, source language",
    line: "Transcribe only. The fastest thing the pipeline does.",
  },
  {
    icon: MicrophoneStage, title: "Voice-over",
    line: "Type a script and hear it in the voice of a clip you supply.",
  },
];

const STEPS = [
  {
    n: "01", title: "Transcribe", model: "faster-whisper large-v3",
    line: "Words with timestamps, gated by voice activity so silence is never heard as speech.",
  },
  {
    n: "02", title: "Translate", model: "NLLB-200 distilled 600M",
    line: "One segment at a time, with code-switching repaired afterwards.",
  },
  {
    n: "03", title: "Clone and speak", model: "IndicF5 + vocos",
    line: "Each speaker is cloned from their own 6–12 second window and speaks their own lines.",
  },
  {
    n: "04", title: "Re-sync the lips", model: "Wav2Lip + s3fd",
    line: "The mouth region only, composited back with a feathered mask.",
  },
];

const INDIAN = [
  "Hindi", "Marathi", "Bengali", "Tamil", "Telugu", "Kannada",
  "Gujarati", "Malayalam", "Punjabi", "Odia", "Assamese", "Urdu",
];

const FOREIGN = [
  "English", "Spanish", "French", "German", "Italian", "Portuguese",
  "Polish", "Turkish", "Russian", "Dutch", "Czech", "Arabic",
  "Chinese", "Japanese", "Hungarian", "Korean",
];

const EDITING = [
  { icon: Users, title: "Every phrase, visible",
    line: "The whole script in one list with speaker, source line and translated line — not one phrase at a time." },
  { icon: Gauge, title: "Fit at a glance",
    line: "A meter shows how much of each slot the current take occupies, and a filter finds only the ones that overrun." },
  { icon: Sparkle, title: "Re-speak one line",
    line: "Change the words, or re-roll the delivery with a new seed. The rest come from a per-phrase cache." },
  { icon: Scissors, title: "Cut, copy, paste",
    line: "Silence a phrase and keep its words, or move a line — words and delivery travel together." },
  { icon: ClockCounterClockwise, title: "Undo a take",
    line: "The previous take is restored byte for byte, so a bad re-roll is never final." },
  { icon: MicrophoneStage, title: "Per-speaker voices",
    line: "Each actor is cloned from their own cleanest window; a bad clone is named rather than hidden." },
];

const DEPLOY = [
  { icon: Laptop, title: "Desktop", cmd: "./run.sh", line: "The studio as a native window. macOS and Linux." },
  { icon: Cube, title: "Docker", cmd: "docker compose up --build", line: "A CUDA 12.4 image with the whole pipeline." },
  { icon: Cloud, title: "Colab", cmd: "deploy/notebooks/colab.ipynb", line: "A free T4, opened through Colab's port proxy." },
  { icon: Terminal, title: "Kaggle", cmd: "deploy/notebooks/kaggle.ipynb", line: "A free GPU through a Cloudflare quick tunnel." },
];

function Section({
  id, eyebrow, title, lead, children, className,
}: {
  id?: string; eyebrow: string; title: string; lead?: string;
  children: React.ReactNode; className?: string;
}) {
  return (
    <section id={id} className={cx("landing-section", className)}>
      <div className="landing-wrap">
        <div className="max-w-[62ch]">
          <p className="text-[11.5px] font-semibold uppercase tracking-[0.16em] text-accent">{eyebrow}</p>
          <h2 className="mt-3 text-[clamp(24px,3.4vw,38px)] font-semibold leading-[1.1] text-ink">{title}</h2>
          {lead && <p className="mt-4 text-[15px] leading-relaxed text-ink-2">{lead}</p>}
        </div>
        <div className="mt-10">{children}</div>
      </div>
    </section>
  );
}

export default function Welcome() {
  const navigate = useNavigate();
  const { theme, toggle } = useTheme();

  function enter() {
    markWelcomeSeen();
    navigate("/");
  }

  return (
    <div className="paper" data-testid="welcome">
      {/* ---------------- nav ---------------- */}
      <header className="sticky top-0 z-30 border-b border-line/70 bg-paper/85 backdrop-blur-md">
        <div className="landing-wrap flex h-16 items-center gap-6">
          <span className="flex items-center gap-2 text-ink">
            <Mark />
            <span className="text-[12px] font-semibold tracking-[0.16em]">VIDEOTRANS</span>
          </span>

          <nav className="hidden items-center gap-1 md:flex" aria-label="Sections">
            {[
              ["How it works", "#how"],
              ["Languages", "#languages"],
              ["Editing", "#editing"],
              ["Privacy", "#privacy"],
              ["Deploy", "#deploy"],
            ].map(([label, href]) => (
              <a
                key={href}
                href={href}
                className="rounded-full px-3 py-1.5 text-[13px] text-ink-2 transition-colors hover:bg-surface-2 hover:text-ink"
              >
                {label}
              </a>
            ))}
          </nav>

          <div className="ml-auto flex items-center gap-2">
            <button
              type="button"
              onClick={toggle}
              aria-label={theme === "dark" ? "Switch to light theme" : "Switch to dark theme"}
              className="grid size-9 place-items-center rounded-full border border-line text-ink-2 transition-colors hover:bg-surface-2 hover:text-ink"
            >
              {theme === "dark" ? <Sun size={15} /> : <Moon size={15} />}
            </button>
            <Button variant="primary" size="sm" onClick={enter} data-testid="welcome-enter">
              Open the studio <ArrowRight size={14} weight="bold" />
            </Button>
          </div>
        </div>
      </header>

      {/* ---------------- hero ---------------- */}
      <section className="relative overflow-hidden">
        <div className="hero-wash" />
        <div className="hero-grid" />
        <div className="landing-wrap relative pb-8 pt-[clamp(48px,8vw,104px)]">
          <div className="grid items-center gap-12 lg:grid-cols-[minmax(0,1fr)_minmax(0,1.05fr)]">
            <div>
              <span className="inline-flex items-center gap-2 rounded-full border border-line bg-surface px-3 py-1 text-[12px] text-ink-2">
                <ShieldCheck size={14} className="text-ok" />
                100% offline · no account · no per-minute cost
              </span>

              <h1 className="mt-6 text-[clamp(34px,5.2vw,60px)] font-semibold leading-[1.02] tracking-[-0.035em] text-ink">
                Dub a video into Indian languages, in the speaker&rsquo;s own voice.
              </h1>

              <p className="mt-6 max-w-[54ch] text-[16px] leading-relaxed text-ink-2">
                Point VideoTrans at a talking-head clip, choose a language, and get
                the same person saying the same thing — cloned from their own voice,
                with their lips re-synced. Nothing is uploaded.
              </p>

              <div className="mt-8 flex flex-wrap items-center gap-3">
                <Button variant="primary" size="lg" onClick={enter} trailing={<ArrowRight size={16} weight="bold" />}>
                  Open the studio
                </Button>
                <a
                  href="#how"
                  className="inline-flex h-12 items-center gap-2 rounded-full border border-line px-5 text-[15px] font-medium text-ink transition-colors hover:bg-surface-2"
                >
                  See how it works <CaretDown size={14} />
                </a>
              </div>

              <dl className="mt-10 grid max-w-[520px] grid-cols-2 gap-x-8 gap-y-4 sm:grid-cols-4">
                {[
                  ["12", "Indian languages"],
                  ["6", "output types"],
                  ["4", "local models"],
                  ["0", "bytes uploaded"],
                ].map(([n, label]) => (
                  <div key={label}>
                    <dt className="text-[24px] font-semibold leading-none tracking-tight text-ink">{n}</dt>
                    <dd className="mt-1 text-[12px] leading-snug text-ink-3">{label}</dd>
                  </div>
                ))}
              </dl>
            </div>

            <StudioPreview className="lg:-mr-6" />
          </div>
        </div>
      </section>

      {/* ---------------- outputs ---------------- */}
      <Section
        id="outputs"
        eyebrow="What it produces"
        title="One pipeline, six ways to finish"
        lead="Every output below is the same four models stopped at a different stage, so a subtitle pass costs seconds rather than minutes."
      >
        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
          {OUTPUTS.map((o) => (
            <article key={o.title} className="paper-card group p-5 transition-colors hover:border-line-2">
              <o.icon size={20} className="text-accent" />
              <h3 className="mt-4 text-[15px] font-semibold text-ink">{o.title}</h3>
              <p className="mt-2 text-[13px] leading-relaxed text-ink-2">{o.line}</p>
            </article>
          ))}
        </div>
      </Section>

      {/* ---------------- how ---------------- */}
      <div className="border-y border-line bg-surface/60">
        <Section
          id="how"
          eyebrow="How it works"
          title="Four models, each handing the next what it needs"
          lead="All four run on your machine. A GPU is the difference between a render taking under a minute and taking several; nothing else changes."
        >
          <ol className="grid gap-4 md:grid-cols-2 lg:grid-cols-4">
            {STEPS.map((s, i) => (
              <li key={s.n} className="relative rounded-[var(--radius-core)] border border-line bg-surface p-5">
                <span className="tnum text-[11px] font-semibold tracking-[0.14em] text-accent">{s.n}</span>
                <h3 className="mt-3 text-[16px] font-semibold text-ink">{s.title}</h3>
                <p className="mt-1 text-[12px] font-medium text-ink-3">{s.model}</p>
                <p className="mt-3 text-[13px] leading-relaxed text-ink-2">{s.line}</p>
                {i < STEPS.length - 1 && (
                  <span className="absolute -right-2 top-1/2 hidden size-4 -translate-y-1/2 place-items-center rounded-full border border-line bg-paper text-ink-3 lg:grid">
                    <ArrowRight size={10} />
                  </span>
                )}
              </li>
            ))}
          </ol>

          <div className="mt-6 flex flex-wrap items-start gap-3 rounded-[var(--radius-core)] border border-line bg-surface-2/60 p-4">
            <span className="rounded-full border border-line bg-surface px-2 py-0.5 text-[11px] font-semibold uppercase tracking-[0.1em] text-ink-3">
              Optional
            </span>
            <p className="max-w-[78ch] text-[13px] leading-relaxed text-ink-2">
              <strong className="font-semibold text-ink">pyannote</strong> finds who spoke when, so each actor
              is cloned from their own voice. <strong className="font-semibold text-ink">Demucs</strong> keeps
              the film&rsquo;s music and sound effects under the new dialogue. Both are extras: without them a
              video still dubs, in one voice, over a replaced soundtrack — and the run report says which stage
              was skipped and why.
            </p>
          </div>
        </Section>
      </div>

      {/* ---------------- languages ---------------- */}
      <Section
        id="languages"
        eyebrow="Languages"
        title="Twelve Indian languages, sixteen more with an optional engine"
        lead="IndicF5 speaks the eleven natively; Urdu is translated to Devanagari and spoken as Hindi, which is the same spoken language. The rest need XTTS, an optional extra with a non-commercial licence."
      >
        <div className="grid gap-6 lg:grid-cols-[1.15fr_1fr]">
          <div className="paper-card p-5">
            <h3 className="text-[13px] font-semibold uppercase tracking-[0.12em] text-ink-3">
              Indian languages · built in
            </h3>
            <ul className="mt-4 flex flex-wrap gap-2">
              {INDIAN.map((l) => (
                <li key={l} className="rounded-full border border-line bg-surface-2 px-3 py-1 text-[13px] text-ink">
                  {l}
                </li>
              ))}
            </ul>
            <p className="mt-4 text-[12px] leading-relaxed text-ink-3">
              The voice model is gated: accept its licence on Hugging Face and put a read
              token in <code className="rounded bg-surface-2 px-1 py-0.5 font-mono text-[11px]">.env</code>.
              Without it, transcription, translation, subtitles and lip sync still work.
            </p>
          </div>

          <div className="paper-card p-5">
            <h3 className="flex items-center gap-2 text-[13px] font-semibold uppercase tracking-[0.12em] text-ink-3">
              With the optional XTTS engine
            </h3>
            <ul className="mt-4 flex flex-wrap gap-2">
              {FOREIGN.map((l) => (
                <li key={l} className="rounded-full border border-line px-3 py-1 text-[13px] text-ink-2">
                  {l}
                </li>
              ))}
            </ul>
            <p className="mt-4 text-[12px] leading-relaxed text-ink-3">
              Off by default. It is a large dependency tree under a non-commercial licence,
              so a standard install speaks the twelve Indian languages and no others.
            </p>
          </div>
        </div>
      </Section>

      {/* ---------------- editing ---------------- */}
      <div className="border-y border-line bg-surface/60">
        <Section
          id="editing"
          eyebrow="Editing"
          title="A studio, not a progress bar"
          lead="The finished dub reopens with its phrase timeline intact. Edit one line, re-speak one line, and the rest come from the cache."
        >
          <div className="grid gap-8 lg:grid-cols-[1fr_0.9fr]">
            <ul className="grid gap-4 sm:grid-cols-2">
              {EDITING.map((e) => (
                <li key={e.title}>
                  <e.icon size={17} className="text-accent" />
                  <h3 className="mt-2.5 text-[14px] font-semibold text-ink">{e.title}</h3>
                  <p className="mt-1.5 text-[13px] leading-relaxed text-ink-2">{e.line}</p>
                </li>
              ))}
            </ul>

            <div className="paper-card overflow-hidden">
              <div className="flex items-center gap-2 border-b border-line bg-surface-2/70 px-3 py-2">
                <span className="text-[10.5px] font-semibold uppercase tracking-[0.12em] text-ink-3">Dialogue</span>
                <span className="ml-auto text-[11px] text-ink-3">42 phrases · 3 flagged</span>
              </div>
              <ul className="divide-y divide-line">
                {[
                  { sp: "SPK_00", tone: "good", text: "हमारे देश में हर साल यह त्योहार मनाया जाता है", meta: "0:02.4 – 0:05.8 · fits" },
                  { sp: "SPK_01", tone: "warn", text: "और यह बहुत खास होता है", meta: "0:05.9 – 0:08.2 · tight 1.06×" },
                  { sp: "SPK_00", tone: "good", text: "लोग इसे बड़े उत्साह से मनाते हैं", meta: "0:08.4 – 0:11.0 · fits" },
                ].map((row) => (
                  <li key={row.text} className="px-3 py-3">
                    <div className="flex items-center gap-2 text-[10.5px] text-ink-3">
                      <span
                        className={cx(
                          "size-1.5 rounded-full",
                          row.tone === "warn" ? "bg-warn" : "bg-ok"
                        )}
                      />
                      <span className="font-semibold tracking-[0.06em]">{row.sp}</span>
                      <span className="ml-auto tnum">{row.meta}</span>
                    </div>
                    <p className="font-indic mt-1.5 text-[14px] leading-relaxed text-ink">{row.text}</p>
                  </li>
                ))}
              </ul>
              <div className="flex items-center gap-2 border-t border-line bg-surface-2/60 px-3 py-2 text-[11.5px] text-ink-3">
                <Check size={12} className="text-ok" /> Re-speak, re-roll, cut and undo — all per phrase
              </div>
            </div>
          </div>
        </Section>
      </div>

      {/* ---------------- privacy ---------------- */}
      <Section
        id="privacy"
        eyebrow="Privacy"
        title="Your footage does not leave the machine"
        lead="There is no database, no object store and no inference API in the pipeline. The engine listens on loopback only."
      >
        <div className="grid gap-4 md:grid-cols-2">
          <div className="paper-card p-5">
            <h3 className="flex items-center gap-2 text-[14px] font-semibold text-ink">
              <ShieldCheck size={16} className="text-ok" /> Stays here
            </h3>
            <ul className="mt-4 space-y-2.5 text-[13px] leading-relaxed text-ink-2">
              {["Video, audio and the cloned voice", "Transcripts and translations", "Every rendered file",
                "Model weights, once downloaded"].map((x) => (
                <li key={x} className="flex gap-2">
                  <Check size={14} className="mt-0.5 shrink-0 text-ok" /> {x}
                </li>
              ))}
            </ul>
          </div>
          <div className="paper-card p-5">
            <h3 className="flex items-center gap-2 text-[14px] font-semibold text-ink">
              <Globe size={16} className="text-warn" /> Can leave, only if you choose
            </h3>
            <ul className="mt-4 space-y-2.5 text-[13px] leading-relaxed text-ink-2">
              <li className="flex gap-2">
                <span className="mt-1.5 size-1.5 shrink-0 rounded-full bg-warn" />
                One line of already-translated text, and only when a hosted script model is
                selected instead of the local one.
              </li>
              <li className="flex gap-2">
                <span className="mt-1.5 size-1.5 shrink-0 rounded-full bg-warn" />
                A Hugging Face read token, used to download gated weights. It is never
                returned by the API.
              </li>
            </ul>
          </div>
        </div>
      </Section>

      {/* ---------------- deploy ---------------- */}
      <div className="border-y border-line bg-surface/60">
        <Section
          id="deploy"
          eyebrow="Run it where you like"
          title="A desktop app, a container, or a free GPU"
          lead="The same interface ships in every one of them, served by the engine at /app — no Node needed to run it."
        >
          <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
            {DEPLOY.map((d) => (
              <article key={d.title} className="paper-card p-5">
                <d.icon size={18} className="text-accent" />
                <h3 className="mt-3 text-[14px] font-semibold text-ink">{d.title}</h3>
                <code className="mt-2 block truncate rounded bg-surface-2 px-2 py-1.5 font-mono text-[11.5px] text-ink-2">
                  {d.cmd}
                </code>
                <p className="mt-2.5 text-[12.5px] leading-relaxed text-ink-3">{d.line}</p>
              </article>
            ))}
          </div>

          <div className="mt-8 grid gap-6 rounded-[var(--radius-core)] border border-line bg-surface p-5 md:grid-cols-2">
            <div>
              <h3 className="text-[13px] font-semibold uppercase tracking-[0.12em] text-ink-3">What it needs</h3>
              <ul className="mt-3 space-y-2 text-[13px] text-ink-2">
                {[
                  "Python 3.10 and ffmpeg",
                  "About 7.5 GB of model weights",
                  "A GPU strongly recommended for voice synthesis",
                  "A Hugging Face token for the gated voice model",
                  "Clips up to 200 MB, any number of speakers",
                ].map((x) => (
                  <li key={x} className="flex gap-2">
                    <Check size={13} className="mt-0.5 shrink-0 text-ink-3" /> {x}
                  </li>
                ))}
              </ul>
            </div>
            <div>
              <h3 className="text-[13px] font-semibold uppercase tracking-[0.12em] text-ink-3">Measured on 21 clips</h3>
              <table className="mt-3 w-full text-[13px]">
                <thead>
                  <tr className="text-left text-[11px] uppercase tracking-[0.08em] text-ink-3">
                    <th className="pb-2 font-semibold"> </th>
                    <th className="pb-2 text-right font-semibold">Voice match</th>
                    <th className="pb-2 text-right font-semibold">Dub CER</th>
                  </tr>
                </thead>
                <tbody className="text-ink-2">
                  <tr className="border-t border-line">
                    <td className="py-2">Same-language re-voice</td>
                    <td className="tnum py-2 text-right">0.912</td>
                    <td className="tnum py-2 text-right">0.088</td>
                  </tr>
                  <tr className="border-t border-line">
                    <td className="py-2">Cross-lingual dub</td>
                    <td className="tnum py-2 text-right">0.878</td>
                    <td className="tnum py-2 text-right">0.158</td>
                  </tr>
                </tbody>
              </table>
              <p className="mt-2 text-[11.5px] leading-relaxed text-ink-3">
                Speaker similarity is a WavLM x-vector cosine rescaled per clip. CER re-transcribes
                the dub and compares it to the text the pipeline meant to say.
              </p>
            </div>
          </div>
        </Section>
      </div>

      {/* ---------------- CTA ---------------- */}
      <section className="landing-section">
        <div className="landing-wrap">
          <div className="relative overflow-hidden rounded-[var(--radius-shell)] border border-line bg-surface p-8 text-center sm:p-14">
            <div className="hero-wash opacity-70" />
            <div className="relative">
              <h2 className="mx-auto max-w-[22ch] text-[clamp(26px,4vw,42px)] font-semibold leading-[1.08] text-ink">
                Start with one clip
              </h2>
              <p className="mx-auto mt-4 max-w-[52ch] text-[15px] leading-relaxed text-ink-2">
                Import a video, choose a language, and watch the stages run. Everything
                you make stays in your own output folder.
              </p>
              <div className="mt-8 flex flex-wrap items-center justify-center gap-3">
                <Button variant="primary" size="lg" onClick={enter} trailing={<ArrowRight size={16} weight="bold" />}>
                  Open the studio
                </Button>
                <Link
                  to="/setup"
                  className="inline-flex h-12 items-center gap-2 rounded-full border border-line px-5 text-[15px] font-medium text-ink transition-colors hover:bg-surface-2"
                >
                  Set up models first
                </Link>
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* ---------------- footer ---------------- */}
      <footer className="border-t border-line py-10">
        <div className="landing-wrap flex flex-col gap-4 text-[12.5px] text-ink-3 sm:flex-row sm:items-center">
          <span className="flex items-center gap-2 text-ink-2">
            <Mark /> VideoTrans
          </span>
          <span className="sm:ml-4">
            Built on faster-whisper, NLLB-200, IndicF5, Wav2Lip and Vocos.
          </span>
          <span className="sm:ml-auto">
            Runs on your machine. No account, no upload, no per-minute cost.
          </span>
        </div>
      </footer>
    </div>
  );
}
