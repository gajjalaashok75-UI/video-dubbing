/* ===========================================================================
   Report — what the run actually did.

   Every stage of this pipeline degrades rather than fails: a missing Demucs,
   a diarizer that found one speaker, a dropped clause. The engine already
   records all of it in `/jobs/{id}/summary` and always has; nothing in the
   interface ever showed it, which is exactly how a dub ends up quietly worse
   than expected with nothing on screen to say why.

   Read-only. No stage here can be re-run from this panel.
   =========================================================================== */

import { useEffect, useState } from "react";
import {
  Check, Warning, ArrowClockwise, Copy, XCircle, MinusCircle, Info,
} from "@phosphor-icons/react";
import { Tool, Lamp, Sub } from "@/components/console";
import { Badge } from "@/ui/Display";
import { useToast } from "@/ui/Toast";
import {
  getRunSummary, artifactUrl, type RunSummary, type JobStatus,
} from "@/lib/api";
import { percent, type Progress, type Stage } from "@/lib/pipeline";
import { cx } from "@/lib/cx";

function StageRow({ label, state, detail }: { label: string; state: string; detail?: string | null }) {
  const done = state === "done" || state === "complete";
  const skipped = state === "skipped";
  const failed = state === "failed" || state === "error";
  return (
    <li className="flex items-start gap-2 py-[3px]">
      <span className="mt-px flex w-3 shrink-0 justify-center">
        {done ? <Check size={11} weight="bold" className="text-c-good" />
          : failed ? <XCircle size={11} weight="fill" className="text-c-bad" />
            : skipped ? <MinusCircle size={11} weight="fill" className="text-c-mute" />
              : <Lamp state="run" />}
      </span>
      <span className={cx(
        "min-w-0 flex-1 text-[11.5px]",
        done ? "text-c-dim" : failed ? "text-c-bad" : skipped ? "text-c-mute" : "text-c-text"
      )}>
        {label}
        {detail && <span className="block text-[10.5px] leading-snug text-c-mute">{detail}</span>}
      </span>
      <span className="shrink-0 text-[10px] uppercase tracking-[0.08em] text-c-mute">{state}</span>
    </li>
  );
}

export function ReportPanel({
  jobId, job, view, progress, stages, stageIndex,
}: {
  jobId: string;
  job: JobStatus | null;
  view: "idle" | "working" | "done" | "failed" | "cancelled";
  progress: Progress;
  stages: Stage[];
  stageIndex: number;
}) {
  const [data, setData] = useState<{ summary: RunSummary; text: string } | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const toast = useToast();

  useEffect(() => {
    if (!jobId) { setData(null); return; }
    let live = true;
    setLoading(true);
    setError("");
    getRunSummary(jobId)
      .then((r) => { if (live) setData(r); })
      .catch((e) => { if (live) { setError((e as Error).message); setData(null); } })
      .finally(() => { if (live) setLoading(false); });
    return () => { live = false; };
  }, [jobId, job?.status]);

  if (!jobId) {
    return (
      <p className="px-3 py-10 text-center text-[12.5px] text-c-mute">
        A report appears once a render starts.
      </p>
    );
  }

  if (view === "working") {
    return (
      <div className="px-3 py-2">
        <div className="flex items-baseline justify-between">
          <span className="text-[12.5px] text-c-text">Running</span>
          <span className="tnum text-[12px] text-c-accent">{percent(progress.fraction)}%</span>
        </div>
        <ol className="mt-2">
          {stages.map((s, i) => (
            <StageRow
              key={s.key}
              label={s.label}
              state={i < stageIndex ? "done" : i === stageIndex ? "running" : "pending"}
              detail={i === stageIndex && progress.done != null ? `${progress.done} / ${progress.total}` : null}
            />
          ))}
        </ol>
      </div>
    );
  }

  if (loading && !data) {
    return <p className="px-3 py-10 text-center text-[12.5px] text-c-mute">Reading the run summary…</p>;
  }

  if (error || !data) {
    return (
      <div className="px-3 py-6">
        <p className="flex items-start gap-2 text-[12px] leading-relaxed text-c-bad">
          <Warning size={13} className="mt-px shrink-0" />
          {error || "No summary is available for this job."}
        </p>
        <p className="mt-2 text-[11.5px] leading-relaxed text-c-mute">
          A run made before the summary existed has none. Re-render to create one.
        </p>
      </div>
    );
  }

  const s = data.summary;
  const audio = Object.entries(s.artifacts ?? {})
    .filter(([, path]) => typeof path === "string" && /\.(wav|mp3|flac|m4a)$/i.test(path))
    .slice(0, 6);

  return (
    <div className="min-h-0 flex-1 overflow-y-auto pb-2" data-testid="report">
      <div className="flex items-center gap-2 px-2.5 pt-2">
        <Badge tone={s.status === "done" ? "good" : s.status === "failed" ? "bad" : "accent"}>
          {s.status}
        </Badge>
        <span className="text-[11.5px] text-c-mute">{s.kind}</span>
        <span className="tnum text-[11.5px] text-c-mute">
          {s.languages.source ?? "?"} → {s.languages.target ?? "?"}
        </span>
        <Tool
          icon={<Copy size={11} />}
          className="ml-auto"
          onClick={() => {
            void navigator.clipboard?.writeText(data.text).then(
              () => toast.show({ tone: "good", title: "Report copied" }),
              () => toast.show({ tone: "bad", title: "Could not copy the report" })
            );
          }}
        >
          Copy
        </Tool>
        <Tool
          icon={<ArrowClockwise size={11} />}
          onClick={() => {
            setLoading(true);
            getRunSummary(jobId)
              .then(setData)
              .catch((e) => setError((e as Error).message))
              .finally(() => setLoading(false));
          }}
          aria-label="Refresh the report"
        />
      </div>

      {s.warnings?.length > 0 && (
        <div className="mx-2.5 mt-2 rounded-[3px] border border-c-warn/40 bg-c-warn/5 p-2">
          <p className="flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-[0.1em] text-c-warn">
            <Warning size={11} weight="fill" /> {s.warnings.length} warning{s.warnings.length === 1 ? "" : "s"}
          </p>
          <ul className="mt-1 space-y-1">
            {s.warnings.map((w, i) => (
              <li key={i} className="console-text text-[11.5px] leading-relaxed text-c-warn">{w}</li>
            ))}
          </ul>
        </div>
      )}

      <Sub>Stages</Sub>
      <ol className="px-2.5 py-1">
        {s.stages.map((st) => (
          <StageRow key={st.key} label={st.label} state={st.state} detail={st.detail} />
        ))}
      </ol>

      <Sub>Verification</Sub>
      <ul className="px-2.5 py-1 text-[11.5px]">
        <li className="flex items-baseline justify-between py-[3px]">
          <span className="text-c-mute">A/V drift</span>
          <span className={cx("tnum", s.verification.sync?.ok ? "text-c-good" : "text-c-warn")}>
            {s.verification.sync
              ? (s.verification.sync.ok ? "in sync" : s.verification.sync.reason)
              : "not measured"}
          </span>
        </li>
        <li className="flex items-baseline justify-between py-[3px]">
          <span className="text-c-mute">Voice match</span>
          <span className="tnum text-c-text">
            {s.verification.voice_match
              ? `${Math.round(s.verification.voice_match.score * 100)}%`
              : "—"}
          </span>
        </li>
        {s.verification.per_speaker?.map((p) => (
          <li key={p.label} className="flex items-baseline justify-between py-[3px]">
            <span className="text-c-mute">{p.label}</span>
            <span className={cx(
              "tnum",
              p.status === "cloned" ? "text-c-good" : p.status === "unresolved" ? "text-c-bad" : "text-c-warn"
            )}>
              {p.status}{p.score != null ? ` · ${Math.round(p.score * 100)}%` : ""}
            </span>
          </li>
        ))}
      </ul>

      <Sub>Speakers and overlap</Sub>
      <ul className="px-2.5 py-1 text-[11.5px]">
        <li className="flex items-baseline justify-between py-[3px]">
          <span className="text-c-mute">Speakers</span>
          <span className="text-c-text">{s.speakers.count} {s.speakers.fallback.length ? `(${s.speakers.fallback.length} fallback)` : ""}</span>
        </li>
        <li className="flex items-baseline justify-between py-[3px]">
          <span className="text-c-mute">Overlap</span>
          <span className="tnum text-c-text">
            {s.overlap.regions} region{s.overlap.regions === 1 ? "" : "s"} · {s.overlap.seconds.toFixed(1)}s
          </span>
        </li>
        <li className="flex items-baseline justify-between py-[3px]">
          <span className="text-c-mute">Diarization</span>
          <span className="text-c-text">{s.diarization.ran ? `${s.diarization.turns} turns` : "not run"}</span>
        </li>
        <li className="flex items-baseline justify-between py-[3px]">
          <span className="text-c-mute">Background</span>
          <span className="text-c-text">
            {s.background.enabled ? (s.background.separated ? "kept" : "requested, not separated") : "replaced"}
          </span>
        </li>
      </ul>

      <Sub>Models</Sub>
      <ul className="px-2.5 py-1 text-[11.5px]">
        {Object.entries(s.models ?? {}).map(([k, v]) => (
          <li key={k} className="flex items-baseline justify-between py-[3px]">
            <span className="text-c-mute">{k}</span>
            <span className="console-text min-w-0 truncate pl-2 text-right text-c-text">{v ?? "—"}</span>
          </li>
        ))}
      </ul>

      {audio.length > 0 && (
        <>
          <Sub>Listen</Sub>
          <div className="space-y-1 px-2.5 py-1.5">
            {audio.map(([name]) => (
              <div key={name}>
                <p className="mb-0.5 text-[10.5px] uppercase tracking-[0.1em] text-c-mute">{name.replace(/_/g, " ")}</p>
                <audio
                  controls
                  preload="none"
                  src={artifactUrl(jobId, name)}
                  className="h-[26px] w-full"
                  aria-label={`${name} artifact`}
                />
              </div>
            ))}
          </div>
        </>
      )}

      {s.environment && (
        <>
          <Sub>Environment</Sub>
          <ul className="px-2.5 py-1 text-[11.5px]">
            <li className="flex items-baseline justify-between py-[3px]">
              <span className="text-c-mute">Device</span>
              <span className="text-c-text">{s.environment.device ?? "—"}</span>
            </li>
            <li className="flex items-baseline justify-between py-[3px]">
              <span className="text-c-mute">Degraded</span>
              <span className="text-c-text">{s.environment.degraded?.length ? s.environment.degraded.join(", ") : "none"}</span>
            </li>
          </ul>
        </>
      )}

      <p className="flex items-start gap-1.5 px-2.5 pt-2 text-[10.5px] leading-relaxed text-c-mute">
        <Info size={11} className="mt-px shrink-0" />
        A skipped stage is a reduced dub, not a failed one. The pipeline finishes in
        its reduced form and records the reason here.
      </p>
    </div>
  );
}
