/* ===========================================================================
   Model setup.

   Shown once, after the engine finishes loading and before the projects
   screen, and reachable from Projects afterwards. Every option listed here is
   one the pipeline can actually load; anything that would need code that does
   not exist is absent rather than greyed out.

   Two things it refuses to hide: how large a model is when it has not been
   downloaded yet. Stage changes apply immediately, because
   each stage's module reads its model once at import.
   =========================================================================== */

import { useEffect, useState } from "react";
import { useNavigate } from "react-router-dom";
import { ArrowRight, Check, DownloadSimple, Warning } from "@phosphor-icons/react";
import {
  getEngines, saveEngines, type EngineSettings,
} from "@/lib/api";
import {
  getModels, downloadModels, modelProgress, cancelModels,
  getReadiness, type Readiness,
  type ModelInventory, type ModelProgress,
} from "@/lib/api";
import { ScriptModel } from "@/components/ScriptModel";
import { Lamp } from "@/components/console";
import { NavRail } from "@/app/shell/NavRail";
import { Button } from "@/ui/Button";
import { cx } from "@/lib/cx";

export default function Setup() {
  const navigate = useNavigate();
  const [data, setData] = useState<EngineSettings | null>(null);
  const [choice, setChoice] = useState<Record<string, string>>({});
  const [busy, setBusy] = useState(false);
  const [folder, setFolder] = useState("");
  const [saved, setSaved] = useState(false);
  const [error, setError] = useState("");
  const [inv, setInv] = useState<ModelInventory | null>(null);
  const [prog, setProg] = useState<ModelProgress | null>(null);
  /* What this machine can do, as the API reports it. Includes ffmpeg,
     torch, the device and the token — none of which the model
     inventory covers. */
  const [ready, setReady] = useState<Readiness | null>(null);

  useEffect(() => {
    let live = true;
    getEngines()
      .then((d) => {
        if (!live) return;
        setData(d);
        setFolder(d.output_dir);
        setChoice(
          Object.fromEntries(
            Object.entries(d.stages).map(([k, v]) => [k, v.current])
          )
        );
      })
      .catch((err) => live && setError((err as Error).message));
    return () => { live = false; };
  }, []);

  // Poll only while something is downloading. A finished run refreshes the
  // inventory once so the list stops saying a model is missing.
  useEffect(() => {
    let live = true;
    getModels()
      .then((d) => { if (live) { setInv(d); setProg(d.progress); } })
      .catch(() => {});
    // Readiness is a separate question from the model inventory: it also covers
    // ffmpeg, torch, the device and the token, and it distinguishes a missing
    // optional feature from a missing core one.
    getReadiness()
      .then((r) => { if (live) setReady(r); })
      .catch(() => {});
    return () => { live = false; };
  }, []);

  useEffect(() => {
    if (!prog?.running) return;
    const id = window.setInterval(async () => {
      try {
        const p = await modelProgress();
        setProg(p);
        if (!p.running) {
          setInv(await getModels());
        }
      } catch { /* the next tick will try again */ }
    }, 1000);
    return () => window.clearInterval(id);
  }, [prog?.running]);

  async function startDownload(ids?: string[]) {
    try {
      setProg(await downloadModels(ids));
    } catch (err) {
      setError((err as Error).message);
    }
  }

  async function persist() {
    setBusy(true); setError("");
    try {
      const d = await saveEngines({ ...choice, output_dir: folder });
      setData(d);
      setSaved(true);
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setBusy(false);
    }
  }

  async function finish() {
    try {
      if (!data?.configured || dirty) {
        await saveEngines({ ...choice, output_dir: folder });
      }
    } catch (err) {
      setError((err as Error).message);
      return;
    }
    navigate("/");
  }

  const dirty = !!data && (
    Object.entries(choice).some(([k, v]) => data.stages[k]?.current !== v) ||
    folder !== data.output_dir
  );
  const firstRun = data ? !data.configured : false;

  // A choice that is not downloaded costs a wait on the next run, and that is
  // worth saying before the person leaves this screen rather than after.
  const pending = data
    ? Object.entries(choice).filter(([stage, id]) =>
        !data.stages[stage]?.options.find((o) => o.id === id)?.ready)
    : [];

  return (
    <div className="flex h-[100dvh] overflow-hidden bg-paper">
      <NavRail active="models" />
      <div className="flex min-w-0 flex-1 flex-col">
        <main className="min-h-0 flex-1 overflow-y-auto">
          <div className="mx-auto w-full max-w-[920px] px-6 py-8 sm:px-8">
          <h1 className="text-[22px] font-semibold tracking-[-0.02em] text-ink">
            {firstRun ? "Choose your models" : "Models"}
          </h1>
          <p className="mt-2 max-w-[68ch] text-[13px] leading-relaxed text-ink-2">
            The defaults are what every measurement in this project was made
            with. Change them if you want to trade accuracy for speed, or the
            other way round. Everything runs on this machine.
          </p>

          {error && (
            <p role="alert" className="console-text mt-4 rounded-[10px] bg-[#1b1f26] px-3 py-2 text-[12.5px] text-bad">
              {error}
            </p>
          )}

          {/* Readiness, above the model list. A missing optional feature is
              stated with its fallback rather than as a failure, so nobody
              reads "Demucs is not installed" as "the app is broken". */}
          {ready && (
            <section className="mt-5 rounded-[10px] border border-line bg-surface-2 px-3 py-2.5">
              <div className="flex items-baseline gap-2">
                <Lamp state={ready.ready ? "good" : "bad"} />
                <span className="text-[12.5px] text-ink">
                  {ready.ready
                    ? "This machine can render a dub."
                    : "This machine cannot render a dub yet."}
                </span>
              </div>
              <p className="console-text mt-1.5 text-[11.5px] leading-relaxed text-ink-2">
                {ready.hardware.device === "cpu"
                  ? "Running on CPU. Voice synthesis is slow without a GPU."
                  : `Using ${ready.hardware.device}`}
                {ready.hardware.gpu_name ? ` — ${ready.hardware.gpu_name}` : ""}
                {ready.hardware.free_disk_gb != null
                  ? ` · ${ready.hardware.free_disk_gb} GB free` : ""}
                {` · HF_TOKEN ${ready.secrets.HF_TOKEN}`}
              </p>

              {ready.blocking.length > 0 && (
                <ul className="mt-2 space-y-1">
                  {ready.blocking.map((name) => (
                    <li key={name} className="text-[11.5px] leading-relaxed text-bad">
                      <span className="text-ink">{name}</span>:{" "}
                      {ready.features[name]?.reason}
                    </li>
                  ))}
                </ul>
              )}

              {ready.degraded.length > 0 && (
                <ul className="mt-2 space-y-1">
                  {ready.degraded.map((name) => (
                    <li key={name} className="text-[11.5px] leading-relaxed text-ink-2">
                      <span className="text-ink">{name}</span> is running in a
                      reduced form.
                    </li>
                  ))}
                </ul>
              )}

              <details className="mt-2">
                <summary className="cursor-pointer text-[11.5px] text-ink-3">
                  All features
                </summary>
                <ul className="mt-1.5 space-y-1">
                  {Object.entries(ready.features).map(([name, f]) => (
                    <li key={name} className="flex gap-1.5 text-[11.5px] leading-relaxed">
                      <Lamp
                        state={
                          f.status === "ready" ? "good"
                            : f.status === "blocked" ? "bad"
                            : f.status === "fallback_available" ? "run"
                            : "idle"
                        }
                      />
                      <span className="text-ink">{name}</span>
                      <span className="text-ink-2">
                        {f.status === "ready" ? "ready"
                          : f.status === "fallback_available" ? "reduced"
                          : f.status === "optional_missing" ? "not installed"
                          : "unavailable"}
                        {f.reason ? ` — ${f.reason}` : ""}
                      </span>
                    </li>
                  ))}
                </ul>
              </details>
            </section>
          )}

          {!data && error && (
            <div className="mt-6 rounded-[var(--radius-core)] border border-bad/40 bg-bad/5 p-5">
              <h2 className="text-[14px] font-semibold text-ink">The engine is not answering</h2>
              <p className="console-text mt-1.5 text-[13px] leading-relaxed text-ink-2">{error}</p>
              <p className="mt-2 text-[12.5px] leading-relaxed text-ink-3">
                Models can only be listed by a running engine. In Colab and Kaggle,
                start the server cell first; on a desktop install, ./run.sh does it.
              </p>
            </div>
          )}

          {!data && !error && (
            <div className="mt-6 space-y-3">
              {[0, 1, 2, 3].map((i) => (
                <div key={i} className="h-[86px] animate-pulse rounded-[var(--radius-core)] border border-line bg-surface-2 motion-reduce:animate-none" />
              ))}
            </div>
          )}

          {data && Object.entries(data.stages).map(([stage, spec]) => (
            <section key={stage} className="mt-7">
              <div className="flex items-baseline gap-2">
                <h2 className="text-[14px] text-ink">{spec.label}</h2>
                {spec.pinned && (
                  <span className="text-[11.5px] text-warn">
                    fixed by an environment variable
                  </span>
                )}
              </div>
              <p className="mt-1 max-w-[70ch] text-[12.5px] leading-relaxed text-ink-2">
                {spec.why}
              </p>

              <ul className="mt-2.5 grid gap-1.5 sm:grid-cols-2">
                {spec.options.map((o) => {
                  const on = choice[stage] === o.id;
                  return (
                    <li key={o.id}>
                      <button
                        type="button"
                        disabled={spec.pinned || (!o.ready && o.source === "manual")}
                        onClick={() => setChoice((c) => ({ ...c, [stage]: o.id }))}
                        className={cx(
                          "flex w-full flex-col gap-1 rounded-[10px] border p-2.5 text-left transition-colors",
                          "disabled:opacity-50",
                          on
                            ? "border-accent bg-accent-wash"
                            : "border-line bg-surface hover:border-c-mute"
                        )}
                      >
                        <span className="flex w-full items-center gap-2">
                          <span className={cx("text-[12.5px]", on ? "font-medium text-ink" : "text-ink")}>
                            {o.label}
                          </span>
                          {o.id === spec.default && (
                            <span className="text-[10px] uppercase tracking-[0.12em] text-ink-3">
                              default
                            </span>
                          )}
                          <span className="tnum ml-auto text-[11.5px] text-ink-3">{o.size}</span>
                          {o.ready
                            ? <Check size={10} className="text-ok" />
                            : <DownloadSimple size={10} className="text-warn" />}
                        </span>
                        <span className={cx(
                          "text-[11.5px] leading-relaxed",
                          o.warn ? "text-warn"
                            : on ? "text-ink-2"
                            : "text-ink-3"
                        )}>
                          {o.warn ?? o.note}
                        </span>
                        {!o.ready && (
                          <span className="text-[11.5px] leading-relaxed text-warn">
                            {o.source === "download"
                              ? "Not downloaded. It will be fetched on the next run."
                              : `Not on disk. Wav2Lip does not publish this one, so it has to be placed at ${o.local} by hand.`}
                          </span>
                        )}
                      </button>
                    </li>
                  );
                })}
              </ul>
            </section>
          ))}

          {/* Getting the models should not mean opening a terminal. This is
              the same downloader the command line uses. */}
          {inv && (
            <section className="mt-7">
              <div className="flex flex-wrap items-baseline gap-2">
                <h2 className="text-[14px] text-ink">Models on this machine</h2>
                <span className="text-[11.5px] text-ink-3">
                  {inv.missing === 0
                    ? "everything is here"
                    : `${inv.missing} still to download`}
                  {" · "}{inv.free_gb} GB free
                </span>
                {inv.missing > 0 && !prog?.running && (
                  <button
                    type="button"
                    onClick={() => startDownload()}
                    className="ml-auto rounded-[10px] bg-accent px-2.5 py-[3px] text-[12.5px] font-medium text-on-accent transition-colors hover:bg-accent-2"
                  >
                    Download everything missing
                  </button>
                )}
                {prog?.running && (
                  <button
                    type="button"
                    onClick={() => cancelModels().then(setProg).catch(() => {})}
                    className="ml-auto rounded-[10px] border border-line px-2.5 py-[3px] text-[12.5px] text-ink-2 transition-colors hover:bg-surface-2"
                  >
                    Stop
                  </button>
                )}
              </div>

              {prog?.running && (
                <div className="mt-2.5 rounded-[10px] border border-line bg-surface-2 p-2.5">
                  <div className="flex items-baseline gap-2 text-[12.5px]">
                    <span className="text-ink">{prog.label || "Starting…"}</span>
                    <span className="tnum ml-auto text-[11.5px] text-ink-3">
                      {prog.of > 0
                        ? `${Math.round(prog.bytes / 1e6)} / ${Math.round(prog.of / 1e6)} MB`
                        : "working"}
                      {prog.total > 1 && ` · ${prog.index} of ${prog.total}`}
                    </span>
                  </div>
                  <div className="mt-1.5 h-[3px] overflow-hidden rounded-[10px] bg-c-edge">
                    <div
                      className="h-full bg-accent transition-[width] duration-300"
                      style={{
                        width: prog.of > 0
                          ? `${Math.min(100, (prog.bytes / prog.of) * 100)}%`
                          : "100%",
                        opacity: prog.of > 0 ? 1 : 0.4,
                      }}
                    />
                  </div>
                  <p className="mt-1.5 text-[11.5px] leading-relaxed text-ink-3">
                    Resumable. Closing the window does not lose what has arrived.
                  </p>
                </div>
              )}

              {prog?.error && !prog.running && (
                <p className="mt-2 text-[12.5px] leading-relaxed text-bad">
                  {prog.error}
                </p>
              )}

              {/* A gated model that was skipped is not an error: it needs a
                  token. Say so in the same place a failure would show. */}
              {!prog?.running && (prog?.skipped?.length ?? 0) > 0 && (
                <div className="mt-2 rounded-[10px] border border-line bg-surface-2 p-2.5">
                  <p className="text-[12.5px] text-warn">
                    Skipped - these need a Hugging Face token:
                  </p>
                  <ul className="mt-1 grid gap-0.5">
                    {prog!.skipped.map((s) => (
                      <li key={s.id} className="text-[11.5px] leading-relaxed text-ink-3">
                        <span className="text-ink-2">{s.label}</span> — {s.reason}
                      </li>
                    ))}
                  </ul>
                </div>
              )}

              <ul className="mt-2.5 grid gap-1">
                {inv.models.map((m) => (
                  <li
                    key={m.id}
                    className="flex items-center gap-2 rounded-[10px] border border-line bg-surface px-2.5 py-1.5"
                  >
                    {m.present
                      ? <Check size={11} className="shrink-0 text-ok" />
                      : <DownloadSimple size={11} className="shrink-0 text-warn" />}
                    <span className="min-w-0">
                      <span className="block truncate text-[12.5px] text-ink">
                        {m.label}
                        {!m.required && (
                          <span className="ml-1.5 text-[10px] uppercase tracking-[0.12em] text-ink-3">
                            optional
                          </span>
                        )}
                        {m.gated && (
                          <span className="ml-1.5 text-[10px] uppercase tracking-[0.12em] text-warn">
                            gated
                          </span>
                        )}
                      </span>
                      <span className="block truncate text-[11.5px] text-ink-3">
                        {!m.present && m.gated
                          ? "Needs a Hugging Face token — see docs/GATED-MODELS.md"
                          : m.why}
                      </span>
                    </span>
                    <span className="tnum ml-auto shrink-0 text-[11.5px] text-ink-3">{m.size}</span>
                    {!m.present && !prog?.running && (
                      <button
                        type="button"
                        onClick={() => startDownload([m.id])}
                        className="shrink-0 rounded-[10px] border border-line px-2 py-[2px] text-[11.5px] text-ink-2 transition-colors hover:bg-surface-2 hover:text-ink"
                      >
                        Get it
                      </button>
                    )}
                  </li>
                ))}
              </ul>
            </section>
          )}

          {data && (
            <section className="mt-7">
              <h2 className="text-[14px] text-ink">Where finished videos go</h2>
              <p className="mt-1 max-w-[70ch] text-[12.5px] leading-relaxed text-ink-2">
                Every dub and voice-over is copied here when it finishes, named
                after the clip and the language. The studio keeps its own working
                copy, so moving or deleting these will not break a project.
              </p>
              <div className="mt-2.5 flex flex-wrap items-center gap-1.5">
                <input
                  value={folder}
                  onChange={(e) => setFolder(e.target.value)}
                  spellCheck={false}
                  placeholder={data.default_output_dir}
                  className="recessed h-[28px] min-w-0 flex-1 rounded-[10px] border border-line px-2 text-[12.5px] text-ink placeholder:text-ink-3"
                />
                {folder !== data.default_output_dir && (
                  <Button variant="ghost" size="sm" onClick={() => setFolder(data.default_output_dir)}>
                    Use the default
                  </Button>
                )}
              </div>
              <p className="mt-1 text-[11.5px] text-ink-3">
                Created on first render. If it cannot be written to, renders fall
                back to {data.default_output_dir}.
              </p>
            </section>
          )}

          {/* The script model has its own storage and its own key handling, so
              it stays its own component rather than being folded in here. */}
          <ScriptModel />

          <div className="sticky bottom-0 -mx-6 mt-8 border-t border-line bg-paper/95 px-6 py-4 backdrop-blur sm:-mx-8 sm:px-8">
            <div className="flex flex-wrap items-center gap-2">
              <Button variant="primary" size="sm" onClick={persist} disabled={busy || !dirty}>
                {busy ? "Saving…" : "Save models"}
              </Button>
              <Button
                variant="default"
                size="sm"
                onClick={finish}
                disabled={busy}
                trailing={<ArrowRight size={12} weight="bold" />}
              >
                {firstRun ? "Finish setup" : "Go to projects"}
              </Button>

              {saved && (
                <span className="flex items-center gap-1.5 text-[12.5px] text-warn">
                  <Warning size={11} weight="fill" />
                  Saved and applied. No restart needed.
                </span>
              )}
              {!saved && pending.length > 0 && (
                <span className="flex items-center gap-1.5 text-[12.5px] text-ink-2">
                  <Lamp state="run" />
                  {pending.length} selected model{pending.length === 1 ? "" : "s"} will download on the next run.
                </span>
              )}
            </div>
          </div>
          <p className="mt-10 flex items-center gap-2 border-t border-line pt-4 text-[12.5px] text-ink-3">
            <Lamp state={data ? "good" : "run"} pulse={!data} />
            {data ? (data.configured ? "Models configured" : "First run") : "Loading"}
          </p>
          </div>
        </main>
      </div>
    </div>
  );
}
