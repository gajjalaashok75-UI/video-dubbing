/* ===========================================================================
   Projects — the workspace you land on after the welcome page.

   One project is one clip, however many outputs it holds: a dub, a subtitled
   video, an audio-only pass. The row comes from the manifests the engine
   writes plus its live job registry, so a render in progress is listed too.

   This is the only project browser. There is no separate library page,
   because two views listing the same rows is one view too many.
   =========================================================================== */

import { useCallback, useEffect, useMemo, useState } from "react";
import { Navigate, useNavigate } from "react-router-dom";
import {
  Plus, ArrowClockwise, Trash, DownloadSimple, PencilSimple, Warning,
  MagnifyingGlass, FilmSlate, FolderOpen,
} from "@phosphor-icons/react";
import {
  listVideos, removeVideo, getEngines, langName, relativeTime,
  type VideoRecord,
} from "@/lib/api";
import { Button } from "@/ui/Button";
import { Dialog } from "@/ui/Dialog";
import { Badge } from "@/ui/Display";
import { useToast } from "@/ui/Toast";
import { NavRail } from "@/app/shell/NavRail";
import { Settings } from "@/components/Settings";
import { seenWelcome } from "@/app/shell/theme";
import { cx } from "@/lib/cx";

type View = "loading" | "list" | "empty" | "offline";

const idOf = (r: VideoRecord) => r.video_id ?? r.id ?? "";

const stateOf = (r: VideoRecord) => {
  switch (r.processing_status) {
    case "done": return { tone: "good" as const, label: "Ready" };
    case "failed": return { tone: "bad" as const, label: "Failed" };
    case "processing": return { tone: "accent" as const, label: "Rendering" };
    case "queued": return { tone: "accent" as const, label: "Queued" };
    default: return { tone: "mute" as const, label: r.processing_status ?? "Draft" };
  }
};

export default function Home() {
  const [view, setView] = useState<View>("loading");
  const [rows, setRows] = useState<VideoRecord[]>([]);
  const [problem, setProblem] = useState("");
  const [actionError, setActionError] = useState("");
  // null until known: a launch should not flash the projects grid before
  // deciding whether this is a first run.
  const [configured, setConfigured] = useState<boolean | null>(null);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [naming, setNaming] = useState(false);
  const [newName, setNewName] = useState("");
  const [pendingDelete, setPendingDelete] = useState<VideoRecord | null>(null);
  const [query, setQuery] = useState("");
  const navigate = useNavigate();
  const toast = useToast();

  // First visit: introduce the product before the workspace. Returning users
  // never see it again unless they ask for it from the rail.
  const firstRun = !seenWelcome();

  const load = useCallback(async () => {
    setView("loading");
    setActionError("");
    try {
      // /videos/ answers 503 when the store is unreachable rather than
      // returning an empty list, so an empty result genuinely means empty.
      const data = await listVideos();
      setRows(data);
      setView(data.length ? "list" : "empty");
    } catch (err) {
      setProblem((err as Error).message);
      setView("offline");
    }
  }, []);

  useEffect(() => { void load(); }, [load]);

  useEffect(() => {
    let live = true;
    getEngines()
      .then((d) => live && setConfigured(d.configured))
      // If the check itself fails, show the projects screen rather than
      // trapping someone in setup because one endpoint is unreachable.
      .catch(() => live && setConfigured(true));
    return () => { live = false; };
  }, []);

  const shown = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return rows;
    return rows.filter((r) =>
      [r.title, langName(r.original_language), langName(r.target_language)]
        .filter(Boolean)
        .some((v) => String(v).toLowerCase().includes(q))
    );
  }, [rows, query]);

  function startProject() {
    const name = newName.trim();
    setNaming(false);
    // A blank name is still a deliberate new project, so mark it as one.
    // Without the flag the studio would ask for a project it already has.
    navigate(name ? `/studio?name=${encodeURIComponent(name)}` : "/studio?new=1");
  }

  async function destroy(r: VideoRecord) {
    const id = idOf(r);
    setActionError("");
    try {
      await removeVideo(id);
      const left = rows.filter((x) => idOf(x) !== id);
      setRows(left);
      setPendingDelete(null);
      if (!left.length) setView("empty");
      toast.show({ tone: "good", title: "Project deleted" });
    } catch (err) {
      setActionError((err as Error).message);
      toast.show({ tone: "bad", title: "Could not delete", body: (err as Error).message });
    }
  }

  if (firstRun) return <Navigate to="/welcome" replace />;
  if (configured === false) return <Navigate to="/setup" replace />;

  return (
    <div className="flex h-[100dvh] overflow-hidden">
      <NavRail active="projects" onSettings={() => setSettingsOpen(true)} />

      <div className="paper flex min-w-0 flex-1 flex-col overflow-hidden">
        <header className="flex flex-wrap items-center gap-3 border-b border-line px-6 py-4 sm:px-8">
          <div className="flex items-center gap-2.5">
            <FolderOpen size={18} className="text-ink-3" />
            <h1 className="text-[19px] font-semibold tracking-[-0.02em] text-ink">Projects</h1>
            {view === "list" && (
              <span className="tnum rounded-full border border-line px-2 py-0.5 text-[11.5px] text-ink-3">
                {rows.length}
              </span>
            )}
          </div>

          <div className="ml-auto flex flex-wrap items-center gap-2">
            {view === "list" && (
              <label className="relative">
                <span className="sr-only">Search projects</span>
                <MagnifyingGlass size={14} className="pointer-events-none absolute left-3 top-1/2 -translate-y-1/2 text-ink-3" />
                <input
                  value={query}
                  onChange={(e) => setQuery(e.target.value)}
                  placeholder="Search"
                  className="h-9 w-[180px] rounded-full border border-line bg-surface pl-8 pr-3 text-[13px] text-ink outline-none transition-colors placeholder:text-ink-3 focus:border-accent"
                />
              </label>
            )}
            <Button
              variant="ghost"
              size="sm"
              icon={<ArrowClockwise size={14} />}
              onClick={load}
              disabled={view === "loading"}
            >
              Refresh
            </Button>
            <Button variant="primary" size="sm" icon={<Plus size={14} weight="bold" />} onClick={() => { setNewName(""); setNaming(true); }}>
              New project
            </Button>
          </div>
        </header>

        <main className="min-h-0 flex-1 overflow-y-auto">
          <div className="mx-auto w-full max-w-[1280px] px-6 py-6 sm:px-8">

            {view === "loading" && (
              <ul className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4">
                {Array.from({ length: 8 }, (_, i) => (
                  <li key={i} className="h-[164px] animate-pulse rounded-[var(--radius-core)] border border-line bg-surface-2 motion-reduce:animate-none" />
                ))}
              </ul>
            )}

            {view === "offline" && (
              <div className="flex max-w-[62ch] items-start gap-3 rounded-[var(--radius-core)] border border-bad/40 bg-bad/5 p-5">
                <Warning size={18} className="mt-0.5 shrink-0 text-bad" />
                <div>
                  <h2 className="text-[14px] font-semibold text-ink">Cannot list your projects</h2>
                  <p className="mt-1.5 text-[13px] leading-relaxed text-ink-2">{problem}</p>
                  <p className="mt-1.5 text-[12.5px] leading-relaxed text-ink-3">
                    The engine may still be starting. In Colab and Kaggle this page is
                    reachable before the models finish loading.
                  </p>
                  <Button variant="default" size="sm" className="mt-4" icon={<ArrowClockwise size={13} />} onClick={load}>
                    Try again
                  </Button>
                </div>
              </div>
            )}

            {view === "empty" && (
              <div className="flex min-h-[52vh] flex-col items-center justify-center text-center">
                <span className="grid size-14 place-items-center rounded-2xl border border-line bg-surface">
                  <FilmSlate size={24} className="text-ink-3" />
                </span>
                <h2 className="mt-5 text-[19px] font-semibold text-ink">No projects yet</h2>
                <p className="mt-2 max-w-[46ch] text-[13.5px] leading-relaxed text-ink-2">
                  A project starts with one clip. Import it in the studio, pick an
                  output language, and the finished dub is filed here — along with
                  every other output you make from it.
                </p>
                <div className="mt-7 flex flex-wrap items-center justify-center gap-2.5">
                  <Button variant="primary" icon={<Plus size={14} weight="bold" />} onClick={() => { setNewName(""); setNaming(true); }}>
                    New project
                  </Button>
                  <Button variant="ghost" onClick={() => navigate("/welcome")}>
                    What VideoTrans does
                  </Button>
                </div>
              </div>
            )}

            {view === "list" && shown.length === 0 && (
              <p className="py-16 text-center text-[13.5px] text-ink-2">
                Nothing matches &ldquo;{query}&rdquo;.
              </p>
            )}

            {view === "list" && shown.length > 0 && (
              <ul className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4">
                {shown.map((r) => {
                  const id = idOf(r);
                  const failed = r.processing_status === "failed";
                  const running = r.processing_status === "processing" || r.processing_status === "queued";
                  const state = stateOf(r);
                  return (
                    <li
                      key={id}
                      data-testid="project-card"
                      className="group flex h-full min-w-0 flex-col rounded-[var(--radius-core)] border border-line bg-surface p-4 transition-colors hover:border-line-2"
                    >
                      <div className="flex items-start gap-2">
                        <div className="min-w-0 flex-1">
                          <h2 className="console-text truncate text-[14px] font-semibold text-ink" title={r.title || id}>
                            {r.title || id.slice(0, 8)}
                          </h2>
                          <p className="mt-1 truncate text-[12.5px] text-ink-2">
                            {langName(r.original_language)} <span className="text-ink-3">to</span> {langName(r.target_language)}
                          </p>
                        </div>
                        <Badge tone={state.tone}>{state.label}</Badge>
                      </div>

                      <p className="tnum mt-3 truncate text-[11.5px] text-ink-3">
                        {r.duration || "unknown length"}
                        {r.outputs && r.outputs > 1 ? ` · ${r.outputs} outputs` : ""}
                        {r.created_at ? ` · ${relativeTime(r.created_at)}` : ""}
                      </p>

                      {failed && r.error_message && (
                        <p className="console-text mt-2 line-clamp-2 rounded bg-bad/5 px-2 py-1 text-[11.5px] leading-relaxed text-bad">
                          {r.error_message}
                        </p>
                      )}

                      <div className="mt-auto flex items-center gap-1.5 pt-4">
                        {r.openable && r.job_id ? (
                          <Button
                            variant="default"
                            size="sm"
                            icon={<PencilSimple size={13} />}
                            onClick={() => navigate(`/studio?job=${encodeURIComponent(r.job_id!)}`)}
                          >
                            Open
                          </Button>
                        ) : r.dubbed_url ? (
                          <a
                            href={r.dubbed_url}
                            download
                            title="The working files for this project are gone; only the finished video is left."
                            className="inline-flex h-8 items-center gap-1.5 rounded-full border border-line bg-surface px-3 text-[12.5px] font-medium text-ink transition-colors hover:bg-surface-2"
                          >
                            <DownloadSimple size={13} /> Download
                          </a>
                        ) : null}

                        {!running && (
                          <button
                            type="button"
                            onClick={() => setPendingDelete(r)}
                            title="Delete project"
                            aria-label={`Delete ${r.title || "project"}`}
                            className={cx(
                              "ml-auto grid size-8 place-items-center rounded-full text-ink-3",
                              "transition-colors hover:bg-bad/10 hover:text-bad"
                            )}
                          >
                            <Trash size={14} />
                          </button>
                        )}
                      </div>
                    </li>
                  );
                })}
              </ul>
            )}

            {actionError && (
              <p role="alert" className="mt-5 max-w-[62ch] rounded-[var(--radius-core)] border border-bad/40 bg-bad/5 px-4 py-3 text-[12.5px] leading-relaxed text-bad">
                {actionError}
              </p>
            )}

            <p className="mt-8 border-t border-line pt-4 text-[11.5px] leading-relaxed text-ink-3">
              {view === "offline" ? "The engine is unreachable."
                : view === "loading" ? "Loading your projects…"
                : view === "empty" ? "No projects yet."
                : `${rows.length} project${rows.length === 1 ? "" : "s"} on this machine. Nothing is stored anywhere else.`}
            </p>
          </div>
        </main>
      </div>

      {settingsOpen && <Settings onClose={() => setSettingsOpen(false)} />}

      <Dialog
        open={naming}
        onOpenChange={setNaming}
        title="New project"
        description="Give it a name you will recognise later. You can change it whenever you like."
        footer={
          <>
            <Button variant="primary" size="sm" onClick={startProject} data-testid="create-project">
              Create and open
            </Button>
            <Button variant="ghost" size="sm" onClick={() => setNaming(false)}>Cancel</Button>
            <span className="ml-auto text-[11px] text-c-mute">Blank uses the clip&rsquo;s name</span>
          </>
        }
      >
        <label htmlFor="project-name" className="sr-only">Project name</label>
        <input
          id="project-name"
          autoFocus
          value={newName}
          onChange={(e) => setNewName(e.target.value)}
          onKeyDown={(e) => { if (e.key === "Enter") startProject(); }}
          placeholder="Republic Day address"
          maxLength={120}
          className="h-9 w-full rounded-[3px] border border-c-rule bg-c-input px-2.5 text-[13px] text-c-text outline-none focus:border-c-accent"
        />
      </Dialog>

      <Dialog
        open={!!pendingDelete}
        onOpenChange={(open) => !open && setPendingDelete(null)}
        title="Delete this project?"
        description={
          pendingDelete
            ? `"${pendingDelete.title || idOf(pendingDelete).slice(0, 8)}" and every output it holds will be removed. This cannot be undone.`
            : undefined
        }
        footer={
          <>
            <Button
              variant="danger"
              size="sm"
              onClick={() => pendingDelete && destroy(pendingDelete)}
              data-testid="confirm-delete"
            >
              Delete project
            </Button>
            <Button variant="ghost" size="sm" onClick={() => setPendingDelete(null)}>Keep it</Button>
          </>
        }
      />
    </div>
  );
}
