/* ===========================================================================
   Which model rewrites the script.

   Lives on the Projects screen because it is an application setting, not a
   property of a job. The panel's real work is making the privacy tradeoff
   legible: the difference between Ollama and a hosted key is not "cloud or
   not", it is whether one line of already-translated text leaves the machine.
   Video, audio and the cloned voice never do, under any setting.
   =========================================================================== */

import { useEffect, useState } from "react";
import { CaretDown, CaretRight, Check, Warning } from "@phosphor-icons/react";
import {
  getLlmSettings, saveLlmSettings, testLlmSettings, type LlmStatus,
} from "@/lib/api";
import { Lamp } from "./console";
import { Button } from "@/ui/Button";
import { cx } from "@/lib/cx";

const Label = ({ children }: { children: React.ReactNode }) => (
  <h3 className="mt-5 text-[11.5px] font-medium uppercase tracking-[0.14em] text-ink-3">
    {children}
  </h3>
);

export function ScriptModel() {
  const [open, setOpen] = useState(false);
  const [status, setStatus] = useState<LlmStatus | null>(null);
  const [provider, setProvider] = useState("ollama");
  const [model, setModel] = useState("");
  const [apiKey, setApiKey] = useState("");
  const [customUrl, setCustomUrl] = useState("");
  const [busy, setBusy] = useState("");
  const [note, setNote] = useState("");
  const [failed, setFailed] = useState(false);

  useEffect(() => {
    let live = true;
    getLlmSettings()
      .then((s) => {
        if (!live) return;
        setStatus(s);
        setProvider(s.provider);
        setModel(s.model);
        setCustomUrl(s.custom_url ?? "");
      })
      .catch(() => {});
    return () => { live = false; };
  }, []);

  const spec = status?.providers?.[provider];
  // Switching provider should offer that provider's default, not carry the
  // previous provider's model name across.
  function pickProvider(next: string) {
    setProvider(next);
    setModel(status?.providers?.[next]?.default_model ?? "");
    setApiKey("");
    setNote("");
    setFailed(false);
  }

  async function save() {
    setBusy("save"); setNote(""); setFailed(false);
    try {
      const s = await saveLlmSettings({
        provider,
        model,
        // Undefined keeps any stored key; "" would delete it.
        ...(apiKey ? { api_key: apiKey } : {}),
        ...(spec?.needs_url ? { custom_url: customUrl } : {}),
      });
      setStatus(s);
      setApiKey("");
      setNote("Saved.");
    } catch (err) {
      setFailed(true);
      setNote((err as Error).message);
    } finally {
      setBusy("");
    }
  }

  async function test() {
    setBusy("test"); setNote(""); setFailed(false);
    try {
      const r = await testLlmSettings();
      setStatus(r);
      setNote(`Answered: ${r.reply || "(nothing)"}`);
    } catch (err) {
      setFailed(true);
      setNote((err as Error).message);
    } finally {
      setBusy("");
    }
  }

  const dirty =
    !!status &&
    (provider !== status.provider ||
      model !== status.model ||
      !!apiKey ||
      (!!spec?.needs_url && customUrl !== status.custom_url));

  return (
    <section className="mt-8 border-t border-line pt-4">
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        className="flex w-full items-center gap-2 text-left"
        aria-expanded={open}
      >
        {open ? <CaretDown size={11} className="text-ink-3" />
              : <CaretRight size={11} className="text-ink-3" />}
        <span className="text-[14px] text-ink">Script model</span>
        <span className="ml-auto flex items-center gap-1.5 text-[12.5px] text-ink-2">
          <Lamp state={status?.enabled ? "good" : "bad"} />
          {status ? `${status.providers?.[status.provider]?.label ?? status.provider} · ${status.model}` : "checking"}
        </span>
      </button>

      {open && (
        <div className="mt-4 max-w-[640px]">
          <p className="text-[12.5px] leading-relaxed text-ink-2">
            Rewrites a line shorter so it can be spoken at a natural pace
            instead of being compressed. Optional: everything else works
            without it.
          </p>

          <Label>Provider</Label>
          <div className="mt-2 grid grid-cols-2 gap-1.5 sm:grid-cols-4">
            {Object.entries(status?.providers ?? {}).map(([name, p]) => (
              <button
                key={name}
                type="button"
                onClick={() => pickProvider(name)}
                className={cx(
                  "rounded-[10px] border px-2 py-1.5 text-left text-[12.5px] transition-colors",
                  provider === name
                    ? "border-accent bg-accent-wash text-accent"
                    : "border-line bg-surface text-ink-2 hover:border-line-2 hover:text-ink"
                )}
              >
                {p.label}
              </button>
            ))}
          </div>

          {spec && (
            <p className={cx(
              "mt-2 text-[11.5px] leading-relaxed",
              spec.needs_key ? "text-warn" : "text-ok"
            )}>
              {spec.needs_key
                ? "Sends one line of translated text per rewrite. Video, audio and the cloned voice stay on this machine."
                : "Nothing leaves this machine."}
            </p>
          )}

          <Label>Model</Label>
          <div className="mt-2 flex gap-1.5">
            <input
              value={model}
              onChange={(e) => setModel(e.target.value)}
              list="model-suggestions"
              spellCheck={false}
              placeholder={spec?.default_model}
              className="bg-surface-2 h-[26px] min-w-0 flex-1 rounded-[10px] border border-line px-2 text-[12.5px] text-ink placeholder:text-ink-3"
            />
            <datalist id="model-suggestions">
              {(provider === "ollama" && status?.installed?.length
                ? status.installed
                : spec?.suggested ?? []
              ).map((m) => <option key={m} value={m} />)}
            </datalist>
          </div>
          {provider === "ollama" && status?.installed?.length === 0 && (
            <p className="mt-1 text-[11.5px] text-warn">
              Ollama is not answering. Start it, then pull a model.
            </p>
          )}

          {spec?.needs_url && (
            <>
              <Label>Base URL</Label>
              <input
                value={customUrl}
                onChange={(e) => setCustomUrl(e.target.value)}
                spellCheck={false}
                placeholder="https://your-server/v1"
                className="bg-surface-2 mt-2 h-[26px] w-full rounded-[10px] border border-line px-2 text-[12.5px] text-ink placeholder:text-ink-3"
              />
              <p className="mt-1 text-[11.5px] leading-relaxed text-ink-3">
                The endpoint's root, without /chat/completions. Anything that
                speaks the OpenAI chat API works.
              </p>
            </>
          )}

          {spec?.needs_key && (
            <>
              <Label>API key</Label>
              <input
                type="password"
                value={apiKey}
                onChange={(e) => setApiKey(e.target.value)}
                autoComplete="off"
                spellCheck={false}
                placeholder={status?.has_key && provider === status.provider
                  ? "A key is saved. Type to replace it."
                  : "Paste your key"}
                className="bg-surface-2 mt-2 h-[26px] w-full rounded-[10px] border border-line px-2 text-[12.5px] text-ink placeholder:text-ink-3"
              />
              <p className="mt-1 text-[11.5px] leading-relaxed text-ink-3">
                Stored on this machine only, readable by your user account
                alone. It is never sent anywhere except to that provider.
              </p>
            </>
          )}

          <div className="mt-4 flex items-center gap-1.5">
            <Button variant="primary" size="sm" onClick={save} disabled={!!busy || !dirty}>
              {busy === "save" ? "Saving…" : "Save"}
            </Button>
            <Button variant="default" size="sm" onClick={test} disabled={!!busy || dirty}>
              {busy === "test" ? "Testing…" : "Test"}
            </Button>
            {note && (
              <span className={cx(
                "ml-1 flex items-center gap-1.5 text-[12.5px]",
                failed ? "text-bad" : "text-ok"
              )}>
                {failed ? <Warning size={11} weight="fill" /> : <Check size={11} weight="bold" />}
                <span className="console-text">{note}</span>
              </span>
            )}
            {dirty && !note && (
              <span className="ml-1 text-[11.5px] text-ink-3">Save to apply, then test.</span>
            )}
          </div>
        </div>
      )}
    </section>
  );
}
