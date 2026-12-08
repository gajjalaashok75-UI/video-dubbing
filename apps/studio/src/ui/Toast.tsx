/**
 * Toasts.
 *
 * A render that fails, a save that lands, a folder that cannot be written:
 * the console used to report all of these by mutating a line of text inside
 * whichever panel happened to be open. That is invisible if you are looking
 * at the timeline. This is the one place for a message that is not tied to
 * the control that caused it.
 */
import {
  createContext, useCallback, useContext, useMemo, useRef, useState,
  type ReactNode,
} from "react";
import { CheckCircle, Warning, Info, X } from "@phosphor-icons/react";
import { cx } from "@/lib/cx";

export type ToastTone = "info" | "good" | "bad";

interface Toast {
  id: number;
  tone: ToastTone;
  title: string;
  body?: string;
}

const ToastContext = createContext<{
  show: (t: { tone?: ToastTone; title: string; body?: string }) => void;
} | null>(null);

export function useToast() {
  const ctx = useContext(ToastContext);
  if (!ctx) throw new Error("useToast must be used inside <ToastHost>");
  return ctx;
}

export function ToastHost({ children }: { children: ReactNode }) {
  const [items, setItems] = useState<Toast[]>([]);
  const next = useRef(1);

  const dismiss = useCallback((id: number) => {
    setItems((list) => list.filter((t) => t.id !== id));
  }, []);

  const show = useCallback(
    ({ tone = "info", title, body }: { tone?: ToastTone; title: string; body?: string }) => {
      const id = next.current++;
      setItems((list) => [...list.slice(-3), { id, tone, title, body }]);
      window.setTimeout(() => dismiss(id), tone === "bad" ? 9000 : 4500);
    },
    [dismiss]
  );

  const value = useMemo(() => ({ show }), [show]);

  return (
    <ToastContext.Provider value={value}>
      {children}
      <div
        aria-live="polite"
        aria-atomic="false"
        className="pointer-events-none fixed bottom-3 right-3 z-[60] flex w-[min(360px,calc(100vw-24px))] flex-col gap-2"
      >
        {items.map((t) => (
          <div
            key={t.id}
            className={cx(
              "pointer-events-auto flex items-start gap-2 rounded-[3px] border bg-c-panel p-2.5 shadow-2xl",
              t.tone === "good" ? "border-c-good/45"
                : t.tone === "bad" ? "border-c-bad/50" : "border-c-rule"
            )}
            role={t.tone === "bad" ? "alert" : "status"}
          >
            <span className="mt-px shrink-0">
              {t.tone === "good" ? <CheckCircle size={14} weight="fill" className="text-c-good" />
                : t.tone === "bad" ? <Warning size={14} weight="fill" className="text-c-bad" />
                  : <Info size={14} weight="fill" className="text-c-accent" />}
            </span>
            <div className="min-w-0 flex-1">
              <p className="text-[12.5px] leading-snug text-c-text">{t.title}</p>
              {t.body && (
                <p className="console-text mt-0.5 text-[11.5px] leading-relaxed text-c-dim">
                  {t.body}
                </p>
              )}
            </div>
            <button
              type="button"
              onClick={() => dismiss(t.id)}
              aria-label="Dismiss"
              className="-mr-1 -mt-1 rounded-[3px] p-1 text-c-mute transition-colors hover:bg-c-hover hover:text-c-text"
            >
              <X size={12} />
            </button>
          </div>
        ))}
      </div>
    </ToastContext.Provider>
  );
}
