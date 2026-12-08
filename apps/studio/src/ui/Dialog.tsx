/**
 * Dialogs, on Radix.
 *
 * The hand-rolled overlays this replaces did not trap focus, did not restore
 * it on close, and did not mark the rest of the page inert. All three matter
 * in an application that is entirely keyboard-driven.
 */
import type { ReactNode } from "react";
import * as D from "@radix-ui/react-dialog";
import { X } from "@phosphor-icons/react";
import { cx } from "@/lib/cx";

export function Dialog({
  open, onOpenChange, title, description, children, footer, className, closeLabel = "Close",
}: {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  title: ReactNode;
  description?: ReactNode;
  children?: ReactNode;
  footer?: ReactNode;
  className?: string;
  closeLabel?: string;
}) {
  return (
    <D.Root open={open} onOpenChange={onOpenChange}>
      <D.Portal>
        <D.Overlay className="fixed inset-0 z-50 bg-black/65" />
        <D.Content
          className={cx(
            "fixed left-1/2 top-1/2 z-50 w-[min(460px,calc(100vw-32px))] -translate-x-1/2 -translate-y-1/2",
            "rounded-[3px] border border-c-rule bg-c-panel p-4 text-c-text shadow-2xl focus:outline-none",
            className
          )}
        >
          <div className="flex items-start gap-3">
            <div className="min-w-0 flex-1">
              <D.Title className="text-[14px] font-medium text-c-text">{title}</D.Title>
              {description && (
                <D.Description className="mt-1 text-[12px] leading-relaxed text-c-dim">
                  {description}
                </D.Description>
              )}
            </div>
            <D.Close
              aria-label={closeLabel}
              className="-mr-1 -mt-1 rounded-[3px] p-1.5 text-c-mute transition-colors hover:bg-c-hover hover:text-c-text"
            >
              <X size={13} />
            </D.Close>
          </div>
          {children && <div className="mt-3">{children}</div>}
          {footer && <div className="mt-4 flex items-center gap-2">{footer}</div>}
        </D.Content>
      </D.Portal>
    </D.Root>
  );
}
