/**
 * Tabs, on Radix.
 *
 * Keyboard support (arrow keys between triggers, `Home`/`End`, correct
 * `aria-controls`) is the reason this is not a row of buttons with local
 * state — the inspector and the dock both need it, and both are used without
 * a mouse.
 */
import type { ReactNode } from "react";
import * as T from "@radix-ui/react-tabs";

export const Tabs = T.Root;

export function TabsList({ children, className, label }: {
  children: ReactNode; className?: string; label: string;
}) {
  return (
    <T.List aria-label={label} className={className}>
      {children}
    </T.List>
  );
}

export function Tab({ value, children, className }: {
  value: string; children: ReactNode; className?: string;
}) {
  return (
    <T.Trigger value={value} className={className}>
      {children}
    </T.Trigger>
  );
}

export function TabPanel({ value, children, className }: {
  value: string; children: ReactNode; className?: string;
}) {
  return (
    <T.Content value={value} className={className}>
      {children}
    </T.Content>
  );
}
