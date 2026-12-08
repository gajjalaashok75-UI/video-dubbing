/**
 * Tooltips, on Radix.
 *
 * The old interface documented most of its controls in a native `title`
 * attribute: a one-to-two second delay, no keyboard access, and no styling.
 * Every icon-only button in the studio now has a real hint.
 */
import type { ReactNode } from "react";
import * as T from "@radix-ui/react-tooltip";

export const TooltipProvider = T.Provider;

export function Hint({
  label, children, side = "bottom", delay = 250,
}: {
  label: ReactNode;
  children: ReactNode;
  side?: "top" | "right" | "bottom" | "left";
  delay?: number;
}) {
  if (!label) return <>{children}</>;
  return (
    <T.Root delayDuration={delay}>
      <T.Trigger asChild>{children}</T.Trigger>
      <T.Portal>
        <T.Content
          side={side}
          sideOffset={6}
          collisionPadding={8}
          className="z-[70] max-w-[260px] rounded-[3px] border border-c-rule bg-c-raise px-2 py-1.5 text-[11.5px] leading-snug text-c-text shadow-xl"
        >
          {label}
          <T.Arrow className="fill-c-raise" width={9} height={5} />
        </T.Content>
      </T.Portal>
    </T.Root>
  );
}
