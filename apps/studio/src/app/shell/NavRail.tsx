/**
 * The rail.
 *
 * One navigation for every screen, always the console's material: a dark
 * strip reads as the application's frame whether the page beside it is paper
 * or the studio. Labels are short because the rail is 64px wide; each button
 * carries a real tooltip for the full name.
 */
import { Link } from "react-router-dom";
import {
  FolderOpen, FilmSlate, Cube, Info, GearSix,
} from "@phosphor-icons/react";
import { Hint } from "@/ui/Tooltip";
import { Mark } from "@/components/console";
import { cx } from "@/lib/cx";

export type RailKey = "projects" | "studio" | "models" | "about";

const ITEMS: { key: RailKey; to: string; label: string; hint: string; icon: typeof FolderOpen }[] = [
  { key: "projects", to: "/", label: "Projects", hint: "Projects — everything you have dubbed", icon: FolderOpen },
  { key: "studio", to: "/studio", label: "Studio", hint: "Studio — import a clip and dub it", icon: FilmSlate },
  { key: "models", to: "/setup", label: "Models", hint: "Models — what is installed on this machine", icon: Cube },
  { key: "about", to: "/welcome", label: "About", hint: "About VideoTrans", icon: Info },
];

export function NavRail({
  active, onSettings, version,
}: {
  active: RailKey;
  onSettings?: () => void;
  version?: string;
}) {
  return (
    <nav
      aria-label="Main"
      className="flex w-[64px] shrink-0 flex-col items-center gap-1 border-r border-c-edge bg-c-panel px-1.5 py-2"
    >
      <Link to="/" className="mb-2 grid size-9 place-items-center rounded-[4px] text-c-text" aria-label="VideoTrans">
        <Mark className="size-[16px]" />
      </Link>

      {ITEMS.map((item) => {
        const current = item.key === active;
        return (
          <Hint key={item.key} label={item.hint} side="right">
            <Link
              to={item.to}
              aria-current={current ? "page" : undefined}
              data-active={current}
              data-testid={`rail-${item.key}`}
              className="rail-btn"
            >
              <item.icon size={17} weight={current ? "fill" : "regular"} />
              <span className="w-full truncate text-center leading-none">{item.label}</span>
            </Link>
          </Hint>
        );
      })}

      <div className="mt-auto flex flex-col items-center gap-1">
        {onSettings && (
          <Hint label="Settings" side="right">
            <button
              type="button"
              onClick={onSettings}
              aria-label="Settings"
              className={cx("rail-btn")}
            >
              <GearSix size={17} />
              Settings
            </button>
          </Hint>
        )}
        {version && <span className="pb-1 text-[9px] tracking-wide text-c-mute">{version}</span>}
      </div>
    </nav>
  );
}
