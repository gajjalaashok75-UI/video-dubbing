import { useCallback, useEffect, useState } from "react";

export type Theme = "light" | "dark";
const KEY = "videotrans.theme";

function initial(): Theme {
  if (typeof document === "undefined") return "dark";
  const set = document.documentElement.getAttribute("data-theme");
  if (set === "light" || set === "dark") return set;
  return window.matchMedia?.("(prefers-color-scheme: light)").matches ? "light" : "dark";
}

/**
 * The welcome page and the shell are dual-theme; the studio is not, by design
 * (see index.css). This only ever writes the document attribute, so a page
 * that ignores it keeps its own palette.
 */
export function useTheme() {
  const [theme, setTheme] = useState<Theme>(initial);

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
  }, [theme]);

  const toggle = useCallback(() => {
    setTheme((t) => {
      const next: Theme = t === "dark" ? "light" : "dark";
      try {
        localStorage.setItem(KEY, next);
      } catch {
        /* private mode: the choice lasts the session, which is enough */
      }
      return next;
    });
  }, []);

  return { theme, toggle };
}

export const WELCOME_KEY = "videotrans.seenWelcome";

export const seenWelcome = () => {
  try {
    return localStorage.getItem(WELCOME_KEY) === "1";
  } catch {
    return true; // no storage: do not trap the user on a page they cannot dismiss
  }
};

export const markWelcomeSeen = () => {
  try {
    localStorage.setItem(WELCOME_KEY, "1");
  } catch {
    /* nothing to do; the gate falls back to "seen" next time */
  }
};
