/**
 * Screenshot a route, for the docs and for eyeballing a change.
 *
 *   node e2e/screenshot.mjs <path> <out.png> [width] [height] [full] [scheme]
 *
 * Requires the dev server (and the mock engine, for populated screens):
 *   node e2e/mock-api.mjs & npx vite &
 */
import { chromium } from "@playwright/test";

const [, , route, out, w = "1440", h = "900", full = "1", scheme = "dark"] = process.argv;
if (!route || !out) {
  console.error("usage: node e2e/screenshot.mjs <path> <out.png> [w] [h] [full] [scheme]");
  process.exit(1);
}

const browser = await chromium.launch();
const page = await browser.newPage({
  viewport: { width: Number(w), height: Number(h) },
  colorScheme: scheme,
});
const errors = [];
page.on("console", (m) => { if (m.type() === "error") errors.push(m.text()); });
page.on("pageerror", (e) => errors.push(String(e)));

// The welcome page is gated on a first-run flag; screenshots of everything
// else need it set, or the app redirects there.
if (route !== "/welcome") {
  await page.addInitScript(() => localStorage.setItem("videotrans.seenWelcome", "1"));
}
await page.goto(`http://localhost:5173/app${route}`, { waitUntil: "networkidle" });
// The landing page is a lazy chunk, so a fixed wait catches its fallback on a
// cold dev server. Wait for the route to paint, then let fonts settle.
await page
  .waitForFunction(
    () => {
      const t = document.body.innerText.trim();
      return t.length > 0 && !/^loading$/i.test(t);
    },
    null,
    { timeout: 15000 }
  )
  .catch(() => {});
await page.waitForTimeout(400);
await page.screenshot({ path: out, fullPage: full === "1" });
console.log(errors.length ? `console errors:\n${errors.join("\n")}` : "no console errors");
await browser.close();
