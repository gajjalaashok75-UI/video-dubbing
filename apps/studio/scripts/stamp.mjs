/**
 * Stamp the built interface with the source it came from.
 *
 * `web/` is committed so no deployment needs Node, which means it can drift
 * from `apps/studio/` silently. Comparing the two builds byte-for-byte was the
 * old guard, but the CSS minifier rounds colour literals differently on
 * different platforms (the same source produced `-.000433169` on one machine
 * and `-.00043314` on another), so that check failed on correct code.
 *
 * A hash of the source is deterministic everywhere and still catches the only
 * thing that matters: a build that predates the source it ships with.
 *
 *   node scripts/stamp.mjs           write ../../web/build.json
 *   node scripts/stamp.mjs --check   verify it matches, exit 1 if not
 */
import { createHash } from "node:crypto";
import { readFile, readdir, writeFile } from "node:fs/promises";
import { existsSync } from "node:fs";
import { join, relative, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const APP = resolve(fileURLToPath(new URL("..", import.meta.url)));
const ROOT = resolve(APP, "../..");
const OUT = join(ROOT, "web", "build.json");

const ROOTS = ["src"];
const FILES = [
  "index.html",
  "vite.config.ts",
  "tsconfig.json",
  "tsconfig.app.json",
  "tsconfig.node.json",
  "package.json",
  "package-lock.json",
];

async function walk(dir, acc) {
  for (const entry of await readdir(dir, { withFileTypes: true })) {
    const path = join(dir, entry.name);
    if (entry.isDirectory()) await walk(path, acc);
    else if (entry.isFile()) acc.push(path);
  }
  return acc;
}

async function sourceHash() {
  const paths = [];
  for (const r of ROOTS) await walk(join(APP, r), paths);
  for (const f of FILES) paths.push(join(APP, f));

  const rows = [];
  for (const path of paths.sort()) {
    const bytes = await readFile(path);
    rows.push(
      `${relative(APP, path)}\0${createHash("sha256").update(bytes).digest("hex")}`
    );
  }
  return createHash("sha256").update(rows.join("\n")).digest("hex");
}

const hash = await sourceHash();

if (process.argv.includes("--check")) {
  if (!existsSync(OUT)) {
    console.error("::error::web/build.json is missing. Run 'npm run build' and commit web/.");
    process.exit(1);
  }
  const stamp = JSON.parse(await readFile(OUT, "utf8"));
  if (stamp.source !== hash) {
    console.error(
      "::error::web/ is out of date with apps/studio/src. " +
        "Run 'cd apps/studio && npm run build' and commit the result."
    );
    console.error(`  committed ${stamp.source}`);
    console.error(`  source    ${hash}`);
    process.exit(1);
  }
  console.log(`web/ is current (${hash.slice(0, 12)}).`);
  process.exit(0);
}

if (!existsSync(join(ROOT, "web", "index.html"))) {
  console.error("web/index.html is missing; run the vite build before stamping.");
  process.exit(1);
}

// Keep the old timestamp when the source has not changed, so a rebuild of an
// unchanged tree does not dirty the working copy.
let builtAt = new Date().toISOString();
if (existsSync(OUT)) {
  try {
    const previous = JSON.parse(await readFile(OUT, "utf8"));
    if (previous.source === hash && previous.builtAt) builtAt = previous.builtAt;
  } catch {
    // A corrupt stamp is not worth failing over; rewrite it.
  }
}

await writeFile(
  OUT,
  `${JSON.stringify({ source: hash, builtAt, builtFrom: "apps/studio" }, null, 2)}\n`
);
console.log(`stamped web/ from ${hash.slice(0, 12)}`);
