import { writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { Page } from "@playwright/test";

/** Every screen but the welcome page is behind the first-run flag. */
export async function seenWelcome(page: Page) {
  await page.addInitScript(() => {
    localStorage.setItem("videotrans.seenWelcome", "1");
  });
}

export async function gotoStudio(page: Page, query = "") {
  await seenWelcome(page);
  await page.goto(`studio${query}`);
}

/** The naming dialog opens when a render finishes; close it to keep going. */
export async function dismissNaming(page: Page) {
  const keep = page.getByRole("button", { name: "Keep as is" });
  if (await keep.isVisible().catch(() => false)) await keep.click();
}

/**
 * A WAV the browser can decode, written at run time because `*.wav` is
 * git-ignored (generated audio) and a committed binary would rot silently.
 * The mock ignores the bytes; only the name and the mime type matter here.
 */
export function clipFixture(seconds = 2): string {
  const rate = 8000;
  const n = Math.round(rate * seconds);
  const data = Buffer.alloc(n);
  for (let i = 0; i < n; i++) {
    data[i] = 128 + Math.round(Math.sin((2 * Math.PI * 220 * i) / rate) * 60);
  }
  const head = Buffer.alloc(44);
  head.write("RIFF", 0);
  head.writeUInt32LE(36 + n, 4);
  head.write("WAVE", 8);
  head.write("fmt ", 12);
  head.writeUInt32LE(16, 16);
  head.writeUInt16LE(1, 20);
  head.writeUInt16LE(1, 22);
  head.writeUInt32LE(rate, 24);
  head.writeUInt32LE(rate, 28);
  head.writeUInt16LE(1, 32);
  head.writeUInt16LE(8, 34);
  head.write("data", 36);
  head.writeUInt32LE(n, 40);
  const path = join(tmpdir(), "videotrans-fixture.wav");
  writeFileSync(path, Buffer.concat([head, data]));
  return path;
}
