import { expect, test } from "./fixtures";
import { seenWelcome } from "./helpers";

test("the models page lists what can be chosen, and what is missing", async ({ page }) => {
  await seenWelcome(page);
  await page.goto("setup");

  await expect(page.getByRole("heading", { name: "Models", exact: true })).toBeVisible();
  await expect(page.getByText("This machine can render a dub.")).toBeVisible();

  for (const stage of [
    "Speech recognition",
    "Translation",
    "Voice synthesis quality",
    "Voice cloning model",
    "Lip sync",
  ]) {
    await expect(page.getByRole("heading", { name: stage })).toBeVisible();
  }

  // A model that is not downloaded says so, rather than looking available.
  await expect(page.getByText(/Not downloaded/)).toBeVisible();
  await expect(page.getByText("Gated: accept its licence on Hugging Face.")).toBeVisible();

  // Nothing to save until something changes.
  await expect(page.getByRole("button", { name: "Save models" })).toBeDisabled();
});

test("choosing a different model enables saving", async ({ page }) => {
  await seenWelcome(page);
  await page.goto("setup");
  await page.getByRole("button", { name: /faster-whisper small/ }).click();
  await expect(page.getByRole("button", { name: "Save models" })).toBeEnabled();
});

test("the output folder is shown and explained", async ({ page }) => {
  await seenWelcome(page);
  await page.goto("setup");
  await expect(page.getByText("Where finished videos go")).toBeVisible();
  await expect(page.getByText(/Created on first render/)).toBeVisible();
});
