import { expect, test } from "./fixtures";
import { clipFixture, dismissNaming, gotoStudio, seenWelcome } from "./helpers";

test.describe("the studio", () => {
  test("an empty studio points at the one useful action", async ({ page }) => {
    await gotoStudio(page);
    await expect(page.getByTestId("studio")).toBeVisible();
    await expect(page.getByText("No clip in the viewer")).toBeVisible();
    // Not a disabled Render button: the action is to get a clip in.
    await expect(page.getByTestId("render")).toHaveText(/Import a clip/);
    await expect(page.getByText("No phrases yet", { exact: false })).toHaveCount(0);
  });

  test("import, configure and render, then the phrase list appears", async ({ page }) => {
    await gotoStudio(page);
    await page.setInputFiles('[data-testid="clip-input"]', clipFixture());
    await expect(page.getByText("videotrans-fixture.wav").first()).toBeVisible();
    await expect(page.getByTestId("render")).toHaveText(/Render dub video/);

    await page.getByTestId("render").click();
    await expect(page.getByTestId("render")).toHaveCount(0);
    await expect(page.getByText("Render complete").first()).toBeVisible({ timeout: 30_000 });
    await dismissNaming(page);

    await page.getByTestId("dock-dialogue").click();
    await expect(page.getByTestId("dialogue-row")).toHaveCount(6);
    await expect(page.getByText("6 phrases")).toBeVisible();
  });

  test("a saved project reopens with its timeline, speakers and report", async ({ page }) => {
    await gotoStudio(page, "?job=demo-hindi-dub");
    await expect(page.getByText("Republic Day address").first()).toBeVisible();

    await page.getByTestId("dock-dialogue").click();
    await expect(page.getByTestId("dialogue-row")).toHaveCount(6);

    await page.getByTestId("dock-speakers").click();
    await expect(page.getByText("Speaker 1")).toBeVisible();
    await expect(page.getByText(/4.1s of clean speech/)).toBeVisible();

    await page.getByTestId("dock-report").click();
    await expect(page.getByTestId("report")).toBeVisible();
    const report = page.getByTestId("report");
    await expect(report.getByText("2 warnings")).toBeVisible();
    await expect(report.getByText("Voice match")).toBeVisible();
    await expect(report.getByText("faster-whisper large-v3")).toBeVisible();
  });

  test("one phrase can be rewritten without touching the rest", async ({ page }) => {
    await gotoStudio(page, "?job=demo-hindi-dub");
    await page.getByTestId("dock-dialogue").click();
    const row = page.getByTestId("dialogue-row").first();

    await row.getByTitle("Edit this phrase").click();
    const box = page.locator("#phrase-0");
    await expect(box).toBeVisible();
    await box.fill("यह एक नया वाक्य है");
    await row.getByRole("button", { name: "Re-speak" }).click();

    await expect(page.getByText(/Spoken in/)).toBeVisible();
    await expect(row.getByText("यह एक नया वाक्य है")).toBeVisible();
  });

  test("a take can be re-rolled, cut and fitted", async ({ page }) => {
    await gotoStudio(page, "?job=demo-hindi-dub");
    await page.getByTestId("dock-dialogue").click();
    const row = page.getByTestId("dialogue-row").first();

    await row.getByLabel("Another take").click();
    await expect(page.getByText(/Spoken in/)).toBeVisible();

    await row.getByLabel("Fit to slot").click();
    await expect(page.getByText(/slot/).last()).toBeVisible();

    await row.getByLabel("Cut this phrase").click();
    await expect(row.getByText("cut", { exact: true })).toBeVisible();
  });

  test("the problems filter keeps only phrases that overrun", async ({ page }) => {
    await gotoStudio(page, "?job=demo-hindi-dub");
    await page.getByTestId("dock-dialogue").click();
    await page.getByRole("button", { name: /Problems/ }).click();
    const rows = page.getByTestId("dialogue-row");
    await expect(rows.first()).toBeVisible();
    for (const row of await rows.all()) {
      await expect(row.getByText(/tight|overruns/)).toBeVisible();
    }
  });

  test("the files panel lists what the run left on disk, and plays it", async ({ page }) => {
    await gotoStudio(page, "?job=demo-hindi-dub");
    await page.getByTestId("dock-files").click();
    const files = page.getByTestId("files");
    await expect(files).toBeVisible();

    // Grouped, so a stem is not confused with a deliverable.
    await expect(files.getByText("Deliverables")).toBeVisible();
    await expect(files.getByText("Stems")).toBeVisible();
    await expect(files.getByText("Final video")).toBeVisible();
    await expect(files.getByText("Background and effects")).toBeVisible();

    // A text export is offered without a size, because it is generated on
    // request rather than stored.
    const srt = files.locator("li", { hasText: "Translated subtitles (SRT)" });
    await expect(srt.getByText(/generated on request/)).toBeVisible();

    // Audio plays in place instead of leaving the studio.
    await files.getByLabel("Play Dubbed dialogue").click();
    await expect(files.locator("audio")).toBeVisible();
  });

  test("undo says how many edits are left, and counts down", async ({ page }) => {
    await gotoStudio(page, "?job=demo-hindi-dub");
    await page.getByTestId("dock-dialogue").click();

    const row = page.getByTestId("dialogue-row").first();
    await row.getByTitle("Edit this phrase").click();
    await page.locator("#phrase-0").fill("यह एक नया वाक्य है");
    await row.getByRole("button", { name: "Re-speak" }).click();
    await expect(page.getByText(/Spoken in/)).toBeVisible();

    // The depth is the server's, not a guess: the button carries it, so a run
    // with nothing left says so instead of failing with a 409.
    const undo = page.getByLabel(/Undo the last phrase edit, \d+ left/);
    await expect(undo).toBeEnabled();
    const left = Number((await undo.getAttribute("aria-label"))?.match(/(\d+) left/)?.[1]);
    expect(left).toBeGreaterThan(0);

    await undo.click();
    if (left > 1) {
      await expect(page.getByLabel(`Undo the last phrase edit, ${left - 1} left`)).toBeVisible();
    } else {
      await expect(page.getByLabel("Nothing to undo")).toBeDisabled();
    }
  });

  test("a reopened project can still be watched, not just heard", async ({ page }) => {
    await gotoStudio(page, "?job=demo-hindi-dub");
    // The viewer opened on the dub; switching to Source must reach the clip
    // the engine kept, not an empty blob it no longer has.
    await page.getByTestId("viewer-source").click();
    await expect(page.getByTestId("viewer-media")).toHaveAttribute(
      "src", /\/jobs\/demo-hindi-dub\/source/);
  });

  test("moving a sound setting marks the finished picture out of date", async ({ page }) => {
    await gotoStudio(page, "?job=demo-hindi-dub");
    // Nothing has moved yet, so the bar is not blaming a setting.
    await expect(page.getByText(/Settings changed since this render/)).toHaveCount(0);

    const inspector = page.getByRole("region", { name: "Inspector" });
    await inspector.getByRole("tab", { name: "Sound" }).click();
    // Wait for the engine's default to land, then move it away from the value
    // the render was made with.
    const keep = page.getByLabel("Preserve the original soundtrack");
    await expect(keep).toBeChecked();
    await keep.click();

    // The render on disk no longer matches, so the bar says why and offers
    // the run that would settle it, rather than calling the picture current.
    await expect(page.getByText(/Settings changed since this render/)).toBeVisible();
    await expect(page.getByRole("button", { name: /^Render/ })).toBeEnabled();
  });

  test("a subtitle run is not called stale by a sound setting it ignores", async ({ page }) => {
    await gotoStudio(page, "?job=demo-subtitles");
    const inspector = page.getByRole("region", { name: "Inspector" });
    await inspector.getByRole("tab", { name: "Sound" }).click();
    const keep = page.getByLabel("Preserve the original soundtrack");
    await expect(keep).toBeChecked();
    await keep.click();
    await expect(page.getByText(/Settings changed since this render/)).toHaveCount(0);
    await expect(page.getByRole("button", { name: "Up to date" })).toBeDisabled();
  });

  test("the inspector is organised in four tabs", async ({ page }) => {
    await gotoStudio(page, "?job=demo-hindi-dub");
    const inspector = page.getByRole("region", { name: "Inspector" });
    await expect(inspector.getByRole("tab", { name: "Source" })).toBeVisible();
    await inspector.getByRole("tab", { name: "Voice" }).click();
    await expect(inspector.getByText("Output language")).toBeVisible();
    await inspector.getByRole("tab", { name: "Sound" }).click();
    await expect(inspector.getByText("Original soundtrack")).toBeVisible();
    await inspector.getByRole("tab", { name: "Output" }).click();
    await expect(inspector.getByText("Dub video").first()).toBeVisible();
    await expect(inspector.getByText("Voice-over")).toBeVisible();
  });

  test("the pages preset what you are doing", async ({ page }) => {
    await gotoStudio(page, "?job=demo-hindi-dub");
    await page.getByRole("button", { name: "Edit", exact: true }).click();
    await expect(page.getByTestId("dialogue-list")).toBeVisible();
    await page.getByRole("button", { name: "Deliver", exact: true }).click();
    await expect(page.getByTestId("report")).toBeVisible();
  });
});

test.describe("no clip to edit", () => {
  test("the dock explains what would create a phrase timeline", async ({ page }) => {
    await seenWelcome(page);
    await page.goto("studio");
    await page.getByTestId("dock-dialogue").click();
    await expect(page.getByText("No phrase timeline yet")).toBeVisible();
  });
});
