import { expect, test } from "./fixtures";
import { gotoStudio } from "./helpers";

test.describe("narrow windows", () => {
  test("the studio gives each region a turn instead of stacking them", async ({ page }) => {
    await page.setViewportSize({ width: 900, height: 800 });
    await gotoStudio(page, "?job=demo-hindi-dub");

    await expect(page.getByTestId("studio")).toBeVisible();
    await expect(page.getByText("Republic Day address").first()).toBeVisible();

    // A project opens on its editor, not on the media pool.
    await page.getByTestId("dock-dialogue").click();
    await expect(page.getByTestId("dialogue-row").first()).toBeVisible();

    await page.getByTestId("compact-inspector").click();
    await expect(page.getByRole("tab", { name: "Voice" })).toBeVisible();
    await expect(page.getByTestId("dialogue-row")).toHaveCount(0);

    await page.getByTestId("compact-media").click();
    await expect(page.getByText("Start over")).toBeVisible();

    // Nothing should overflow the window horizontally, and nothing should be
    // clipped inside it either: the console hides its overflow, so a region
    // wider than the window disappears silently instead of scrolling.
    const overflow = await page.evaluate(() => ({
      page: document.documentElement.scrollWidth - window.innerWidth,
      studio: (() => {
        const el = document.querySelector('[data-testid="studio"]');
        return el ? el.scrollWidth - el.clientWidth : 0;
      })(),
    }));
    expect(overflow.page).toBeLessThanOrEqual(1);
    expect(overflow.studio).toBeLessThanOrEqual(1);
  });

  test("the studio fits a phone without clipping its controls", async ({ page }) => {
    await page.setViewportSize({ width: 390, height: 780 });
    await gotoStudio(page, "?job=demo-hindi-dub");
    await expect(page.getByTestId("studio")).toBeVisible();

    const clipped = await page.evaluate(() => {
      const el = document.querySelector('[data-testid="studio"]');
      return el ? el.scrollWidth - el.clientWidth : 0;
    });
    expect(clipped).toBeLessThanOrEqual(1);

    // The page tabs are how you move around the studio; all three must be
    // reachable, whatever the header had to give up to fit.
    const tabs = page.getByRole("navigation", { name: "Studio pages" });
    for (const name of ["Media", "Edit", "Deliver"]) {
      await expect(tabs.getByRole("button", { name, exact: true })).toBeVisible();
    }
  });

  test("the welcome page survives a phone-width window", async ({ page }) => {
    await page.setViewportSize({ width: 390, height: 780 });
    await page.goto("welcome");
    await expect(page.getByRole("heading", { level: 1 })).toBeVisible();
    await expect(page.getByTestId("welcome-enter").first()).toBeVisible();
    const overflow = await page.evaluate(
      () => document.documentElement.scrollWidth - window.innerWidth
    );
    expect(overflow).toBeLessThanOrEqual(1);
  });

  test("projects reflow to one column", async ({ page }) => {
    await page.setViewportSize({ width: 420, height: 800 });
    await page.addInitScript(() => localStorage.setItem("videotrans.seenWelcome", "1"));
    await page.goto("./");
    const first = page.getByTestId("project-card").first();
    const second = page.getByTestId("project-card").nth(1);
    const a = await first.boundingBox();
    const b = await second.boundingBox();
    expect(a && b && b.y > a.y).toBeTruthy();
  });
});
