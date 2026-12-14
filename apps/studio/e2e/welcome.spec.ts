import { expect, test } from "./fixtures";

test.describe("first run", () => {
  test("a new visitor is introduced before the workspace", async ({ page }) => {
    await page.goto("./");
    await expect(page).toHaveURL(/\/welcome$/);
    await expect(page.getByTestId("welcome")).toBeVisible();
    await expect(
      page.getByRole("heading", { level: 1, name: /Dub a video into Indian languages/i })
    ).toBeVisible();
  });

  test("the page covers the product, not just the feature list", async ({ page }) => {
    await page.goto("welcome");
    for (const heading of [
      /One pipeline, four ways to finish/i,
      /Four models/i,
      /Twelve Indian languages/i,
      /A studio, not a progress bar/i,
      /does not leave the machine/i,
      /desktop app, a container/i,
    ]) {
      await expect(page.getByRole("heading", { name: heading })).toBeVisible();
    }
    // The claims that would be wrong on a machine without the optional pieces
    // are stated as optional, not as defaults.
    await expect(page.getByText(/Off by default/i)).toBeVisible();
  });

  test("entering the studio records the visit and lands on projects", async ({ page }) => {
    await page.goto("welcome");
    await page.getByTestId("welcome-enter").click();
    await expect(page).toHaveURL(/\/app\/?$/);
    await expect(page.getByRole("heading", { name: "Projects" })).toBeVisible();
    expect(await page.evaluate(() => localStorage.getItem("videotrans.seenWelcome"))).toBe("1");
  });

  test("the theme toggle switches the page palette", async ({ page }) => {
    await page.goto("welcome");
    const html = page.locator("html");
    const before = await html.getAttribute("data-theme");
    await page.getByRole("button", { name: /Switch to (light|dark) theme/i }).click();
    await expect(html).not.toHaveAttribute("data-theme", before ?? "dark");
  });

  test("every navigation anchor resolves to a section", async ({ page }) => {
    await page.goto("welcome");
    for (const id of ["how", "languages", "editing", "privacy", "deploy"]) {
      await expect(page.locator(`#${id}`)).toHaveCount(1);
    }
  });
});
