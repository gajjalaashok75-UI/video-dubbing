import { expect, test } from "./fixtures";
import { seenWelcome } from "./helpers";

test.beforeEach(async ({ page }) => {
  await seenWelcome(page);
  await page.goto("./");
});

test("a returning visitor goes straight to their projects", async ({ page }) => {
  await expect(page).toHaveURL(/\/app\/$/);
  await expect(page.getByRole("heading", { name: "Projects" })).toBeVisible();
  await expect(page.getByTestId("project-card")).toHaveCount(3);
});

test("a project shows its languages, outputs and state", async ({ page }) => {
  const card = page.getByTestId("project-card").filter({ hasText: "Republic Day address" });
  await expect(card.getByText(/Hindi/)).toBeVisible();
  await expect(card.getByText("Ready")).toBeVisible();
  await expect(card.getByText(/2 outputs/)).toBeVisible();
  await expect(card.getByRole("button", { name: "Open" })).toBeVisible();
});

test("a failed project says why, in the row", async ({ page }) => {
  await expect(page.getByText("No speech found in the clip.")).toBeVisible();
});

test("search narrows the list", async ({ page }) => {
  await page.getByPlaceholder("Search").fill("tamil");
  await expect(page.getByTestId("project-card")).toHaveCount(1);
  await page.getByPlaceholder("Search").fill("nothing matches this");
  await expect(page.getByText(/Nothing matches/)).toBeVisible();
});

test("a new project can be named before it opens", async ({ page }) => {
  await page.getByRole("button", { name: "New project" }).first().click();
  const dialog = page.getByRole("dialog");
  await expect(dialog).toBeVisible();
  await dialog.getByLabel("Project name").fill("Budget review");
  await dialog.getByTestId("create-project").click();
  await expect(page).toHaveURL(/\/studio\?name=Budget%20review$/);
  await expect(page.getByTestId("studio")).toBeVisible();
});

test("deleting asks first, and names what it removes", async ({ page }) => {
  await page.getByRole("button", { name: "Delete Republic Day address" }).click();
  const dialog = page.getByRole("dialog");
  await expect(dialog.getByText(/cannot be undone/i)).toBeVisible();
  await dialog.getByRole("button", { name: "Keep it" }).click();
  await expect(page.getByTestId("project-card")).toHaveCount(3);
});

test("the rail reaches every screen", async ({ page }) => {
  await page.getByTestId("rail-models").click();
  await expect(page.getByRole("heading", { name: "Models", exact: true })).toBeVisible();

  // Studio is not a project-free destination: a direct visit asks for a
  // project before it will open the workspace.
  await page.getByTestId("rail-studio").click();
  const dialog = page.getByRole("dialog");
  await expect(dialog).toBeVisible();
  await expect(dialog.getByRole("heading", { name: "Start a project" })).toBeVisible();
  await dialog.getByLabel("Project name").fill("Rail check");
  await dialog.getByTestId("create-studio-project").click();
  await expect(page.getByTestId("studio")).toBeVisible();

  // About is the welcome page, which has no rail of its own.
  await page.getByTestId("rail-about").click();
  await expect(page).toHaveURL(/\/welcome$/);
});
