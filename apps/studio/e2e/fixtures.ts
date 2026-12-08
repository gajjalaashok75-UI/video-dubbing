import { test as base } from "@playwright/test";

/**
 * Every test starts from the mock's seed state. The mock is one process with
 * one demo project, so without this a cut phrase or a deleted project leaks
 * into whichever test runs next.
 */
export const test = base.extend({
  page: async ({ page, baseURL }, use) => {
    await page.request.post(new URL("/__reset", baseURL).toString());
    await use(page);
  },
});

export { expect } from "@playwright/test";
