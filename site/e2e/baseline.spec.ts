import AxeBuilder from "@axe-core/playwright";
import { expect, test } from "@playwright/test";

test("home loads with no console errors and no failed requests", async ({ page }) => {
  const errors: string[] = [];
  const failed: string[] = [];
  page.on("console", (m) => {
    if (m.type() === "error") errors.push(m.text());
  });
  page.on("pageerror", (e) => errors.push(e.message));
  page.on("requestfailed", (r) => failed.push(r.url()));
  page.on("response", (r) => {
    if (r.status() >= 400) failed.push(`${r.status()} ${r.url()}`);
  });
  await page.goto("/");
  await page.waitForLoadState("networkidle");
  expect(errors).toEqual([]);
  expect(failed).toEqual([]);
});

test("title starts with Holographic Eigen-Lattice", async ({ page }) => {
  await page.goto("/");
  expect(await page.title()).toMatch(/^Holographic Eigen-Lattice/);
});

test("axe reports no serious or critical violations", async ({ page }) => {
  await page.goto("/");
  await page.waitForLoadState("networkidle");
  const results = await new AxeBuilder({ page }).analyze();
  const bad = results.violations.filter((v) => v.impact === "serious" || v.impact === "critical");
  expect(bad.map((v) => `${v.id}: ${v.help}`)).toEqual([]);
});

test.describe("reduced motion", () => {
  test.use({ reducedMotion: "reduce" });
  test("disables autoplaying animation", async ({ page }) => {
    await page.goto("/");
    await expect(page.locator("html")).toHaveAttribute("data-motion", "off");
  });
});

test("the band slider responds to input", async ({ page }) => {
  await page.goto("/");
  const out = page.locator("#bands-out");
  await expect(out).toHaveText("all bands");
  await page.locator("#bands").fill("0");
  await expect(out).toHaveText("first 8 bands");
});
