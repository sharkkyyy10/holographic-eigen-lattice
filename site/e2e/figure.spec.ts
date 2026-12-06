import { expect, type Page, test } from "@playwright/test";

const snap = (page: Page) => page.locator("#hologram").evaluate((c: HTMLCanvasElement) => c.toDataURL());

test.describe("hologram figure", () => {
  test.use({ reducedMotion: "reduce" });

  test("the layer slider morphs the shape", async ({ page }) => {
    await page.goto("/");
    const readout = page.locator("#readout");
    await expect(readout).toHaveAttribute("data-layer", "6");
    const full = await snap(page);
    await page.locator("#layer").fill("0");
    await expect(readout).toHaveAttribute("data-layer", "1");
    await expect(readout).toContainText("first 8 bands");
    expect(await snap(page)).not.toBe(full);
  });

  test("the crease toggle changes the render", async ({ page }) => {
    await page.goto("/");
    await page.getByLabel("bracket").check();
    await expect(page.locator("#figure-root")).toHaveAttribute("data-model", "bracket");
    const readout = page.locator("#readout");
    await expect(readout).toHaveAttribute("data-layer", "6");
    await page.locator("#layer").fill("1");
    await expect(readout).toHaveAttribute("data-layer", "2");
    const pinned = await snap(page);
    await page.getByLabel("Pin sharp creases").uncheck();
    await expect(readout).toHaveAttribute("data-mode", "plain");
    expect(await snap(page)).not.toBe(pinned);
  });

  test("the results chart draws every method", async ({ page }) => {
    await page.goto("/");
    await expect(page.locator("#chart g[data-method]")).toHaveCount(4);
    await expect(page.locator("#results-body tr").first()).toBeVisible();
  });
});

test("replay streams layers in at the chosen bandwidth", async ({ page }) => {
  await page.goto("/");
  const readout = page.locator("#readout");
  await expect(readout).toHaveAttribute("data-layer", /[1-6]/);
  await page.locator("#bandwidth").fill("100");
  await page.locator("#replay").click();
  await expect(readout).toHaveAttribute("data-layer", "6", { timeout: 10_000 });
});

test.describe("band merge demo", () => {
  test.use({ reducedMotion: "reduce" });

  test("shows a clean merge, a conflict scenario and the band map", async ({ page }) => {
    await page.goto("/");
    const readout = page.locator("#merge-readout");
    await expect(readout).toHaveAttribute("data-conflicts", "0");
    const merged = page.locator("#pane-merged");
    const plain = await merged.evaluate((c: HTMLCanvasElement) => c.toDataURL());
    await page.getByLabel("Show band map").check();
    await expect(page.locator("#merge-root")).toHaveAttribute("data-map", "on");
    expect(await merged.evaluate((c: HTMLCanvasElement) => c.toDataURL())).not.toBe(plain);
    await page.getByLabel("pose + counter-pose").check();
    await expect(readout).not.toHaveAttribute("data-conflicts", "0");
    await expect(readout).toContainText("band conflicts");
  });
});

test("search by ear ranks the remeshed twin first", async ({ page }) => {
  await page.goto("/");
  await page.locator('#sound-tiles button[data-name="knot"]').click();
  const results = page.locator("#sound-results");
  await expect(results).toHaveAttribute("data-query", "knot");
  await expect(results.locator("li").nth(1)).toHaveAttribute("data-name", "knot_remeshed");
  await expect(page.locator("#sound-download")).toBeVisible();
});
