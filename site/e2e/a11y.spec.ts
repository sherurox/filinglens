// Accessibility (FL-M10 T11, spec M10 Done when): axe finds nothing against WCAG 2.0, 2.1 and 2.2,
// levels A and AA, on every document page and on one page of each other type. The desktop run
// covers both color schemes. axe finds only part of the possible problems; a pass is a floor.
import AxeBuilder from "@axe-core/playwright";
import type { Page } from "@playwright/test";
import { readdirSync } from "node:fs";
import { documentPages } from "../scripts/docs-lib.mjs";
import { expect, test } from "./fixtures";

const names = (folder: string) => readdirSync(new URL(`../../docs/${folder}/`, import.meta.url));
const app = ["./", "companies/aapl/", "companies/bns/", "compare/?c=aapl,msft,jnj", "drift/", "gallery/", "ask/", "about/", "how-it-is-built/"];
const documents = documentPages(names("milestones"), names("adr")).map((d: { slug: string }) => `${d.slug}/`);

async function problems(page: Page) {
  const { violations, passes } = await new AxeBuilder({ page }).withTags(["wcag2a", "wcag2aa", "wcag21a", "wcag21aa", "wcag22aa"]).analyze();
  expect(passes.length).toBeGreaterThan(0); // axe did run
  return violations.flatMap((v) => v.nodes.map((n) => `${v.id}: ${n.html.slice(0, 160)}`));
}

for (const path of [...app, ...documents]) {
  test(`axe: ${path}`, async ({ page }, { project }) => {
    await page.goto(path);
    if (path.startsWith("compare/")) await expect(page.locator(".table-wrap")).toHaveCount(2); // drawn after loading
    // Measure settled colors: in the middle of a fade, a tile has neither its old nor its new contrast.
    await page.addStyleTag({ content: "*, *::before, *::after { transition: none !important; }" });
    // Scripts make wide code blocks and tables reachable by keyboard just after loading.
    const waiting = () => page.locator(".expressive-code pre, .sl-markdown-content table, .table-wrap").evaluateAll((all) => all.filter((e) => e.scrollWidth > e.clientWidth && !e.hasAttribute("tabindex")).length);
    await expect.poll(waiting).toBe(0);
    for (const colorScheme of project.name === "desktop" ? (["light", "dark"] as const) : (["light"] as const)) {
      await page.emulateMedia({ colorScheme });
      expect(await problems(page), colorScheme).toEqual([]);
    }
  });
}

test("axe reports a planted problem", async ({ page }) => {
  await page.goto("about/");
  await page.evaluate(() => document.querySelector("main")!.insertAdjacentHTML("beforeend", '<button id="planted"></button>'));
  expect(await problems(page)).toEqual([expect.stringMatching(/^button-name: .*planted/)]);
});
