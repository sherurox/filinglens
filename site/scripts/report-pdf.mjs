// Prints the built tech report page to a PDF next to it (FL-M10 T13, spec M10.7). Part of every
// build, so the PDF always holds the same text and numbers as the page.
import { readFileSync, writeFileSync } from "node:fs";
import { chromium } from "@playwright/test";
import { preview } from "astro";
import { BASE } from "./docs-lib.mjs";

const site = new URL("..", import.meta.url).pathname;
const file = `${site}dist/tech-report/filinglens-tech-report.pdf`;
const server = await preview({ root: site, server: { port: 4331 }, logLevel: "error" });
const browser = await chromium.launch();
try {
  const page = await browser.newPage({ colorScheme: "light", reducedMotion: "reduce" });
  await page.goto(`http://localhost:${server.port}${BASE}/tech-report/`);
  await page.evaluate(() => document.fonts.ready);
  // Links must work from a file on somebody's computer, not point at this preview server.
  await page.locator("main a[href]").evaluateAll((links) => {
    for (const a of links) if (!a.getAttribute("href").startsWith("#")) a.href = a.href.replace(location.origin, "https://sherurox.github.io");
  });
  const small = "font: 8px sans-serif; color: #555; width: 100%; padding: 0 0.8in; display: flex; justify-content: space-between";
  const pdf = await page.pdf({
    format: "Letter",
    margin: { top: "0.8in", bottom: "0.8in", left: "0.8in", right: "0.8in" },
    tagged: true,
    outline: true,
    displayHeaderFooter: true,
    headerTemplate: "<span></span>",
    footerTemplate: `<div style="${small}"><span>FilingLens tech report</span><span class="pageNumber"></span></div>`,
  });
  writeFileSync(file, pdf);
} finally {
  await browser.close();
  await server.stop();
}
const text = readFileSync(file);
if (text.includes("localhost")) throw new Error("the PDF links to the preview server");
console.log(`tech report: ${text.length} bytes`);
