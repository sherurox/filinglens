// Writes src/content/docs/project/ (git-ignored) from the repository's documents (FL-M10 T8), and
// src/data/numbers.json (git-ignored) with every number from docs/numbers.toml (T17).
// Runs before `astro dev` and `astro build`. It stops the build if a cited number or its bench
// file is missing. Diagrams are drawn here with Mermaid (MIT) in Playwright's Chromium, once per
// theme, so the page ships plain SVG and no diagram library.
import { execFileSync } from "node:child_process";
import { mkdirSync, readdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import { dirname, join } from "node:path";
import { chromium } from "@playwright/test";
import { documentPages, toPage } from "./docs-lib.mjs";

const site = new URL("..", import.meta.url).pathname;
const root = join(site, "..");
const out = join(site, "src/content/docs/project");

/** name -> { text, file }, from the same checker that CI runs on the documents. */
function citedNumbers() {
  const args = ["-m", "filinglens.bench.numbers", "sources"];
  try {
    const env = { ...process.env, PYTHONPATH: "src" };
    return JSON.parse(execFileSync("python3", args, { cwd: root, env, encoding: "utf8" }));
  } catch (error) {
    throw new Error(`cited numbers: ${error.stdout || error.message} (needs python3, 3.11 or newer)`);
  }
}

async function painter() {
  const browser = await chromium.launch();
  const page = await browser.newPage();
  await page.addScriptTag({ path: join(dirname(createRequire(import.meta.url).resolve("mermaid/package.json")), "dist/mermaid.min.js") });
  const one = (code, id, theme) =>
    page.evaluate(
      async ([source, svgId, name]) => {
        // Arial or its metric-compatible twin: the boxes are sized here and shown elsewhere.
        const font = "Arial, 'Liberation Sans', Helvetica, sans-serif";
        mermaid.initialize({ startOnLoad: false, theme: name, htmlLabels: false, fontFamily: font, themeVariables: { fontFamily: font } });
        return (await mermaid.render(svgId, source)).svg;
      },
      [code, id, theme],
    );
  return {
    draw: async (code, id) =>
      `<div class="diagram__light">${await one(code, `${id}-light`, "default")}</div>\n` +
      `<div class="diagram__dark">${await one(code, `${id}-dark`, "dark")}</div>`,
    close: () => browser.close(),
  };
}

const pages = documentPages(readdirSync(join(root, "docs/milestones")), readdirSync(join(root, "docs/adr")));
const slugOf = Object.fromEntries(pages.map((p) => [p.source, p.slug]));
const read = (file) => readFileSync(join(root, file), "utf8");
const numbers = citedNumbers();
writeFileSync(join(site, "src/data/numbers.json"), JSON.stringify(numbers)); // for pages that are not documents (T17)
const { draw, close } = await painter();
try {
  rmSync(out, { recursive: true, force: true });
  for (const p of pages) {
    const file = join(out, `${p.slug}.md`);
    mkdirSync(dirname(file), { recursive: true });
    writeFileSync(file, await toPage(p, read(p.source), { numbers, slugOf, draw, read }));
  }
} finally {
  await close();
}
console.log(`docs: ${pages.length} pages, ${Object.keys(numbers).length} numbers available`);
