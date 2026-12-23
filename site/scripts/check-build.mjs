// After `astro build`: one built page per company in the export, and nothing extra.
// Also one compare file per company, and one gallery entry per question of the recorded test run
// (bench/agent_run_test_test.json) and one entry per recorded Ask answer. Prints a JSON summary; exits 1 on any mismatch (FL-M9 T11-T13
// checks, spec M9 Done-when D1). FL-M10 T8: every document page is built, with all its diagrams
// and with every marked number linked to its bench file.
import { existsSync, readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { documentPages } from "./docs-lib.mjs";

const root = new URL("..", import.meta.url).pathname;
const index = JSON.parse(readFileSync(join(root, "src/data/export/index.json"), "utf8"));
const exportFiles = readdirSync(join(root, "src/data/export/companies")).filter((f) => f.endsWith(".json"));
const pagesDir = join(root, "dist/companies");
const builtDirs = existsSync(pagesDir) ? readdirSync(pagesDir, { withFileTypes: true }).filter((d) => d.isDirectory()) : [];

const missing = index.companies
  .filter((e) => !existsSync(join(pagesDir, e.slug, "index.html")))
  .map((e) => e.slug);
const slugs = new Set(index.companies.map((e) => e.slug));
const extra = builtDirs.map((d) => d.name).filter((s) => !slugs.has(s));

function countHtml(dir) {
  let n = 0;
  for (const d of readdirSync(dir, { withFileTypes: true })) {
    if (d.isDirectory()) n += countHtml(join(dir, d.name));
    else if (d.name.endsWith(".html")) n += 1;
  }
  return n;
}

const compareDir = join(root, "dist/compare-data");
const compareMissing = index.companies.filter((e) => !existsSync(join(compareDir, `${e.slug}.json`))).map((e) => e.slug);
const run = JSON.parse(readFileSync(join(root, "../bench/agent_run_test_test.json"), "utf8"));
const read = (page) => {
  const file = join(root, "dist", page, "index.html");
  return existsSync(file) ? readFileSync(file, "utf8") : "";
};
const gallery = read("gallery");
const count = (text, page = gallery) => page.split(text).length - 1;
const recorded = JSON.parse(readFileSync(join(root, "src/data/ask_recorded.json"), "utf8"));
const appPagesMissing = ["ask", "compare", "drift", "gallery", "how-it-is-built"].filter((p) => read(p) === "");

const names = (folder) => readdirSync(join(root, "../docs", folder));
const documents = documentPages(names("milestones"), names("adr")).map((p) => {
  const text = readFileSync(join(root, "..", p.source), "utf8");
  const html = read(p.slug);
  return {
    slug: p.slug,
    built: html !== "",
    numbers: count("<!--/n-->", text) - count('title="Measured in bench/', html),
    diagrams: count("```mermaid", text) - count('<figure class="diagram', html),
    left: count("<!--n:", html),
  };
});
const documentProblems = documents.filter((d) => !d.built || d.numbers !== 0 || d.diagrams !== 0 || d.left !== 0);

const summary = {
  export_index_companies: index.companies.length,
  export_company_files: exportFiles.length,
  company_pages_built: builtDirs.length - extra.length,
  html_files_total: countHtml(join(root, "dist")),
  missing_pages: missing.slice(0, 10),
  extra_pages: extra.slice(0, 10),
  compare_files_missing: compareMissing.slice(0, 10),
  app_pages_missing: appPagesMissing,
  gallery_items_built: count('data-testid="gallery-item"'),
  gallery_questions_in_run: run.questions,
  gallery_withheld_built: count('data-status="blocked"'),
  gallery_withheld_in_run: run.status.blocked ?? 0,
  ask_recorded_built: count('data-testid="recorded-answer"', read("ask")),
  ask_recorded_in_file: recorded.answers.length,
  document_pages: documents.length,
  document_problems: documentProblems,
};
const ok =
  missing.length === 0 &&
  extra.length === 0 &&
  exportFiles.length === index.companies.length &&
  summary.company_pages_built === index.companies.length &&
  compareMissing.length === 0 &&
  appPagesMissing.length === 0 &&
  summary.gallery_items_built === run.questions &&
  summary.ask_recorded_built === recorded.answers.length &&
  summary.gallery_withheld_built === summary.gallery_withheld_in_run &&
  documentProblems.length === 0;
console.log(JSON.stringify({ ...summary, ok }, null, 2));
process.exit(ok ? 0 : 1);
