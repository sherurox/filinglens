// After `astro build`: one built page per company in the export, and nothing extra.
// Prints a JSON summary; exits 1 on any mismatch (FL-M9 T11 check, spec M9 Done-when D1).
import { existsSync, readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";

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

const summary = {
  export_index_companies: index.companies.length,
  export_company_files: exportFiles.length,
  company_pages_built: builtDirs.length - extra.length,
  html_files_total: countHtml(join(root, "dist")),
  missing_pages: missing.slice(0, 10),
  extra_pages: extra.slice(0, 10),
};
const ok =
  missing.length === 0 &&
  extra.length === 0 &&
  exportFiles.length === index.companies.length &&
  summary.company_pages_built === index.companies.length;
console.log(JSON.stringify({ ...summary, ok }, null, 2));
process.exit(ok ? 0 : 1);
