// After the build: every link between the site's pages and into this repository leads somewhere
// (FL-M10 T11, spec M10 Done when). Other sites are counted, not opened: a deploy must not fail
// because another server is slow. Links that a script adds in the browser are covered by e2e/.
// Prints a JSON summary; exits 1 on any broken link.
import { execFileSync } from "node:child_process";
import { readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { BASE } from "./docs-lib.mjs";
import { headingAnchors, problem, scan } from "./links-lib.mjs";

const dist = new URL("../dist", import.meta.url).pathname;
const root = new URL("../..", import.meta.url).pathname;
const built = readdirSync(dist, { recursive: true, withFileTypes: true })
  .filter((entry) => entry.isFile())
  .map((entry) => join(entry.parentPath, entry.name).slice(dist.length));

const pages = new Map();
const files = new Set();
const refsOf = new Map();
for (const file of built) {
  if (!file.endsWith(".html")) files.add(BASE + file);
  else {
    const path = BASE + file.replace(/index\.html$/, "");
    const { ids, refs } = scan(readFileSync(dist + file, "utf8"));
    pages.set(path, ids);
    refsOf.set(path, refs);
  }
}
// Starlight's "page not found" page names /404/ as its own address, for search engines only.
refsOf.get(`${BASE}/404.html`)?.delete(`https://sherurox.github.io${BASE}/404/`);
// Files in git, and new ones that are about to be: a link to an ignored file would be dead on GitHub.
const git = ["ls-files", "--cached", "--others", "--exclude-standard"];
const repo = new Set(execFileSync("git", git, { cwd: root, encoding: "utf8", maxBuffer: 1 << 26 }).trim().split("\n"));
const known = new Map();
const anchors = (path) => {
  if (!known.has(path)) known.set(path, headingAnchors(readFileSync(join(root, path), "utf8")));
  return known.get(path);
};

const results = new Map(); // a link and what is wrong with it, once for all pages it is on
let checked = 0;
let outside = 0;
for (const [page, refs] of refsOf) {
  for (const ref of refs) {
    const found = problem(ref, page, { pages, files, repo, anchors });
    if (found === "outside") outside += 1;
    else checked += 1;
    if (found === null || found === "outside") continue;
    const key = `${ref}: ${found}`;
    results.set(key, [...(results.get(key) ?? []), page]);
  }
}
const broken = [...results].map(([what, on]) => ({ what, on: on.slice(0, 3), pages: on.length }));
const ok = broken.length === 0 && checked > 0;
console.log(JSON.stringify({ pages: pages.size, links_checked: checked, links_to_other_sites: outside, broken: broken.slice(0, 40), ok }, null, 2));
process.exit(ok ? 0 : 1);
