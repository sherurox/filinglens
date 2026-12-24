// The document pages' text work (FL-M10 T8). Run: npm test
import assert from "node:assert/strict";
import { test } from "node:test";
import { documentPages, fillNumbers, includeSections, rewriteLinks, segments, toPage } from "../scripts/docs-lib.mjs";

const NUMBERS = { f1: { text: "0.7948", file: "bench/x.json" } };
const slugOf = { "SECURITY.md": "security", "docs/adr/README.md": "decisions", "docs/ARCHITECTURE.md": "architecture" };
const blob = "https://github.com/sherurox/filinglens/blob/main";

test("a marked number takes its value from bench/, not from the document", () => {
  const out = fillNumbers("F1 is **<!--n:f1-->0.1<!--/n-->**.", NUMBERS, "a.md");
  assert.equal(out, `F1 is **[0.7948](${blob}/bench/x.json "Measured in bench/x.json")**.`);
});

test("an unknown name and a broken mark stop the build and name the document", () => {
  assert.throws(() => fillNumbers("<!--n:gone-->1<!--/n-->", NUMBERS, "a.md"), /a\.md: gone/);
  assert.throws(() => fillNumbers("<!--n:f1-->1", NUMBERS, "a.md"), /a\.md: broken/);
  assert.throws(() => fillNumbers("1<!--/n-->", NUMBERS, "a.md"), /a\.md: broken/);
});

test("relative links go to the page if there is one, otherwise to the file on GitHub", () => {
  const link = (target, source) => rewriteLinks(`[x](${target})`, source, slugOf);
  assert.equal(link("../SECURITY.md", "docs/ARCHITECTURE.md"), "[x](/filinglens/security/)");
  assert.equal(link("adr/README.md#top", "docs/ARCHITECTURE.md"), "[x](/filinglens/decisions/#top)");
  assert.equal(link("../LATER.md", "docs/adr/0005-a.md"), `[x](${blob}/docs/LATER.md)`);
  assert.equal(link("docs/LATER.md", "SECURITY.md"), `[x](${blob}/docs/LATER.md)`);
  for (const same of ["https://a.example/b.md", "#part", "/filinglens/ask/"]) assert.equal(link(same, "SECURITY.md"), `[x](${same})`);
});

test("a section of another file is copied in, with links that fit its own folder", () => {
  const read = () => "# R\n\n## A\n\nno\n\n## Costs ($0)\n\nSee [x](docs/LATER.md).\n\n## B\n\nno\n";
  const text = "Before.\n\n<!--section:README.md|Costs ($0)-->\n";
  assert.equal(includeSections(text, "docs/a.md", slugOf, read), `Before.\n\nSee [x](${blob}/docs/LATER.md).\n`);
  assert.throws(() => includeSections("<!--section:README.md|Gone-->", "docs/a.md", slugOf, read), /docs\/a\.md: README\.md has no section "Gone"/);
});

test("what the README folds away is shown open on the site", () => {
  const read = () => "# R\n\n## Costs\n\nAll free.\n\n<details>\n<summary><strong>Show</strong></summary>\n\n| a |\n|---|\n| 1 |\n\n</details>\n\n## B\n";
  assert.equal(includeSections("<!--section:README.md|Costs-->", "docs/a.md", slugOf, read), "All free.\n\n| a |\n|---|\n| 1 |");
});

test("code blocks are left alone, and only mermaid blocks are drawn", async () => {
  const text = "# T: a \"b\"\n\nSee [s](SECURITY.md).\n\n```bash\ncat [s](SECURITY.md)\n```\n\n```mermaid\nflowchart LR\n```\n\nEnd.\n";
  assert.deepEqual(segments(text).map((s) => s.lang ?? s.type), ["text", "bash", "text", "mermaid", "text"]);
  const drawn = [];
  const draw = async (code, id) => (drawn.push([code, id]), "<svg>\n\n</svg>");
  const page = await toPage({ source: "README.md", slug: "a/b", description: "d" }, text, { numbers: {}, slugOf, draw });
  assert.deepEqual(drawn, [["flowchart LR\n", "a-b-1"]]);
  assert.match(page, /^---\ntitle: "T: a \\"b\\""\ndescription: "d"\nslug: "a\/b"\n/);
  assert.match(page, /```bash\ncat \[s\]\(SECURITY\.md\)\n```/);
  assert.match(page, /See \[s\]\(\/filinglens\/security\/\)/);
  assert.match(page, /<figure class="diagram not-content" tabindex="0">\n<svg>\n<\/svg>\n<\/figure>/); // no empty line inside
  assert.ok(!page.includes("\n# T"));
});

test("milestones are in number order, and without a description the first paragraph is used", async () => {
  const pages = documentPages(["m10-z.md", "m2-b.md", "notes.txt", "m1-a.md"], []);
  assert.deepEqual(pages.filter((p) => p.slug.startsWith("milestones/")).map((p) => p.slug), ["milestones/m1-a", "milestones/m2-b", "milestones/m10-z"]);
  const page = await toPage({ source: "docs/milestones/m1-a.md", slug: "milestones/m1-a" }, "# M1: A\n\nThe short version.\n\n## What\n", { numbers: {}, slugOf });
  assert.match(page, /\ntitle: "M1: A"\ndescription: "The short version\."\n/);
});

test("every decision record gets its own page", () => {
  const slugs = documentPages([], ["0002-b.md", "README.md", "0001-a.md"]).map((p) => p.slug);
  assert.deepEqual(slugs.slice(-2), ["decisions/0001-a", "decisions/0002-b"]);
  assert.equal(new Set(slugs).size, slugs.length);
});
