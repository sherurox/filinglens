// The link checker (FL-M10 T11). Run: npm test
import assert from "node:assert/strict";
import { test } from "node:test";
import { headingAnchors, problem, scan } from "../scripts/links-lib.mjs";

const site = {
  pages: new Map([["/filinglens/", new Set(["_top"])], ["/filinglens/ask/", new Set(["_top", "form"])]]),
  files: new Set(["/filinglens/favicon.svg"]),
  repo: new Set(["README.md", "bench/x.json"]),
  anchors: () => new Set(["setup"]),
};
const check = (ref, page = "/filinglens/") => problem(ref, page, site);

test("links inside the site: pages, files and anchors", () => {
  for (const good of ["/filinglens/ask/", "ask/", "#_top", "ask/#form", "/filinglens/favicon.svg", "https://sherurox.github.io/filinglens/ask/"]) assert.equal(check(good), null, good);
  assert.equal(check("../", "/filinglens/ask/"), null);
  assert.equal(check("/filinglens/asks/"), "no such page");
  assert.equal(check("/filinglens/ask"), "no slash at the end");
  assert.equal(check("/ask/"), "outside /filinglens/");
  assert.equal(check("ask/#gone"), 'no element with id "gone"');
});

test("links into the repository: files, folders and headings", () => {
  const blob = "https://github.com/sherurox/filinglens/blob/main";
  for (const good of [`${blob}/bench/x.json`, `${blob}/README.md#setup`, `${blob}/bench`, "https://github.com/sherurox/filinglens/tree/main/bench/"]) assert.equal(check(good), null, good);
  assert.equal(check(`${blob}/bench/y.json`), "no such file in the repository");
  assert.equal(check(`${blob}/README.md#gone`), 'no heading "#gone"');
});

test("other sites are left alone", () => {
  for (const ref of ["https://www.sec.gov/x", "https://github.com/sherurox/filinglens/actions/runs/1", "https://github.com/other/blob/main/x"]) assert.equal(check(ref), "outside", ref);
  assert.equal(check("https://"), "not a valid address");
});

test("ids and links are read from tags only", () => {
  const { ids, refs } = scan('<h2 id="a">x</h2><a class="b" href="/q?x=1&amp;y=2">href="/no/"</a><script src="/s.js">\'<a href="/no/">\'</script><p data-id="z">');
  assert.deepEqual([...ids], ["a"]);
  assert.deepEqual([...refs], ["/q?x=1&y=2", "/s.js"]);
});

test("headings get the anchors GitHub gives them", () => {
  const md = "# Resources and teardown ($0)\n\n```bash\n# not a heading\n```\n\n## `api/` and [x](y.md)\n\n## Limits\n\n## Limits\n";
  assert.deepEqual([...headingAnchors(md)], ["resources-and-teardown-0", "api-and-x", "limits", "limits-1"]);
});
