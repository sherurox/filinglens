// The numbers behind the moving pictures (FL-M10 T17), against the export and bench/.
import assert from "node:assert/strict";
import { readdirSync, readFileSync } from "node:fs";
import { test } from "node:test";
import { apportion, dotsData, lensData, marksData, ORDER, wallData } from "../src/lib/motion/data.ts";

const json = (path) => JSON.parse(readFileSync(new URL(path, import.meta.url), "utf8"));
const folder = "../src/data/export/companies/";
const companies = readdirSync(new URL(folder, import.meta.url)).sort().map((f) => json(folder + f));
const categories = json("../src/data/export/index.json").categories;
const sum = (list) => list.reduce((a, b) => a + b, 0);

test("apportion hands out every mark, in proportion", () => {
  assert.deepEqual(apportion(10, [1, 1, 2]), [3, 2, 5]);
  assert.deepEqual(apportion(4, [0, 5, 0]), [0, 4, 0]);
  assert.deepEqual(apportion(3, [0, 0]), [0, 0]);
  for (const n of [1, 7, 4023]) assert.equal(sum(apportion(n, [3, 1, 4, 1, 5, 9, 2, 6])), n);
});

test("both pictures show all categories of the export", () => {
  assert.deepEqual([...ORDER].sort(), [...categories].sort());
});

test("the marks add up to the measured number of paragraphs", () => {
  const data = marksData(companies, ORDER.map((id) => [id, id]), (slug) => slug);
  assert.equal(data.total, json("../../bench/batch_tag.json").totals.paragraphs);
  const labeled = sum(data.categories.flatMap((c) => c.paragraphs));
  assert.equal(labeled, sum(data.companies.map((c) => c.paragraphs)));
  const marks = sum(data.categories.flatMap((c) => c.marks));
  assert.equal(marks, sum(data.companies.map((c) => c.marks)));
  assert.ok(Math.abs(marks * 50 - labeled) < labeled * 0.01);
});

test("the dots miss no paragraph, also those without a label", () => {
  const marks = marksData(companies, ORDER.map((id) => [id, id]), (slug) => slug);
  const dots = dotsData(companies, marks);
  assert.equal(sum(dots.categories.flatMap((c) => c.paragraphs)), marks.total);
  assert.equal(sum(dots.categories.at(-1).paragraphs), json("../../bench/batch_tag.json").totals.invalid);
});

test("the wall: shares in percent, and null without labels", () => {
  const year = (fiscal_year, labeled, people) => ({ fiscal_year, labeled, categories: { people } });
  const wall = wallData([{ risk: { years: [year(2020, 4, 1), year(2021, 0, 0)] } }, { risk: { years: [year(2021, 3, 1)] } }], ["people"], [2020, 2021]);
  assert.deepEqual(wall.risks[0].shares, [[25, null], [null, 33.3]]);
  assert.equal(wall.risks[0].full, 33);
});

test("the lens keeps the order and the shares of the mix", () => {
  const mix = { years: [2019, 2020], companies: 2, rows: [{ category: "b", shares: [0.75, 0.5] }, { category: "a", shares: [0.25, 0.5] }] };
  assert.deepEqual(lensData(mix, [["a", "A"], ["b", "B"]]), {
    years: [2019, 2020], companies: 2, rows: [{ label: "A", shares: [0.25, 0.5] }, { label: "B", shares: [0.75, 0.5] }],
  });
  assert.throws(() => lensData(mix, [["c", "C"]]), /no category c/);
});

test("the limits in the pictures are the API's defaults", () => {
  const text = (path) => readFileSync(new URL(path, import.meta.url), "utf8");
  const code = text("../../src/filinglens/api/hardening.py");
  const page = text("../src/lib/failure.ts");
  const setting = (name) => Number(code.match(new RegExp(`${name}: int = (\\d+)`))[1]);
  assert.ok(page.includes(`["Size", "${setting("max_body_bytes").toLocaleString("en-US")} bytes"]`));
  assert.ok(page.includes(`["Address", "${setting("answer_per_min")} a minute"]`));
  assert.ok(page.includes(`["Day", "${setting("gemini_daily_cap")} answers"]`));
});
