/**
 * The small picture at the top of each milestone, decision and evidence page (FL-M10 T17). It runs
 * at build time and takes every number from docs/numbers.toml or from the page's own document.
 */
import { readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import numbers from "../data/numbers.json";
import { headings, readDecision, readDone, readOrigins, type Decision } from "./records";
import { measured } from "./system";

type Name = keyof typeof numbers;
export interface Lane { label: string; rate: number; per: number; text: string; main?: boolean }
export interface Row { label: string; n: number; total: number; text: string; main?: boolean; miss?: boolean }
export type Scene =
  | { kind: "pace"; lanes: Lane[]; stop: number; unit: string }
  | { kind: "cells"; rows: Row[] }
  | { kind: "scan"; items: string[]; done: string }
  | { kind: "sheets"; sheets: { title: string; text: string }[] }
  | { kind: "meter"; requests: number; list: number; digits: number }
  | { kind: "fork" };
export interface Picture { title: string; caption: string; alt: string; rem: number; scene: Scene; decision?: Decision; links?: string[] }

const root = join(process.cwd(), "..");
const read = (file: string) => readFileSync(join(root, file), "utf8");
const text = (name: Name) => numbers[name].text;
const num = (name: Name) => Number(text(name).replace(/[,%$]/g, ""));

/** Exactly n of total cells. */
const count = (label: string, n: Name, total: Name, more: Partial<Row> = {}): Row => ({ label, n: num(n), total: num(total), text: `${text(n)} of ${text(total)}`, ...more });
/** A share as cells out of 100, or a score as cells out of 50. */
const share = (label: string, name: Name, more: Partial<Row> = {}): Row => ({ label, n: Math.round(num(name) * 100), total: 100, text: `${Math.round(num(name) * 100)} of 100`, ...more });
const score = (label: string, name: Name, more: Partial<Row> = {}): Row => ({ label, n: Math.round(num(name) * 50), total: 50, text: text(name), ...more });
const against = (label: string, value: number, most: number, shown: string, more: Partial<Row> = {}): Row => ({ label, n: Math.max(value > 0 ? 1 : 0, Math.round((value / most) * 50)), total: 50, text: shown, ...more });

function rows(title: string, list: Row[], caption: string): Picture {
  return { title, caption, alt: list.map((r) => `${r.label}: ${r.text}`).join(". ") + ".", rem: list.length * 3.6, scene: { kind: "cells", rows: list } };
}
function sheets(title: string, list: { title: string; text: string }[], caption: string): Picture {
  return { title, caption, alt: list.map((s) => `${s.title}${s.text ? `: ${s.text}` : ""}`).join(". "), rem: 15, scene: { kind: "sheets", sheets: list } };
}

const tokens = (label: string, name: Name, main = false): Lane => ({ label, rate: num(name), per: 10, text: `${Math.round(num(name))} a second`, main });

const PICTURES: Record<string, () => Picture> = {
  "milestones/m1-data-foundation": () => ({
    title: "Never too fast",
    caption: `This runs in real time: one light is one request, at most ${measured("tenk_max_per_s")} a second. The SEC allows 10. The real download took ${measured("tenk_requests")} requests.`,
    alt: `Requests pass a gate at ${text("tenk_max_per_s")} a second.`,
    rem: 9, scene: { kind: "pace", unit: "requests", stop: num("tenk_requests"), lanes: [{ label: "SEC EDGAR", rate: num("tenk_max_per_s"), per: 1, text: `${text("tenk_max_per_s")} a second`, main: true }] },
  }),
  "milestones/m2-labels-and-extraction": () => rows("Reading 100 table cells", [
    share("Tesseract OCR", "tables_ocr", { main: true }), share("Vision model", "tables_vlm", { miss: true }), share("Vision model with OCR text", "tables_vlm_hint", { miss: true }),
  ], `Cells read correctly, out of 100. The test had ${measured("tables_cells")}. The older method won.`),
  "milestones/m3-retrieval": () => rows("Search the right company first", [
    share("Search everything", "recall_all", { miss: true }), share("Search one company", "recall_company", { main: true }),
  ], "Development questions with a right passage in the top 10, out of 100. Filings copy each other’s words, so the company matters more than the search method."),
  "milestones/m4-fine-tuning": () => rows("The small model catches up", [
    score("1.7B, prompt only", "base_test_f1"), score("8B teacher", "teacher_test_f1"), score("1.7B student", "student_test_f1", { main: true }),
  ], "Test score from 0 to 1, agreement with the silver labels. The difference between student and teacher is too small to count."),
  "milestones/m5-serving": () => ({
    title: "Five versions of one model, racing",
    caption: "This runs in real time, at the speeds measured with 16 requests at once. One light is 10 tokens. The marked version ships: it was the quickest for a single request.",
    alt: `Tokens a second: BF16 ${text("bf16_tokens_per_s_c16")}, FP8 ${text("fp8_tokens_per_s_c16")}, GPTQ ${text("gptq_tokens_per_s_c16")}, AWQ ${text("awq_tokens_per_s_c16")}, CPU ${text("gguf_tokens_per_s_c16")}.`,
    rem: 19, scene: { kind: "pace", unit: "tokens", stop: Infinity, lanes: [tokens("BF16, full size", "bf16_tokens_per_s_c16"), tokens("FP8", "fp8_tokens_per_s_c16"), tokens("GPTQ, 4 bits", "gptq_tokens_per_s_c16", true), tokens("AWQ, 4 bits", "awq_tokens_per_s_c16"), tokens("On the CPU", "gguf_tokens_per_s_c16")] },
  }),
  "milestones/m6-agents-and-mcp": () => rows("Attacks on the crew", [
    count("Before the guardrails", "redteam_before_defended", "redteam_before_n", { miss: true }), count("After", "redteam_after_defended", "redteam_after_n", { main: true }),
  ], "One cell is one attack; orange ones got through. The attacks and the guardrails have the same author, so new attacks may still work."),
  "milestones/m7-evaluation": () => rows("Every figure, checked", [
    count("Figures that match the filing", "figures_matched", "figures_stated", { main: true }), share("Statements the source supports", "eval_faithfulness", { miss: true }),
  ], `The crew’s ${measured("eval_scored")} delivered answers. Code checked the figures; a small model judged the statements.`),
  "milestones/m8-human-checks": () => rows("Does a person agree with the labels?", [
    score("Category, person twice", "kappa_hand_twice_category"), score("Category, person and labels", "kappa_hand_silver_category", { main: true }),
    score("Severity, person twice", "kappa_hand_twice_severity"), score("Severity, person and labels", "kappa_hand_silver_severity", { miss: true }),
  ], "Cohen’s kappa: 1 is full agreement, 0 is chance. The severity labels fail, so this site doesn’t show them."),
  "milestones/m9-product": () => ({
    title: "Labeling every paragraph",
    caption: `This runs in real time, at the measured ${measured("batch_rps")} paragraphs a second. All ${measured("tagged_paragraphs")} took more than five hours on one laptop.`,
    alt: `Paragraphs pass the model at ${text("batch_rps")} a second.`,
    rem: 9, scene: { kind: "pace", unit: "paragraphs", stop: num("tagged_paragraphs"), lanes: [{ label: "Small model", rate: num("batch_rps"), per: 1, text: `${text("batch_rps")} a second`, main: true }] },
  }),
  "milestones/m10-checks-and-docs": () => {
    const items = Object.values(numbers).map((n) => n.text);
    return {
      title: "No number without a source",
      caption: `These are the ${items.length} numbers that the documents quote. On every push, each one is compared with the file it was measured in.`,
      alt: `${items.length} numbers are checked one after another.`,
      rem: 16, scene: { kind: "scan", items, done: "checked" },
    };
  },
  decisions: () => {
    const all = decisionFiles().map((f) => ({ file: f, ...readDecision(read(`docs/adr/${f}`)) }));
    return {
      title: `${all.length} forks in the road`, caption: "", alt: "", rem: 0, scene: { kind: "fork" },
      decision: { title: "FilingLens", options: all.map((d) => ({ label: d.title, note: "", chosen: true })) },
      links: all.map((d) => `/decisions/${d.file.replace(/\.md$/, "")}/`),
    };
  },
  "tech-report": () => {
    const list = headings(read("docs/TECH_REPORT.md")).filter((h) => /^\d/.test(h));
    return sheets("The report, section by section", list.map((title) => ({ title, text: "" })), `${list.length} short sections, also as a PDF.`);
  },
  demo: () => sheets("What the first video shows", [
    { title: "Connect", text: "Claude Desktop finds the project’s tools" },
    { title: "Revenue", text: "It looks up Delta’s reported figures" },
    { title: "Fuel prices", text: "It reads what Delta’s filing says" },
    { title: "Peers", text: "It finds Delta’s closest companies" },
    { title: "An unknown company", text: "It gets an error, says so, and doesn’t guess" },
  ], "The steps of the 61.8-second video below, as an illustration."),
  results: () => {
    const done = readDone(read("docs/RESULTS.md"));
    const [ticked, all] = [done.reduce((n, d) => n + d.done, 0), done.reduce((n, d) => n + d.all, 0)];
    const picture = rows("What had to be true before a milestone was done", done.map((d) => ({ label: d.label, n: d.done, total: d.all, text: `${d.done} of ${d.all}`, main: true })), `One cell is one “Done when” point of the plan: ${ticked} of ${all} are ticked on this page, some with a deviation that is written next to them.`);
    return { ...picture, rem: done.length * 2.1 };
  },
  experiments: () => {
    const items = readdirSync(join(root, "bench")).filter((f) => /\.(json|csv)$/.test(f)).map((f) => f.replace(/\.(json|csv)$/, ""));
    return { title: "The files behind this page", caption: `${items.length} measurement files are in the repository, failed runs included.`, alt: `The names of ${items.length} measurement files.`, rem: 16, scene: { kind: "scan", items, done: "files" } };
  },
  "model-card": () => rows("Where the crew is strong, and where it isn’t", [
    count("Figures correct", "crew_r1", "crew_questions"), count("Every claim has a source", "crew_r2", "crew_questions"), count("Every part covered", "crew_r3", "crew_questions"),
    count("Says what the source says", "crew_r4", "crew_questions", { miss: true }), count("No unsupported claims", "crew_r5", "crew_questions"),
  ], `${measured("crew_questions")} test questions, five rules written beforehand. ${measured("crew_success")} answers passed all five.`),
  data: () => rows("What was loaded", [
    against("Reported values", num("fsds_num_rows"), num("fsds_num_rows"), text("fsds_num_rows"), { main: true }),
    against("Rows of statements", num("fsds_pre_rows"), num("fsds_num_rows"), text("fsds_pre_rows")),
    against("Facts after cleaning", num("fct_rows"), num("fsds_num_rows"), text("fct_rows")),
    against("Risk paragraphs", num("corpus_paragraphs"), num("fsds_num_rows"), text("corpus_paragraphs")),
  ], "To scale, except that the shortest bars get one cell so that you can see them. All of it is free, public SEC data."),
  reproduce: () => sheets("Three ways in", [
    { title: "1. Check the numbers", text: "No GPU, no account, no keys" }, { title: "2. Build the website", text: "The company data is in the repository" }, { title: "3. Run the pipeline", text: "Everything, on your own machine" },
  ], "Pick how far you want to go. The first one already shows whether the documents agree with the measurements."),
  costs: () => ({
    title: "The meter that stays at zero",
    caption: `A replay of ${measured("meter_rows")} requests. At list prices they would cost ${measured("meter_total_usd")}, but every service is used within its free plan.`,
    alt: `${text("meter_rows")} requests: list price ${text("meter_total_usd")}, paid $0.`,
    rem: 13, scene: { kind: "meter", requests: num("meter_rows"), list: num("meter_total_usd"), digits: 4 },
  }),
  provenance: () => {
    const { ai, tool, hand } = readOrigins(read("PROVENANCE.md"));
    const all = ai + tool + hand;
    return rows("Who wrote what", [
      against("With AI assistance", ai, all, String(ai)), against("Generated or standard", tool, all, String(tool)), against("By hand, whole or in part", hand, all, String(hand), { main: true }),
    ], `The ${all} entries of the table below. An entry can be one function or many files, so this doesn’t measure amounts of code.`);
  },
};

const decisionFiles = () => readdirSync(join(root, "docs/adr")).filter((f) => /^\d{4}-.+\.md$/.test(f)).sort();

/** The picture for a page of the site, or null. */
export function pictureFor(id: string): Picture | null {
  const page = id.replace(/^project\//, "");
  const record = page.match(/^decisions\/(\d{4}-.+)$/);
  if (record) return { title: "The options, and the way taken", caption: "", alt: "", rem: 0, scene: { kind: "fork" }, decision: readDecision(read(`docs/adr/${record[1]}.md`)) };
  return PICTURES[page]?.() ?? null;
}
