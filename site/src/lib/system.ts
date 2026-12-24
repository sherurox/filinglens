/**
 * The system as four short stories (FL-M10 T17): the parts, where they stand on the map, and the
 * steps between them. Every measured number comes from docs/numbers.toml through numbers.json, so a
 * number that no longer exists stops the build.
 */
import numbers from "../data/numbers.json";
import { REPO } from "../../scripts/docs-lib.mjs";

type Name = keyof typeof numbers;

/** A measured number as a link to the file it was measured in. */
export function measured(name: Name, unit = ""): string {
  const { text, file } = numbers[name];
  return `<a class="measured" href="${REPO}/blob/main/${file}" title="From ${file}">${text}${unit}</a>`;
}

/** Position in percent: on a wide screen, and on a narrow one. */
interface Place { id: string; wide: [number, number]; narrow: [number, number] }
export interface Step { from: string; to: string; title: string; text: string }
export interface Story { id: string; label: string; more: [string, string]; places: Place[]; steps: Step[] }

export const PARTS: Record<string, [string, string]> = {
  sec: ["SEC EDGAR", "public filings"],
  figures: ["Financials", "reported values"],
  peers: ["Peers", "closest companies"],
  page: ["Company page", "one of 300"],
  download: ["Downloader", "asyncio"],
  spark: ["Spark", "Iceberg tables"],
  dbt: ["dbt", "star schema"],
  text: ["Risk paragraphs", "Item 1A"],
  tag: ["Tagging", "every paragraph"],
  export: ["Export", "checked files"],
  site: ["Website", "static pages"],
  teacher: ["Teacher", "Qwen3, 8B"],
  filter: ["Filter", "fixed rule"],
  student: ["Student", "Qwen3, 1.7B"],
  test: ["Test", "scored once"],
  serve: ["vLLM", "4-bit GPTQ"],
  visitor: ["You", "in the browser"],
  api: ["API", "FastAPI on Render"],
  encoder: ["Encoder", "bge-base, 8-bit"],
  neon: ["Postgres", "pgvector on Neon"],
  gemini: ["Gemini", "hosted model"],
  question: ["Question", "from an analyst"],
  planner: ["Planner", "the student model"],
  retriever: ["Retriever", "code"],
  tools: ["Tools", "read-only"],
  writer: ["Writer", "Gemini"],
  checker: ["Checker", "code, not a model"],
  answer: ["Answer", "with sources"],
  withheld: ["Withheld", "no answer"],
};

const at = (id: string, wide: [number, number], narrow: [number, number]): Place => ({ id, wide, narrow });

/** How one company page is made, for About. */
export const ABOUT: Story[] = [
  {
    id: "page",
    label: "One company page",
    more: ["See the whole system in motion", "/how-it-is-built/"],
    places: [
      at("sec", [10, 50], [50, 8]), at("figures", [35, 18], [25, 28]), at("text", [35, 70], [75, 28]), at("tag", [60, 48], [75, 50]),
      at("peers", [60, 86], [25, 50]), at("page", [86, 50], [50, 74]), at("visitor", [86, 90], [50, 92]),
    ],
    steps: [
      { from: "sec", to: "figures", title: "Take the reported numbers", text: `Revenue, income and more, straight from the filings’ own data. ${measured("export_financials")} of 300 companies have them here.` },
      { from: "sec", to: "text", title: "Take the risk section", text: `Item 1A of each annual report, as single paragraphs: ${measured("corpus_paragraphs")} in all.` },
      { from: "text", to: "tag", title: "Sort the paragraphs", text: "The project’s small model gives each one a category. These labels are model output, not a human review." },
      { from: "text", to: "peers", title: "Find similar companies", text: "By how alike their risk texts and ratios are." },
      { from: "figures", to: "page", title: "Draw the figures", text: "Charts and ratios for each fiscal year." },
      { from: "tag", to: "page", title: "Show the risks", text: `What each year’s report talks about, for ${measured("export_risk")} companies.` },
      { from: "peers", to: "page", title: "Link the peers", text: "Each one opens in Compare." },
      { from: "page", to: "visitor", title: "Read it", text: "With a link to every filing at the SEC, so you can check." },
    ],
  },
];

export const STORIES: Story[] = [
  {
    id: "data",
    label: "From filings to pages",
    more: ["M1: Data foundation", "/milestones/m1-data-foundation/"],
    places: [
      at("sec", [8, 50], [50, 8]), at("download", [25, 50], [50, 24]), at("spark", [42, 22], [25, 40]), at("dbt", [59, 22], [25, 57]),
      at("text", [42, 78], [75, 40]), at("tag", [59, 78], [75, 57]), at("export", [76, 50], [50, 75]), at("site", [92, 50], [50, 92]),
    ],
    steps: [
      { from: "sec", to: "download", title: "Download", text: `${measured("tenk_filings")} annual reports of 300 companies, never more than ${measured("tenk_max_per_s")} requests in a second.` },
      { from: "download", to: "spark", title: "Load the numbers", text: `Spark writes ${measured("fsds_num_rows")} reported values in ${measured("spark_total_s", " s")} on one local machine.` },
      { from: "spark", to: "dbt", title: "Shape them", text: `dbt turns them into a star schema with ${measured("fct_rows")} facts, and tests it.` },
      { from: "download", to: "text", title: "Cut out the risks", text: `A parser finds the risk section and splits it into ${measured("corpus_paragraphs")} paragraphs.` },
      { from: "text", to: "tag", title: "Label them", text: `The project’s own small model gives each paragraph a category, ${measured("batch_rps")} a second.` },
      { from: "tag", to: "export", title: "Join and check", text: `Labels and figures meet in one file for each of ${measured("export_companies")} companies, checked against a schema.` },
      { from: "export", to: "site", title: "Publish", text: "The pages are built from those files. No server is needed to read them." },
    ],
  },
  {
    id: "model",
    label: "Teaching a small model",
    more: ["M4: Fine-tuning a small model", "/milestones/m4-fine-tuning/"],
    places: [
      at("text", [9, 50], [50, 8]), at("teacher", [29, 50], [50, 26]), at("filter", [49, 50], [50, 44]), at("student", [68, 50], [50, 62]),
      at("test", [89, 24], [25, 85]), at("serve", [89, 76], [75, 85]),
    ],
    steps: [
      { from: "text", to: "teacher", title: "Ask a big model", text: `An 8B model labels ${measured("teacher_pool")} paragraphs on Kaggle’s free GPUs. It is too big for the local machine.` },
      { from: "teacher", to: "filter", title: "Keep the good labels", text: `A rule fixed in advance keeps ${measured("teacher_kept")} of them.` },
      { from: "filter", to: "student", title: "Teach the small one", text: `A 1.7B model learns from 1,500 of these labels. QLoRA trains only a thin adapter, in ${measured("sft_peak_mib", " MiB")} of GPU memory.` },
      { from: "student", to: "test", title: "Test it once", text: `The score rises from ${measured("base_test_f1")} to ${measured("student_test_f1")}. The teacher gets ${measured("teacher_test_f1")}: a tie.` },
      { from: "student", to: "serve", title: "Make it fast", text: `In 4 bits, 95% of single requests finish within ${measured("gptq_p95_c1", " s")} instead of ${measured("bf16_p95_c1", " s")}, with no loss detected.` },
    ],
  },
  {
    id: "ask",
    label: "One question, live",
    more: ["Architecture, step by step", "/architecture/#one-question-step-by-step"],
    places: [
      at("visitor", [11, 50], [50, 9]), at("api", [46, 50], [50, 40]), at("encoder", [46, 13], [25, 66]), at("neon", [86, 24], [75, 66]), at("gemini", [86, 78], [50, 90]),
    ],
    steps: [
      { from: "visitor", to: "api", title: "Send the question", text: "The API checks its size, and how many questions this address has sent." },
      { from: "api", to: "encoder", title: "Turn it into numbers", text: `A small encoder makes a vector of it, in about ${measured("encoder_int8_p50_ms", " ms")} on one processor thread.` },
      { from: "api", to: "neon", title: "Search one company", text: `Postgres compares it with every passage of that company and returns the closest five. ${measured("demo_companies")} companies are loaded.` },
      { from: "neon", to: "api", title: "Count it", text: "One of today’s 100 answers is taken. If the counter can’t be reached, the model isn’t called." },
      { from: "api", to: "gemini", title: "Write", text: "Gemini gets the question and the five passages. It has 8 seconds, and one more try." },
      { from: "api", to: "visitor", title: "Answer, with sources", text: "Each source links to the SEC. If anything failed, you see a recorded answer instead." },
    ],
  },
  {
    id: "crew",
    label: "Checking every figure",
    more: ["M6: Agents and an MCP server", "/milestones/m6-agents-and-mcp/"],
    places: [
      at("question", [8, 50], [25, 8]), at("planner", [24, 50], [75, 8]), at("retriever", [41, 50], [50, 28]), at("tools", [41, 13], [75, 40]),
      at("writer", [59, 50], [50, 52]), at("checker", [76, 50], [50, 71]), at("answer", [92, 24], [25, 91]), at("withheld", [92, 78], [75, 91]),
    ],
    steps: [
      { from: "question", to: "planner", title: "Plan", text: "On the local machine, the project’s own model decides which companies, years and tools a question needs." },
      { from: "planner", to: "retriever", title: "Fetch", text: "Plain code follows the plan. No model decides here." },
      { from: "tools", to: "retriever", title: "Look things up", text: "Four read-only tools: search filings, get financials, compare peers, extract risks." },
      { from: "retriever", to: "writer", title: "Write a draft", text: "Gemini writes, with a source for every sentence." },
      { from: "writer", to: "checker", title: "Check", text: `Code compares every figure with the reported one. All ${measured("figures_matched")} figures it stated in the test matched. One was still wrong, because our table was: that is fixed since.` },
      { from: "checker", to: "writer", title: "Send it back, once", text: "A draft that fails returns with a list of its problems." },
      { from: "checker", to: "answer", title: "Deliver", text: `${measured("crew_success")} of ${measured("crew_questions")} test questions passed all five checks of a strict rubric.` },
      { from: "checker", to: "withheld", title: "Or stay silent", text: `If the second draft fails too, there is no answer. That happened ${measured("crew_blocked")} times.` },
    ],
  },
];
