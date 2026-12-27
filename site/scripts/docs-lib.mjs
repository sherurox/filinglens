// The project's documents as site pages (FL-M10 T8, spec M10.5): pure functions, no input or output.
// scripts/build-docs.mjs reads the files, draws the diagrams and writes the pages.
export const REPO = "https://github.com/sherurox/filinglens";
export const BASE = "/filinglens";

/**
 * Repository documents that are also pages, from the file names in docs/milestones and docs/adr.
 * The title is the document's own first heading; without a description here, its first paragraph
 * is used.
 */
export function documentPages(milestoneFiles, adrFiles) {
  const milestones = milestoneFiles
    .filter((name) => /^m\d+-.+\.md$/.test(name))
    .sort((a, b) => parseInt(a.slice(1), 10) - parseInt(b.slice(1), 10));
  const records = adrFiles.filter((name) => /^\d{4}-.+\.md$/.test(name)).sort();
  return [
    { source: "docs/ARCHITECTURE.md", slug: "architecture", description: "How FilingLens is built: a batch half on one local machine and a small public half." },
    { source: "docs/SYSTEM_DESIGN.md", slug: "system-design", description: "What happens when a part fails, and what would change with more traffic or data." },
    { source: "docs/TECH_REPORT.md", slug: "tech-report", description: "The system, methods, results and limits in one document, also as a PDF." },
    { source: "docs/RESULTS.md", slug: "results" },
    { source: "docs/EXPERIMENTS.md", slug: "experiments", description: "The full record: every measurement, decision and failed run, by milestone." },
    { source: "docs/MODEL_CARD.md", slug: "model-card", description: "Intended use, data, scores, limits and risks of the classifier and the analyst crew." },
    { source: "docs/DATA.md", slug: "data", description: "Where the data comes from, its terms, and the license of every model and library." },
    { source: "docs/REPRODUCE.md", slug: "reproduce" },
    { source: "docs/DEMO.md", slug: "demo" },
    { source: "docs/COSTS.md", slug: "costs" },
    { source: "docs/posts/one-wrong-figure.md", slug: "posts/one-wrong-figure", description: "How a wrong growth figure got past the checker, how a test against ChatGPT brought it out, and what changed." },
    { source: "PROVENANCE.md", slug: "provenance", description: "Which files were written by hand, with AI assistance, or generated." },
    { source: "SECURITY.md", slug: "security", description: "Threats, controls and known gaps of the public site and API." },
    ...milestones.map((name) => ({ source: `docs/milestones/${name}`, slug: `milestones/${name.replace(/\.md$/, "")}` })),
    { source: "docs/adr/README.md", slug: "decisions", description: "One page per major choice: options, decision and what it costs." },
    ...records.map((name) => ({
      source: `docs/adr/${name}`,
      slug: `decisions/${name.replace(/\.md$/, "")}`,
      description: "A decision record: context, options, decision and consequences.",
    })),
  ];
}

const FENCE = /^```(\w*)\n([\s\S]*?)^```[ \t]*$/gm;
const MARK = /<!--n:([a-z0-9_]+)-->.*?<!--\/n-->/g;

/** The text split into ordinary Markdown and fenced blocks, in order. */
export function segments(text) {
  const out = [];
  let end = 0;
  for (const m of text.matchAll(FENCE)) {
    out.push({ type: "text", text: text.slice(end, m.index) });
    out.push({ type: "fence", lang: m[1], code: m[2], raw: m[0] });
    end = m.index + m[0].length;
  }
  out.push({ type: "text", text: text.slice(end) });
  return out;
}

/** Every marked number becomes its value from bench/, linked to the file it was measured in. */
export function fillNumbers(text, numbers, source) {
  const filled = text.replace(MARK, (_, name) => {
    const n = numbers[name];
    if (!n) throw new Error(`${source}: ${name} is not in docs/numbers.toml`);
    return `[${n.text}](${REPO}/blob/main/${n.file} "Measured in ${n.file}")`;
  });
  if (/<!--\/?n[:-]/.test(filled)) throw new Error(`${source}: broken number mark`);
  return filled;
}

/** Relative links: to the page if the target is one, otherwise to the file on GitHub. */
export function rewriteLinks(text, source, slugOf) {
  const folder = source.split("/").slice(0, -1);
  return text.replace(/\]\((?![a-z]+:|#|\/)([^)\s#]+)(#[^)\s]*)?/g, (_, target, hash = "") => {
    const parts = [...folder];
    for (const p of target.split("/")) {
      if (p === "..") parts.pop();
      else if (p !== ".") parts.push(p);
    }
    const path = parts.join("/");
    const slug = slugOf[path];
    return `](${slug === undefined ? `${REPO}/blob/main/${path}` : `${BASE}/${slug}/`}${hash}`;
  });
}

const SECTION = /^<!--section:([^|\n]+)\|([^\n]+)-->$/gm;

/**
 * `<!--section:FILE|HEADING-->` becomes that part of the other file, so a table is kept once. What the
 * README folds away with <details> is shown open here.
 */
export function includeSections(text, source, slugOf, read) {
  return text.replace(SECTION, (_, file, heading) => {
    const start = `\n## ${heading}\n`;
    const [, after] = read(file).split(start);
    if (after === undefined) throw new Error(`${source}: ${file} has no section "${heading}"`);
    const part = after.split("\n## ")[0].replace(/^(?:<\/?details>|<summary>.*<\/summary>)\n+/gm, "");
    return rewriteLinks(part.trim(), file, slugOf);
  });
}

/** One document as a Starlight page. `draw(code, id)` returns the HTML of a diagram. */
export async function toPage({ source, slug, description }, document, { numbers, slugOf, draw, read }) {
  const text = includeSections(document, source, slugOf, read);
  const title = /^# (.+)\n/.exec(text);
  if (!title) throw new Error(`${source}: no first heading`);
  const out = [];
  let diagrams = 0;
  for (const s of segments(text.slice(title[0].length))) {
    if (s.type === "text") out.push(rewriteLinks(fillNumbers(s.text, numbers, source), source, slugOf));
    else if (s.lang === "mermaid") {
      diagrams += 1;
      // tabindex: on a phone the figure scrolls sideways, also with the keyboard.
      // One line per element and no empty line: an empty line would end the HTML block.
      const html = (await draw(s.code, `${slug.replace(/\W/g, "-")}-${diagrams}`)).replace(/\n\s*\n/g, "\n");
      out.push(`<figure class="diagram not-content" tabindex="0">\n${html}\n</figure>`);
    } else out.push(s.raw);
  }
  const intro = text.slice(title[0].length).trim().split("\n\n")[0];
  const front = { title: title[1], description: description ?? intro, slug, editUrl: `${REPO}/blob/main/${source}` };
  const yaml = Object.entries(front).map(([k, v]) => `${k}: ${JSON.stringify(v)}`).join("\n");
  return `---\n${yaml}\n---\n\n<!-- Generated by scripts/build-docs.mjs from ${source}: edit that file. -->\n${out.join("")}`;
}
