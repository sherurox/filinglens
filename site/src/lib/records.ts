/**
 * What the small pictures read from the repository's documents (FL-M10 T17). Pure functions: the
 * text goes in, the facts come out, so a picture can't say anything that its page doesn't.
 */
const plain = (text: string) => text
  .replace(/<!--.*?-->/g, "").replace(/\[([^\]]+)\]\([^)]*\)/g, "$1").replace(/\*\*|`/g, "").trim();
const cells = (line: string) => line.trim().replace(/^\||\|$/g, "").split("|").map((c) => c.trim());

export interface Option { label: string; note: string; chosen: boolean }
export interface Decision { title: string; options: Option[] }

/** The title and the options table of a decision record. The chosen option is the one in bold. */
export function readDecision(text: string): Decision {
  const title = plain(text.match(/^# \d{4}: (.+)$/m)![1]);
  const part = text.split(/^## Options$/m)[1].split(/^## /m)[0];
  const [head, , ...rows] = part.split("\n").filter((l) => l.startsWith("|")).map(cells);
  const col = (name: string) => head.indexOf(name);
  const options = rows.map((row): Option => {
    if (col("Chosen") >= 0) return { label: plain(row[col("Chosen")]), note: plain(row[0]), chosen: true };
    const chosen = row[0].startsWith("**");
    if (col("Against") >= 0) return { label: plain(row[0]), note: plain(row[col(chosen ? "For" : "Against")]), chosen };
    const values = head.slice(1).flatMap((name, i) => (name === "Basis" ? [] : [`${name}: ${plain(row[i + 1])}`]));
    const but = plain(row[col("Basis")] ?? "").match(/^measured, but (.+)$/);
    return { label: plain(row[0]), note: values.join("; ") + (but ? ` (${but[1]})` : ""), chosen };
  });
  if (!options.some((o) => o.chosen)) throw new Error(`${title}: no option is in bold`);
  return { title, options };
}

/** Milestone name -> number of ticked and open "Done when" points in docs/RESULTS.md. */
export function readDone(text: string): { label: string; done: number; all: number }[] {
  return text.split(/^## /m).slice(1).flatMap((part) => {
    const done = part.match(/^- ✓/gm)?.length ?? 0;
    const all = part.match(/^- \S+ \*\*D\d/gm)?.length ?? 0;
    return all > 0 ? [{ label: part.split(" results")[0].replace("FL-", ""), done, all }] : [];
  });
}

/** PROVENANCE.md: how many entries say each origin. */
export function readOrigins(text: string) {
  const count = { ai: 0, tool: 0, hand: 0 };
  const table = text.split(/^\| File \| Origin .*$/m)[1];
  for (const line of table.split("\n").filter((l) => l.startsWith("|") && !/^\|[-| ]+$/.test(l))) {
    const origin = cells(line)[1] ?? "";
    if (/^\**hand-written|, except .*hand-written/i.test(origin)) count.hand += 1;
    else if (/^AI-assisted/.test(origin)) count.ai += 1;
    else count.tool += 1;
  }
  return count;
}

export const headings = (text: string, level = 2) =>
  [...text.replace(/^```[\s\S]*?^```/gm, "").matchAll(new RegExp(`^#{${level}} (.+)$`, "gm"))].map((m) => plain(m[1]));
