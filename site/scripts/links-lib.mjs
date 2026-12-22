// Link checking for the built site (FL-M10 T11, spec M10.5): pure functions, no input or output.
// scripts/check-links.mjs reads dist/ and the repository.
import { BASE, REPO } from "./docs-lib.mjs";

const SITE = "https://sherurox.github.io";
const entities = { "&amp;": "&", "&quot;": '"', "&#39;": "'", "&#38;": "&" };
const plain = (text) => text.replace(/&(?:amp|quot|#39|#38);/g, (e) => entities[e]);

/** The ids and the link targets (href and src) in a page's tags. */
export function scan(html) {
  const ids = new Set();
  const refs = new Set();
  // Inline scripts can hold "<a href=" as text; what they add to the page is not checked here.
  const markup = html.replace(/(<script\b[^>]*>)[\s\S]*?<\/script>/g, "$1");
  for (const [tag] of markup.matchAll(/<[a-zA-Z][^<>]*>/g)) {
    for (const [, name, value] of tag.matchAll(/\s(id|href|src)="([^"]*)"/g)) (name === "id" ? ids : refs).add(plain(value));
  }
  return { ids, refs };
}

/** The anchors GitHub gives a Markdown file's headings. */
export function headingAnchors(markdown) {
  const seen = new Map();
  const out = new Set();
  for (const [, heading] of markdown.replace(/^```[\s\S]*?^```/gm, "").matchAll(/^#{1,6} (.+)$/gm)) {
    const text = heading.replace(/\]\([^)]*\)/g, "]").toLowerCase();
    const slug = text.replace(/[^\p{L}\p{M}\p{N}\p{Pc}\- ]/gu, "").replace(/ /g, "-");
    const n = seen.get(slug) ?? 0;
    seen.set(slug, n + 1);
    out.add(n === 0 ? slug : `${slug}-${n}`);
  }
  return out;
}

/**
 * What is wrong with a link on a page, or null. Checked: the site's own pages, files and anchors, and
 * links to files on this repository's main branch. Anything else is "outside" and not opened.
 *
 * `pages` maps a page's path ("/filinglens/ask/") to its ids; `files` holds the other built paths;
 * `repo` holds the repository's file paths; `anchors(path)` gives a Markdown file's heading anchors.
 */
export function problem(ref, page, { pages, files, repo, anchors }) {
  let url;
  try {
    url = new URL(ref, SITE + page);
  } catch {
    return "not a valid address";
  }
  const path = decodeURIComponent(url.pathname);
  const hash = decodeURIComponent(url.hash.slice(1));
  if (url.origin === SITE) {
    if (path !== BASE && !path.startsWith(`${BASE}/`)) return `outside ${BASE}/`;
    if (files.has(path)) return null;
    const ids = pages.get(path);
    if (!ids) return pages.has(`${path}/`) ? "no slash at the end" : "no such page";
    return hash === "" || ids.has(hash) ? null : `no element with id "${hash}"`;
  }
  const source = /^\/sherurox\/filinglens\/(?:blob|tree)\/main\/(.+?)\/?$/.exec(path);
  if (`${url.origin}${path}`.startsWith(`${REPO}/`) && source) {
    const inside = repo.has(source[1]) || [...repo].some((f) => f.startsWith(`${source[1]}/`));
    if (!inside) return "no such file in the repository";
    if (hash !== "" && source[1].endsWith(".md") && !anchors(source[1]).has(hash)) return `no heading "#${hash}"`;
    return null;
  }
  return "outside";
}
