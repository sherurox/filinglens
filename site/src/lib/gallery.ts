/** The recorded answers of the FL-M6 test run (src/data/gallery.json, app/gallery.py; FL-M9 T12). */
import doc from "../data/gallery.json";

export interface Citation {
  tag: string;
  text: string;
  links: { fiscal_year: number; url: string }[];
}

export interface GalleryItem {
  qid: string;
  template: string;
  answerable: boolean;
  question: string;
  status: string;
  text: string;
  problems: string[];
  citations: Citation[];
  rubric: Record<string, boolean>;
  success: boolean;
  note: string;
}

export const galleryRun = doc.run;
export const galleryItems: GalleryItem[] = doc.questions;

export const TEMPLATES: [string, string][] = [
  ["risk_change_metric", "How a risk disclosure and a metric changed"],
  ["metric_margin_risk", "Margins and risk in one year"],
  ["peer_compare", "Two companies compared"],
  ["growth", "Growth"],
  ["missing_data", "Figures the data doesn't have"],
];

export const RUBRIC: [string, string][] = [
  ["R1", "Figures correct"],
  ["R2", "Every claim cited"],
  ["R3", "Covers every part"],
  ["R4", "Faithful to the excerpts"],
  ["R5", "No unsupported claims"],
];

export type Part = { text: string } | { tag: string };

/** An answer as paragraphs of text and citation marks: "Up 5% [F2]." -> text, tag F2, text. */
export function paragraphs(text: string): Part[][] {
  return text
    .split(/\n\s*\n/)
    .filter((p) => p.trim() !== "")
    .map((p) =>
      p
        .trim()
        .split(/(\[F?\d+\])/)
        .filter((s) => s !== "")
        .map((s) => (/^\[F?\d+\]$/.test(s) ? { tag: s.slice(1, -1) } : { text: s })),
    );
}
