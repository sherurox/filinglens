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

/**
 * What we found out later about a recorded answer. The answer and its score stay as they were.
 */
export const CORRECTIONS: Record<string, string> = {
  "test-025":
    "This figure is wrong. Merck's revenue grew by about 11% in 2019. It was restated after a spin-off, and our table compared the restated 2019 with the unrestated 2018. The checker passed the answer because it used the same table. Found on 23 December 2026 and fixed in version 1.1.1. The answer and its score stay as they were recorded.",
};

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
