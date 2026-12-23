/**
 * What the moving pictures show (FL-M10 T17), computed from the explorer export at build time.
 * Pure functions; the browser gets the result as JSON.
 */
import type { Company } from "../export";
import type { Mix } from "../riskMix";

/** Paragraphs that one mark stands for. */
export const PER_MARK = 50;

export interface MarksData {
  years: number[];
  /** All risk paragraphs, labeled or not: the number the marks spell. */
  total: number;
  /** Per category: labeled paragraphs in each year, and the marks that stand for them. */
  categories: { label: string; paragraphs: number[]; marks: number[] }[];
  companies: { name: string; href: string; paragraphs: number; marks: number }[];
}

export interface LensData {
  years: number[];
  companies: number;
  rows: { label: string; shares: number[] }[];
}

/** Split `total` whole marks in proportion to `weights`; the largest remainders get the rest. */
export function apportion(total: number, weights: number[]): number[] {
  const sum = weights.reduce((a, b) => a + b, 0);
  if (sum === 0) return weights.map(() => 0);
  const exact = weights.map((w) => (w * total) / sum);
  const out = exact.map(Math.floor);
  const rest = total - out.reduce((a, b) => a + b, 0);
  exact
    .map((x, i) => ({ i, part: x - out[i] }))
    .sort((a, b) => b.part - a.part || a.i - b.i)
    .slice(0, rest)
    .forEach(({ i }) => (out[i] += 1));
  return out;
}

export function marksData(companies: Company[], labels: [string, string][], href: (slug: string) => string): MarksData {
  const years = [...new Set(companies.flatMap((c) => c.risk.years.map((y) => y.fiscal_year)))].sort((a, b) => a - b);
  const categories = labels.map(([id, label]) => {
    const paragraphs = years.map((year) =>
      companies.reduce((n, c) => n + (c.risk.years.find((y) => y.fiscal_year === year)?.categories[id] ?? 0), 0),
    );
    return { label, paragraphs, marks: paragraphs.map((n) => Math.round(n / PER_MARK)) };
  });
  const marks = categories.reduce((n, c) => n + c.marks.reduce((a, b) => a + b, 0), 0);
  const labeled = companies.map((c) => c.risk.years.reduce((n, y) => n + y.labeled, 0));
  const each = apportion(marks, labeled);
  return {
    years,
    total: companies.reduce((n, c) => n + c.risk.years.reduce((m, y) => m + y.paragraphs, 0), 0),
    categories,
    companies: companies.map((c, i) => ({ name: c.name, href: href(c.slug), paragraphs: labeled[i], marks: each[i] })),
  };
}

export function lensData(mix: Mix & { companies: number }, labels: [string, string][]): LensData {
  return {
    years: mix.years,
    companies: mix.companies,
    rows: labels.map(([id, label]) => {
      const row = mix.rows.find((r) => r.category === id);
      if (!row) throw new Error(`motion: no category ${id} in the mix`);
      return { label, shares: row.shares };
    }),
  };
}

/** The order of the categories in both pictures: small and changing first, the largest last. */
export const ORDER = [
  "health_pandemic", "climate_environment", "technology_cyber", "geopolitical_international", "people",
  "operations_supply", "macro_market", "competition_demand", "financial_capital", "strategy_corporate", "regulatory_legal",
];

export interface DotsData {
  years: number[];
  total: number;
  /** The last entry holds the paragraphs without a valid label, so that no paragraph is missing. */
  categories: { label: string; paragraphs: number[] }[];
}

export function dotsData(companies: Company[], marks: MarksData): DotsData {
  const without = marks.years.map((year) =>
    companies.reduce((n, c) => {
      const y = c.risk.years.find((r) => r.fiscal_year === year);
      return n + (y ? y.paragraphs - y.labeled : 0);
    }, 0),
  );
  const categories = marks.categories.map(({ label, paragraphs }) => ({ label, paragraphs }));
  return { years: marks.years, total: marks.total, categories: [...categories, { label: "No valid label", paragraphs: without }] };
}

export interface WallData {
  years: number[];
  /** By category: the share that gets the full color, and per company its share in each year. */
  risks: { full: number; shares: (number | null)[][] }[];
}

/** Shares in percent with one decimal; null when a company has no labeled paragraphs that year. */
export function wallData(companies: Company[], ids: string[], years: number[]): WallData {
  return {
    years,
    risks: ids.map((id) => {
      const shares = companies.map((c) =>
        years.map((year) => {
          const y = c.risk.years.find((r) => r.fiscal_year === year);
          return y && y.labeled > 0 ? Math.round((1000 * (y.categories[id] ?? 0)) / y.labeled) / 10 : null;
        }),
      );
      const all = shares.flat().filter((s) => s !== null).sort((a, b) => a - b);
      return { full: Math.max(1, Math.round(all[Math.floor(all.length * 0.97)])), shares };
    }),
  };
}
