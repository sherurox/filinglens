/**
 * Risk-category mix by fiscal year (FL-M9 T12), from the export's label counts.
 *
 * `panelMix` averages each company's own shares, so a company with 300 paragraphs doesn't count
 * six times as much as one with 50, and it uses only companies with labels in every year, so a
 * change isn't caused by companies entering or leaving.
 */
import type { Company, RiskYear } from "./export";

export interface MixRow {
  category: string;
  shares: number[];
}

export interface Mix {
  years: number[];
  rows: MixRow[];
}

const share = (y: RiskYear, category: string): number => (y.categories[category] ?? 0) / y.labeled;

/** Largest share in the latest year first; ties by name, so the order is stable. */
function ordered(rows: MixRow[]): MixRow[] {
  const last = (r: MixRow) => r.shares[r.shares.length - 1];
  return rows.sort((a, b) => last(b) - last(a) || a.category.localeCompare(b.category));
}

export function companyMix(company: Company, categories: string[]): Mix & { labeled: number[] } {
  const years = company.risk.years
    .filter((y) => y.labeled > 0)
    .sort((a, b) => a.fiscal_year - b.fiscal_year);
  const rows = categories
    .map((category) => ({ category, shares: years.map((y) => share(y, category)) }))
    .filter((r) => r.shares.some((s) => s > 0));
  return {
    years: years.map((y) => y.fiscal_year),
    labeled: years.map((y) => y.labeled),
    rows: years.length > 0 ? ordered(rows) : [],
  };
}

export function panelMix(companies: Company[], categories: string[]): Mix & { companies: number } {
  const labeled = companies.map((c) => new Map(c.risk.years.filter((y) => y.labeled > 0).map((y) => [y.fiscal_year, y])));
  const years = [...new Set(labeled.flatMap((m) => [...m.keys()]))].sort((a, b) => a - b);
  const panel = labeled.filter((m) => years.every((y) => m.has(y)));
  if (panel.length === 0) throw new Error("no company has labeled paragraphs in every fiscal year");
  const rows = categories.map((category) => ({
    category,
    shares: years.map((y) => panel.reduce((sum, m) => sum + share(m.get(y)!, category), 0) / panel.length),
  }));
  return { years, rows: ordered(rows), companies: panel.length };
}
