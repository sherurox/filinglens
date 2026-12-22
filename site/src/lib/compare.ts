/** What the compare page loads per company: a slim copy of its export file (FL-M9 T12). */
import type { Company } from "./export";
import { SECTOR_LABELS } from "./export";

export interface CompareRow {
  fiscal_year: number;
  revenue: number | null;
  net_income: number | null;
  assets: number | null;
  operating_margin: number | null;
  net_margin: number | null;
  revenue_growth: number | null;
  liabilities_to_equity: number | null;
}

export interface CompareDoc {
  slug: string;
  ticker: string;
  name: string;
  sector: string;
  rows: CompareRow[];
  rows_missing: string | null;
  risk: { fiscal_year: number; labeled: number; shares: Record<string, number> } | null;
  risk_missing: string | null;
}

export function compareDoc(c: Company): CompareDoc {
  const latest = c.risk.years.filter((y) => y.labeled > 0).sort((a, b) => b.fiscal_year - a.fiscal_year)[0];
  return {
    slug: c.slug,
    ticker: c.ticker,
    name: c.name,
    sector: SECTOR_LABELS[c.sector],
    rows: c.financials.rows.map((r) => ({
      fiscal_year: r.fiscal_year,
      revenue: r.revenue,
      net_income: r.net_income,
      assets: r.assets,
      operating_margin: r.operating_margin,
      net_margin: r.net_margin,
      revenue_growth: r.revenue_growth,
      liabilities_to_equity: r.liabilities_to_equity,
    })),
    rows_missing: c.financials.missing_reason,
    risk: latest
      ? {
          fiscal_year: latest.fiscal_year,
          labeled: latest.labeled,
          shares: Object.fromEntries(Object.entries(latest.categories).map(([k, n]) => [k, n / latest.labeled])),
        }
      : null,
    risk_missing: c.risk.missing_reason,
  };
}
