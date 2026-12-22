/**
 * The explorer export (FL-M9 T4) as the site sees it: src/data/export/index.json plus one
 * companies/<cik>.json per company. Loaded at build time only.
 *
 * The build fails, with the reason, if the export is missing or doesn't agree with its index:
 * a page count that silently differs from the export would break the "one page per universe
 * company" check.
 */

export type Sector =
  | "finance"
  | "manufacturing"
  | "mining_energy"
  | "retail"
  | "services"
  | "transport_utilities";

export interface IndexEntry {
  cik: number;
  ticker: string;
  slug: string;
  name: string;
  sector: Sector;
  sic_description: string;
  file: string;
  has_financials: boolean;
  has_risk: boolean;
  has_peers: boolean;
  first_year: number | null;
  last_year: number | null;
}

export interface ExportIndex {
  export_version: 1;
  categories: string[];
  companies: IndexEntry[];
}

export interface FinancialRow {
  fiscal_year: number;
  value_date: string;
  revenue: number | null;
  net_income: number | null;
  operating_income: number | null;
  assets: number | null;
  liabilities: number | null;
  equity: number | null;
  net_margin: number | null;
  operating_margin: number | null;
  liabilities_to_equity: number | null;
  equity_multiplier: number | null;
  revenue_growth: number | null;
  assets_growth: number | null;
}

export interface RiskYear {
  fiscal_year: number;
  paragraphs: number;
  labeled: number;
  invalid: number;
  not_a_risk_attempts: number;
  categories: Record<string, number>;
}

export interface Peer {
  cik: number;
  ticker: string;
  name: string;
  sector: Sector;
  score: number;
}

export interface Filing {
  fiscal_year: number;
  report_date: string;
  accession: string;
  url: string;
  risk_paragraphs: number;
}

export interface Company {
  export_version: 1;
  cik: number;
  ticker: string;
  slug: string;
  name: string;
  sector: Sector;
  sic: number;
  sic_description: string;
  universe_rank: number;
  financials: { source: string; rows: FinancialRow[]; missing_reason: string | null };
  risk: { model: string; note: string; years: RiskYear[]; missing_reason: string | null };
  peers: { method: string; alpha: number; items: Peer[]; missing_reason: string | null };
  filings: Filing[];
}

const indexFiles = import.meta.glob<{ default: ExportIndex }>("../data/export/index.json", {
  eager: true,
});
const companyFiles = import.meta.glob<{ default: Company }>("../data/export/companies/*.json", {
  eager: true,
});

/** Check the export against its index; returns the problems found (empty = consistent). */
export function exportProblems(index: ExportIndex | undefined, files: Record<string, Company>): string[] {
  if (!index) return ["src/data/export/index.json is missing: run the export (FL-M9 T4) first"];
  const problems: string[] = [];
  if (index.export_version !== 1) problems.push(`export_version ${index.export_version}, expected 1`);
  if (index.companies.length === 0) problems.push("index.json lists no companies");
  const slugs = new Set<string>();
  for (const e of index.companies) {
    const doc = files[e.file];
    if (!doc) problems.push(`${e.ticker}: ${e.file} is listed in index.json but missing`);
    else if (doc.cik !== e.cik || doc.slug !== e.slug) problems.push(`${e.file}: cik/slug differ from index.json`);
    if (slugs.has(e.slug)) problems.push(`duplicate slug ${e.slug}`);
    slugs.add(e.slug);
  }
  const listed = new Set(index.companies.map((e) => e.file));
  for (const f of Object.keys(files)) {
    if (!listed.has(f)) problems.push(`${f} exists but isn't listed in index.json`);
  }
  return problems;
}

function load(): { index: ExportIndex; bySlug: Map<string, Company> } {
  const index = Object.values(indexFiles)[0]?.default;
  const files: Record<string, Company> = {};
  for (const [path, mod] of Object.entries(companyFiles)) {
    files[path.replace("../data/export/", "")] = mod.default;
  }
  const problems = exportProblems(index, files);
  if (problems.length > 0) {
    throw new Error(`Explorer export check failed:\n- ${problems.slice(0, 20).join("\n- ")}`);
  }
  const bySlug = new Map<string, Company>();
  for (const e of index!.companies) bySlug.set(e.slug, files[e.file]);
  return { index: index!, bySlug };
}

let cached: ReturnType<typeof load> | undefined;

/** The checked export (loaded once per build). */
export function explorerExport(): { index: ExportIndex; bySlug: Map<string, Company> } {
  cached ??= load();
  return cached;
}

export const SECTOR_LABELS: Record<Sector, string> = {
  finance: "Finance",
  manufacturing: "Manufacturing",
  mining_energy: "Mining and energy",
  retail: "Retail",
  services: "Services",
  transport_utilities: "Transport and utilities",
};

export const CATEGORY_LABELS: Record<string, string> = {
  not_a_risk: "Not a risk",
  macro_market: "Macro and markets",
  competition_demand: "Competition and demand",
  regulatory_legal: "Regulatory and legal",
  technology_cyber: "Technology and cyber",
  operations_supply: "Operations and supply",
  financial_capital: "Financial and capital",
  people: "People",
  health_pandemic: "Health and pandemic",
  climate_environment: "Climate and environment",
  geopolitical_international: "Geopolitical and international",
  strategy_corporate: "Strategy and corporate",
};
