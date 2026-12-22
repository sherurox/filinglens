/** FL-M7's drift results, read from the committed bench file at build time (FL-M9 T12). */
import summary from "../../../bench/drift_summary.json";
import { CATEGORY_LABELS } from "./export";

export interface ShareChange {
  label: string;
  before: number;
  after: number;
  change: number;
  low: number;
  high: number;
  p_holm: number;
  drifted: boolean;
}

const THEMES: Record<string, string> = {
  artificial_intelligence: "Artificial intelligence",
  climate: "Climate",
  cybersecurity: "Cybersecurity",
  energy_prices: "Energy prices",
  inflation: "Inflation",
  interest_rates: "Interest rates",
  labor: "Labor",
  pandemic: "Pandemic",
  supply_chain: "Supply chain",
  trade_tariffs: "Trade and tariffs",
};

export const drift = {
  companies: summary.companies,
  perYear: summary.per_year["2019"],
  changes: summary.categories
    .map(
      (c): ShareChange => ({
        label: CATEGORY_LABELS[c.category] ?? c.category,
        before: c.share_2019,
        after: c.share_2025,
        change: c.share_change,
        low: c.share_change_ci95[0],
        high: c.share_change_ci95[1],
        p_holm: c.p_holm,
        drifted: c.drifted,
      }),
    )
    // Detected first: the chart lists its series in this order, so the table must too.
    .sort((a, b) => Number(b.drifted) - Number(a.drifted) || b.change - a.change || a.label.localeCompare(b.label)),
  themes: Object.entries(summary.year_profile["2019"].theme_share)
    .map(([k, before]) => ({
      label: THEMES[k] ?? k,
      before,
      after: summary.year_profile["2025"].theme_share[k as keyof (typeof summary.year_profile)["2025"]["theme_share"]],
    }))
    .sort((a, b) => b.after - a.after || a.label.localeCompare(b.label)),
};
