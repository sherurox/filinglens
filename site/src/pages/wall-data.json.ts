// The numbers of the wall of companies on the home page (FL-M10 T17), loaded when it comes into view.
import { explorerExport } from "../lib/export";
import { ORDER, wallData } from "../lib/motion/data";
import { panelMix } from "../lib/riskMix";

export function GET() {
  const { index, bySlug } = explorerExport();
  const companies = index.companies.map((e) => bySlug.get(e.slug)!);
  return Response.json(wallData(companies, ORDER, panelMix(companies, index.categories).years));
}
