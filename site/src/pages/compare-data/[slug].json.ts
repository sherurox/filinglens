// One small JSON file per company, written at build time; the compare page fetches only the ones
// the reader picks instead of shipping all 300 companies in the page (FL-M9 T12).
import type { APIRoute } from "astro";
import { compareDoc } from "../../lib/compare";
import { explorerExport, type Company } from "../../lib/export";

export function getStaticPaths() {
  const { index, bySlug } = explorerExport();
  return index.companies.map((e) => ({ params: { slug: e.slug }, props: { company: bySlug.get(e.slug)! } }));
}

export const GET: APIRoute = ({ props }) => Response.json(compareDoc((props as { company: Company }).company));
