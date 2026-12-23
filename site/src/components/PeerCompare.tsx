import { createElement, useEffect, useMemo, useState } from "react";
import type { CompareDoc, CompareRow } from "../lib/compare";
import { pct, ratio, usd } from "../lib/format";
import { YearLines, type YearRow } from "./charts/YearCharts";

interface Props {
  companies: { slug: string; label: string }[];
  categories: { key: string; label: string }[];
  defaults: string[];
  /** Site paths with the base: `${dataBase}aapl.json`, `${companyBase}aapl/`. */
  dataBase: string;
  companyBase: string;
}

const METRICS: { key: keyof CompareRow; label: string; format: (v: number | null) => string }[] = [
  { key: "revenue", label: "Revenue", format: usd },
  { key: "net_income", label: "Net income", format: usd },
  { key: "assets", label: "Assets", format: usd },
  { key: "operating_margin", label: "Operating margin", format: pct },
  { key: "net_margin", label: "Net margin", format: pct },
  { key: "revenue_growth", label: "Revenue growth", format: pct },
  { key: "liabilities_to_equity", label: "Liabilities / equity", format: ratio },
];
/** Three slots: the most lines that stay distinct in every pair for color-blind readers. */
const COLORS = ["var(--viz-1)", "var(--viz-2)", "var(--viz-3)"];

/** Slots from `?c=aapl,,jnj`: position matters, because a company's color is its slot's. */
export function parseSlots(search: string, known: Set<string>): string[] | null {
  const raw = new URLSearchParams(search).get("c");
  if (raw === null) return null;
  const seen = new Set<string>();
  const slots = raw
    .toLowerCase()
    .split(",")
    .slice(0, COLORS.length)
    .map((s) => (known.has(s) && !seen.has(s) ? (seen.add(s), s) : ""));
  return COLORS.map((_, i) => slots[i] ?? "");
}

/** Up to three companies on one metric, plus their latest risk mix. The choice lives in the URL. */
export default function PeerCompare({ companies, categories, defaults, dataBase, companyBase }: Props) {
  const known = useMemo(() => new Set(companies.map((c) => c.slug)), [companies]);
  // null until the URL has been read in the browser, so the first render matches the built HTML.
  const [slots, setSlots] = useState<string[] | null>(null);
  const [metricKey, setMetricKey] = useState<keyof CompareRow>("revenue");
  const [docs, setDocs] = useState<Record<string, CompareDoc | "failed">>({});

  useEffect(() => setSlots(parseSlots(window.location.search, known) ?? defaults), [known, defaults]);

  useEffect(() => {
    // Keyed by company, so a slow answer can't land in another company's slot.
    for (const slug of new Set(slots ?? [])) {
      if (slug === "" || docs[slug] !== undefined) continue;
      fetch(`${dataBase}${slug}.json`)
        .then((r) => (r.ok ? (r.json() as Promise<CompareDoc>) : Promise.reject(new Error(String(r.status)))))
        .catch((): "failed" => "failed")
        .then((doc) => setDocs((d) => ({ ...d, [slug]: doc })));
    }
  }, [slots, dataBase]);

  useEffect(() => void import("../lib/motion/piles"), []); // defines the custom element, in the browser only

  function choose(i: number, slug: string) {
    const next = (slots ?? defaults).map((s, j) => (j === i ? slug : s));
    setSlots(next);
    if (docs[slug] === "failed") setDocs(({ [slug]: _, ...rest }) => rest); // choosing again retries
    window.history.replaceState(null, "", `${window.location.pathname}?c=${next.join(",")}`);
  }

  const metric = METRICS.find((m) => m.key === metricKey)!;
  const chosen = (slots ?? []).flatMap((slug, i) => (slug === "" ? [] : [{ slug, color: COLORS[i], doc: docs[slug] }]));
  const loaded = chosen.flatMap((c) => (c.doc && c.doc !== "failed" ? [{ ...c, doc: c.doc }] : []));
  const loading = slots === null || chosen.some((c) => c.doc === undefined);

  const rows: YearRow[] = useMemo(() => {
    const byYear = new Map<number, YearRow>();
    for (const { slug, doc } of loaded) {
      for (const r of doc.rows) {
        const row = byYear.get(r.fiscal_year) ?? ({ fiscal_year: r.fiscal_year } as YearRow);
        row[slug] = r[metricKey];
        byYear.set(r.fiscal_year, row);
      }
    }
    return [...byYear.values()].sort((a, b) => a.fiscal_year - b.fiscal_year);
  }, [slots, docs, metricKey]);
  const withValues = loaded.filter((c) => rows.some((r) => (r[c.slug] ?? null) !== null));
  const mixed = loaded.filter((c) => c.doc.risk !== null);

  // The picture is a custom element: React sets this attribute, and it draws.
  const picture = createElement(
    "compare-piles",
    {
      class: "motion night",
      "data-testid": "compare-piles",
      hidden: mixed.length === 0 ? true : undefined,
      "data-companies": JSON.stringify(mixed.map((c) => ({ slot: slots!.indexOf(c.slug), ticker: `${c.doc.ticker} FY${c.doc.risk!.fiscal_year}`, shares: categories.map((k) => c.doc.risk!.shares[k.key] ?? 0) }))),
    },
    <canvas key="canvas" aria-hidden="true" />,
    <div key="row" className="motion__row">
      <button type="button" className="motion__play">Pause</button>
      <p className="motion__text" style={{ flex: "1 1 16rem" }} />
    </div>,
    <p key="note">One mark is 1% of a company’s risk paragraphs in its latest report. The colors are those of the choices above.</p>,
    <script key="data" type="application/json" dangerouslySetInnerHTML={{ __html: JSON.stringify({ labels: categories.map((k) => k.label) }) }} />,
  );

  return (
    <div className="compare" data-testid="compare" data-state={loading ? "loading" : "ready"}>
      <div className="compare__controls">
        {COLORS.map((color, i) => (
          <label key={color}>
            <span>
              <span className="viz-key" style={{ background: color }} /> Company {i + 1}
            </span>
            <select value={slots?.[i] ?? ""} onChange={(e) => choose(i, e.target.value)} data-testid={`compare-company-${i + 1}`}>
              <option value="">None</option>
              {companies.map((c) => (
                <option key={c.slug} value={c.slug} disabled={slots?.includes(c.slug) && slots[i] !== c.slug}>
                  {c.label}
                </option>
              ))}
            </select>
          </label>
        ))}
        <label>
          <span>Metric</span>
          <select value={metricKey} onChange={(e) => setMetricKey(e.target.value as keyof CompareRow)} data-testid="compare-metric">
            {METRICS.map((m) => (
              <option key={m.key} value={m.key}>
                {m.label}
              </option>
            ))}
          </select>
        </label>
      </div>

      {picture}

      <div aria-live="polite">
        {!loading && chosen.length === 0 && <p>Choose a company to start.</p>}
        {chosen.filter((c) => c.doc === "failed").map((c) => (
          <p key={c.slug} data-testid="compare-failed">
            {c.slug.toUpperCase()} couldn't be loaded. Choose it again to retry.
          </p>
        ))}
        {loaded
          .filter((c) => !withValues.includes(c))
          .map((c) => (
            <p key={c.slug} data-testid="compare-no-values">
              {c.doc.ticker}: no {metric.label.toLowerCase()} to show{c.doc.rows_missing ? ` (${c.doc.rows_missing})` : ""}.
            </p>
          ))}
      </div>

      {withValues.length > 0 && (
        <>
          <YearLines
            title={`${metric.label} by fiscal year`}
            subtitle="Fiscal year = the year the fiscal year ended"
            rows={rows}
            format={metric.format}
            testid="chart-compare"
            series={withValues.map((c) => ({ key: c.slug, label: c.doc.ticker, color: c.color }))}
          />
          <div className="table-wrap">
            <table className="compare__table" data-testid="compare-table">
              <thead>
                <tr>
                  <th scope="col">{metric.label}</th>
                  {withValues.map((c) => (
                    <th scope="col" key={c.slug}>
                      <a href={`${companyBase}${c.slug}/`}>{c.doc.ticker}</a>
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {[...rows].reverse().map((r) => (
                  <tr key={r.fiscal_year}>
                    <th scope="row">{r.fiscal_year}</th>
                    {withValues.map((c) => (
                      <td key={c.slug}>{metric.format(r[c.slug] ?? null)}</td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}

      {mixed.length > 0 && (
        <>
          <h2 id="risk-mix">Risk categories, latest 10-K</h2>
          <MixTable companies={mixed.map((c) => c.doc)} categories={categories} />
        </>
      )}
      {loaded
        .filter((c) => c.doc.risk === null)
        .map((c) => (
          <p key={c.slug}>
            {c.doc.ticker}: no risk categories ({c.doc.risk_missing}).
          </p>
        ))}
    </div>
  );
}

function MixTable({ companies, categories }: { companies: CompareDoc[]; categories: Props["categories"] }) {
  const value = (c: CompareDoc, key: string) => c.risk!.shares[key] ?? 0;
  const max = Math.max(...companies.flatMap((c) => categories.map((k) => value(c, k.key))));
  return (
    <div className="table-wrap">
      <table className="mix" data-testid="compare-mix">
        <thead>
          <tr>
            <th scope="col">Share of labeled paragraphs, %</th>
            {companies.map((c) => (
              <th scope="col" key={c.slug}>
                {c.ticker} FY{c.risk!.fiscal_year}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {categories.map((k) => (
            <tr key={k.key}>
              <th scope="row">{k.label}</th>
              {companies.map((c) => (
                <td key={c.slug} style={{ "--share": (value(c, k.key) / max).toFixed(3) } as React.CSSProperties}>
                  {(value(c, k.key) * 100).toFixed(0)}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
        <tfoot>
          <tr>
            <th scope="row">Labeled paragraphs</th>
            {companies.map((c) => (
              <td key={c.slug}>{c.risk!.labeled}</td>
            ))}
          </tr>
        </tfoot>
      </table>
    </div>
  );
}
