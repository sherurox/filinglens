import { useEffect, useMemo, useState } from "react";

/** One row of the search list (a slim copy of the export's index entry). */
export interface SearchItem {
  ticker: string;
  name: string;
  sector: string;
  sectorLabel: string;
  href: string;
}

interface Props {
  items: SearchItem[];
  sectors: { value: string; label: string }[];
  limit?: number;
  /** Show the list only once something is typed or chosen, and tell the page what matches. */
  quiet?: boolean;
}

/** Company search: filters the index by ticker or name, and by sector. Runs in the browser. */
export default function CompanySearch({ items, sectors, limit = 25, quiet = false }: Props) {
  const [query, setQuery] = useState("");
  const [sector, setSector] = useState("");

  const matches = useMemo(() => {
    const q = query.trim().toLowerCase();
    const hits = items.filter(
      (c) =>
        (sector === "" || c.sector === sector) &&
        (q === "" || c.ticker.toLowerCase().includes(q) || c.name.toLowerCase().includes(q)),
    );
    // Exact ticker first, then tickers that start with the query, then the rest (index order).
    const rank = (c: SearchItem) =>
      q === "" ? 2 : c.ticker.toLowerCase() === q ? 0 : c.ticker.toLowerCase().startsWith(q) ? 1 : 2;
    return hits.map((c, i) => ({ c, i })).sort((a, b) => rank(a.c) - rank(b.c) || a.i - b.i).map((x) => x.c);
  }, [items, query, sector]);

  const idle = query.trim() === "" && sector === "";
  useEffect(() => {
    if (!quiet) return;
    const slugs = idle ? null : new Set(matches.map((c) => c.href.split("/").at(-2)));
    document.dispatchEvent(new CustomEvent("company-filter", { detail: { slugs } }));
  }, [quiet, idle, matches]);

  const shown = quiet && idle ? [] : matches.slice(0, limit);
  return (
    <div className="company-search" data-testid="company-search">
      <div className="company-search__controls">
        <label>
          <span>Ticker or name</span>
          <input
            type="search"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="e.g. AAPL or Apple"
            autoComplete="off"
            data-testid="company-search-input"
          />
        </label>
        <label>
          <span>Sector</span>
          <select value={sector} onChange={(e) => setSector(e.target.value)} data-testid="company-search-sector">
            <option value="">All sectors</option>
            {sectors.map((s) => (
              <option key={s.value} value={s.value}>
                {s.label}
              </option>
            ))}
          </select>
        </label>
      </div>
      <p aria-live="polite" data-testid="company-search-count">
        {matches.length === items.length
          ? `${items.length} companies`
          : `${matches.length} of ${items.length} companies`}
        {shown.length > 0 && matches.length > shown.length ? ` (showing the first ${shown.length})` : ""}
      </p>
      <ul className="company-search__results">
        {shown.map((c) => (
          <li key={c.ticker}>
            <a href={c.href}>
              <strong>{c.ticker}</strong> {c.name}
            </a>{" "}
            <span className="company-search__sector">{c.sectorLabel}</span>
          </li>
        ))}
      </ul>
    </div>
  );
}
