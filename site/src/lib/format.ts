/** Display formats for export values; null (not reported) shows as an en dash. */
const DASH = "–";

export function usd(v: number | null): string {
  if (v === null) return DASH;
  const a = Math.abs(v);
  const sign = v < 0 ? "−" : "";
  if (a >= 1e9) return `${sign}$${(a / 1e9).toFixed(1)}B`;
  if (a >= 1e6) return `${sign}$${(a / 1e6).toFixed(1)}M`;
  return `${sign}$${a.toLocaleString("en-US")}`;
}

export function pct(v: number | null): string {
  if (v === null) return DASH;
  return `${(v * 100).toFixed(1)}%`;
}

export function ratio(v: number | null): string {
  if (v === null) return DASH;
  return v.toFixed(2);
}
