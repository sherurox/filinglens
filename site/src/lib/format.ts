/** Display formats for export values; null (not reported) shows as an en dash. */
const DASH = "–";
const UNITS: [number, string][] = [
  [1e12, "T"],
  [1e9, "B"],
  [1e6, "M"],
];

export function usd(v: number | null): string {
  if (v === null) return DASH;
  const a = Math.abs(v);
  const sign = v < 0 ? "−" : "";
  for (const [size, unit] of UNITS) {
    if (a >= size) return `${sign}$${(a / size).toFixed(1)}${unit}`;
  }
  return `${sign}$${a.toLocaleString("en-US")}`;
}

export function pct(v: number | null): string {
  if (v === null) return DASH;
  return `${(v * 100).toFixed(1)}%`.replace("-", "−");
}

export function ratio(v: number | null): string {
  if (v === null) return DASH;
  return v.toFixed(2).replace("-", "−");
}

/** Share changes in percentage points, always signed: 0.0117 -> "+1.17". */
export function points(v: number): string {
  return `${v > 0 ? "+" : v < 0 ? "−" : ""}${Math.abs(v * 100).toFixed(2)}`;
}

/** Axis ticks: the same units without a trailing ".0" ("$400B", "20%"). */
export function tick(format: (v: number | null) => string): (v: number) => string {
  return (v) => format(v).replace(/\.0+(?=\D|$)/, "");
}
