import { Bar, BarChart, CartesianGrid, Line, LineChart, ReferenceLine, Tooltip, XAxis, YAxis } from "recharts";
import { tick } from "../../lib/format";
import { ChartFrame, Tip, type Series } from "./ChartFrame";

export type YearRow = { fiscal_year: number } & Record<string, number | null>;

interface Props {
  title: string;
  subtitle?: string;
  rows: YearRow[];
  series: Series[];
  format: (v: number | null) => string;
  testid: string;
}

/** Fill skipped fiscal years with nulls: a gap in the data must look like a gap. */
export function everyYear(rows: YearRow[]): YearRow[] {
  const byYear = new Map(rows.map((r) => [r.fiscal_year, r]));
  const years = [...byYear.keys()];
  const first = Math.min(...years);
  return Array.from({ length: Math.max(...years) - first + 1 }, (_, i) => byYear.get(first + i) ?? { fiscal_year: first + i });
}

/** Series with at least one value; a legend entry with nothing drawn would look like a bug. */
const present = (rows: YearRow[], series: Series[]) => series.filter((s) => rows.some((r) => (r[s.key] ?? null) !== null));

const AXIS = { tickLine: false, axisLine: false, stroke: "var(--viz-ink-2)" } as const;
const MARGIN = { top: 8, right: 12, bottom: 0, left: 0 };

export function YearBars({ title, subtitle, rows, series, format, testid }: Props) {
  const shown = present(rows, series);
  if (shown.length === 0) return null;
  return (
    <ChartFrame title={title} subtitle={subtitle} series={shown} testid={testid}>
      <BarChart data={everyYear(rows)} margin={MARGIN} barGap={2}>
        <CartesianGrid vertical={false} stroke="var(--viz-grid)" />
        <XAxis dataKey="fiscal_year" {...AXIS} />
        <YAxis width={60} tickFormatter={tick(format)} {...AXIS} />
        <ReferenceLine y={0} stroke="var(--viz-muted)" />
        <Tooltip cursor={{ fill: "var(--viz-grid)", opacity: 0.5 }} content={<Tip series={shown} format={format} prefix="FY" />} />
        {shown.map((s) => (
          <Bar key={s.key} dataKey={s.key} name={s.label} fill={s.color} maxBarSize={24} radius={[4, 4, 0, 0]} isAnimationActive={false} />
        ))}
      </BarChart>
    </ChartFrame>
  );
}

export function YearLines({ title, subtitle, rows, series, format, testid }: Props) {
  const shown = present(rows, series);
  if (shown.length === 0) return null;
  return (
    <ChartFrame title={title} subtitle={subtitle} series={shown} mark="line" testid={testid}>
      <LineChart data={everyYear(rows)} margin={MARGIN}>
        <CartesianGrid vertical={false} stroke="var(--viz-grid)" />
        <XAxis dataKey="fiscal_year" padding={{ left: 12, right: 12 }} {...AXIS} />
        <YAxis width={60} tickFormatter={tick(format)} {...AXIS} />
        <ReferenceLine y={0} stroke="var(--viz-muted)" />
        <Tooltip cursor={{ stroke: "var(--viz-muted)" }} content={<Tip series={shown} format={format} prefix="FY" />} />
        {shown.map((s) => (
          <Line
            key={s.key}
            dataKey={s.key}
            name={s.label}
            stroke={s.color}
            strokeWidth={2}
            dot={{ r: 4, fill: s.color, stroke: "var(--viz-surface)", strokeWidth: 2 }}
            connectNulls={false}
            isAnimationActive={false}
          />
        ))}
      </LineChart>
    </ChartFrame>
  );
}
