import { Bar, BarChart, CartesianGrid, ErrorBar, ReferenceLine, Scatter, ScatterChart, Tooltip, XAxis, YAxis } from "recharts";
import type { ShareChange } from "../lib/drift";
import { pct, points, tick } from "../lib/format";
import { ChartFrame, Tip } from "./charts/ChartFrame";

const AXIS = { tickLine: false, axisLine: false, stroke: "var(--viz-ink-2)" } as const;
const MARGIN = { top: 4, right: 16, bottom: 0, left: 0 };
const LABEL_WIDTH = 150;

function ChangeTip({ active, payload }: { active?: boolean; payload?: readonly { payload?: ShareChange }[] }) {
  const c = payload?.[0]?.payload;
  if (!active || !c) return null;
  return (
    <div className="viz-tip">
      <p>{c.label}</p>
      <p>
        <strong>{points(c.change)}</strong> points [{points(c.low)}, {points(c.high)}]
      </p>
      <p>
        {pct(c.before)} to {pct(c.after)}
      </p>
    </div>
  );
}

/** Change in share per category with its interval; only a change that passed the test is colored. */
export function ShareChanges({ changes }: { changes: ShareChange[] }) {
  const series = [
    { key: "yes", label: "Detected after correction", color: "var(--viz-1)" },
    { key: "no", label: "Not detected", color: "var(--viz-muted)" },
  ];
  return (
    <ChartFrame
      title="Change in category share, FY2019 to FY2025"
      subtitle="Percentage points, with 95% intervals over companies"
      series={series}
      height={changes.length * 30 + 30}
      testid="chart-drift-categories"
    >
      <ScatterChart margin={MARGIN}>
        <CartesianGrid horizontal={false} stroke="var(--viz-grid)" />
        <XAxis type="number" dataKey="change" domain={[-0.08, 0.06]} ticks={[-0.08, -0.06, -0.04, -0.02, 0, 0.02, 0.04, 0.06]} tickFormatter={(v: number) => (v === 0 ? "0" : points(v).replace(/\.00$/, ""))} {...AXIS} />
        <YAxis type="category" dataKey="label" width={LABEL_WIDTH} allowDuplicatedCategory={false} domain={changes.map((c) => c.label)} interval={0} reversed {...AXIS} />
        <ReferenceLine x={0} stroke="var(--viz-muted)" />
        <Tooltip cursor={false} content={<ChangeTip />} />
        {series.map((s) => (
          <Scatter
            key={s.key}
            name={s.label}
            data={changes.filter((c) => c.drifted === (s.key === "yes")).map((c) => ({ ...c, error: [c.change - c.low, c.high - c.change] }))}
            fill={s.color}
            isAnimationActive={false}
          >
            <ErrorBar dataKey="error" direction="x" width={0} strokeWidth={2} stroke={s.color} />
          </Scatter>
        ))}
      </ScatterChart>
    </ChartFrame>
  );
}

export function Themes({ themes }: { themes: { label: string; before: number; after: number }[] }) {
  const series = [
    { key: "before", label: "FY2019", color: "var(--viz-muted)" },
    { key: "after", label: "FY2025", color: "var(--viz-1)" },
  ];
  return (
    <ChartFrame
      title="Paragraphs that mention a theme"
      subtitle="Keyword match, share of the sampled paragraphs"
      series={series}
      height={themes.length * 36 + 30}
      testid="chart-drift-themes"
    >
      <BarChart layout="vertical" data={themes} margin={MARGIN} barGap={2}>
        <CartesianGrid horizontal={false} stroke="var(--viz-grid)" />
        <XAxis type="number" tickFormatter={tick(pct)} {...AXIS} />
        <YAxis type="category" dataKey="label" width={LABEL_WIDTH} interval={0} {...AXIS} />
        <Tooltip cursor={{ fill: "var(--viz-grid)", opacity: 0.5 }} content={<Tip series={series} format={pct} />} />
        {series.map((s) => (
          <Bar key={s.key} dataKey={s.key} name={s.label} fill={s.color} maxBarSize={12} radius={[0, 4, 4, 0]} isAnimationActive={false} />
        ))}
      </BarChart>
    </ChartFrame>
  );
}
