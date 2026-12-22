import { useEffect, useState, type ReactElement } from "react";
import { ResponsiveContainer } from "recharts";

export interface Series {
  key: string;
  label: string;
  color: string;
}

interface FrameProps {
  title: string;
  subtitle?: string;
  series: Series[];
  mark?: "line" | "box";
  height?: number;
  testid: string;
  children: ReactElement;
}

/**
 * Title, legend and a plot of fixed height. The plot is drawn only in the browser: its width isn't
 * known at build time, so server-drawn markup would not match and React would report it. The page's
 * table holds the same values for readers without JavaScript.
 */
export function ChartFrame({ title, subtitle, series, mark = "box", height = 240, testid, children }: FrameProps) {
  const [mounted, setMounted] = useState(false);
  useEffect(() => setMounted(true), []);
  return (
    <figure className="viz" data-testid={testid}>
      <figcaption>
        {title}
        {subtitle && <small>{subtitle}</small>}
      </figcaption>
      {series.length > 1 && (
        <ul className="viz-legend">
          {series.map((s) => (
            <li key={s.key}>
              <span className={mark === "line" ? "viz-key viz-key--line" : "viz-key"} style={{ background: s.color }} />
              {s.label}
            </li>
          ))}
        </ul>
      )}
      <div className="viz-plot" style={{ height }}>
        {mounted && (
          <ResponsiveContainer width="100%" height="100%">
            {children}
          </ResponsiveContainer>
        )}
      </div>
    </figure>
  );
}

interface TipProps {
  active?: boolean;
  label?: string | number;
  payload?: readonly { payload?: Record<string, unknown> }[];
  series: Series[];
  format: (v: number | null) => string;
  prefix?: string;
}

/** Every series at the hovered position, the value first; a gap shows as an en dash. */
export function Tip({ active, label, payload, series, format, prefix = "" }: TipProps) {
  const row = payload?.[0]?.payload;
  if (!active || !row) return null;
  return (
    <div className="viz-tip">
      <p>{`${prefix}${label ?? ""}`}</p>
      {series.map((s) => (
        <p key={s.key}>
          <span className="viz-key viz-key--line" style={{ background: s.color }} />
          <strong>{format((row[s.key] as number | null | undefined) ?? null)}</strong> {s.label}
        </p>
      ))}
    </div>
  );
}
