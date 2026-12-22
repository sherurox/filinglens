import { pct, usd } from "../lib/format";
import { YearBars, YearLines, type YearRow } from "./charts/YearCharts";

/** Company page: dollars and margins in separate charts, because they don't share a scale. */
export default function CompanyCharts({ rows }: { rows: YearRow[] }) {
  return (
    <div className="viz-row">
      <YearBars
        title="Revenue and net income"
        rows={rows}
        format={usd}
        testid="chart-income"
        series={[
          { key: "revenue", label: "Revenue", color: "var(--viz-1)" },
          { key: "net_income", label: "Net income", color: "var(--viz-2)" },
        ]}
      />
      <YearLines
        title="Margins"
        rows={rows}
        format={pct}
        testid="chart-margins"
        series={[
          { key: "operating_margin", label: "Operating margin", color: "var(--viz-1)" },
          { key: "net_margin", label: "Net margin", color: "var(--viz-2)" },
        ]}
      />
    </div>
  );
}
