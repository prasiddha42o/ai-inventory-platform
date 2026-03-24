"use client";

import { Area, ComposedChart, Line, ResponsiveContainer, Tooltip, XAxis, YAxis, CartesianGrid } from "recharts";

export interface TrendPoint {
  date: string;
  value: number;
  // forecast confidence bounds -- present for predicted-demand series
  // (app.workers.training_task populates ForecastResult.confidence_lower/
  // upper), absent for historical actuals. Both must be set for a point to
  // render in the band; either missing just draws the point line alone.
  lower?: number | null;
  upper?: number | null;
}

export function DemandTrendChart({ data, label = "Quantity" }: { data: TrendPoint[]; label?: string }) {
  if (data.length === 0) {
    return <p className="py-12 text-center text-sm text-muted-foreground">No data yet</p>;
  }

  const hasBand = data.some((d) => d.lower != null && d.upper != null);
  // recharts' way to draw an asymmetric band: stack an invisible Area up to
  // `lower`, then a visible Area for just the `upper - lower` slice on top
  // of it -- two Areas sharing a stackId, not one Area with a range.
  const chartData = data.map((d) => ({
    ...d,
    band: d.lower != null && d.upper != null ? d.upper - d.lower : null,
  }));

  return (
    <ResponsiveContainer width="100%" height={280}>
      <ComposedChart data={chartData} margin={{ top: 8, right: 16, bottom: 0, left: -16 }}>
        <CartesianGrid strokeDasharray="3 3" className="stroke-border" />
        <XAxis dataKey="date" tick={{ fontSize: 12 }} tickLine={false} axisLine={false} />
        <YAxis tick={{ fontSize: 12 }} tickLine={false} axisLine={false} />
        <Tooltip
          contentStyle={{
            borderRadius: 8,
            border: "1px solid hsl(var(--border))",
            fontSize: 12,
          }}
        />
        {hasBand && (
          <>
            <Area
              type="monotone"
              dataKey="lower"
              stackId="band"
              stroke="none"
              fill="transparent"
              isAnimationActive={false}
            />
            <Area
              type="monotone"
              dataKey="band"
              stackId="band"
              stroke="none"
              fill="hsl(var(--primary))"
              fillOpacity={0.12}
              name="Confidence interval"
              isAnimationActive={false}
            />
          </>
        )}
        <Line
          type="monotone"
          dataKey="value"
          name={label}
          stroke="hsl(var(--primary))"
          strokeWidth={2}
          dot={false}
        />
      </ComposedChart>
    </ResponsiveContainer>
  );
}
