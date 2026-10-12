"use client";

import { Area, CartesianGrid, ComposedChart, Line, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";

export interface TrendPoint {
  date: string;
  value: number;
  // forecast confidence bounds; a point needs both to appear in the band
  lower?: number | null;
  upper?: number | null;
}

const format = (n: number) => n.toLocaleString(undefined, { maximumFractionDigits: 1 });
const formatDate = (iso: string) =>
  new Date(`${iso}T00:00:00`).toLocaleDateString(undefined, { month: "short", day: "numeric" });

export function DemandTrendChart({ data, label = "Quantity" }: { data: TrendPoint[]; label?: string }) {
  if (data.length === 0) {
    return <p className="py-12 text-center text-sm text-muted-foreground">No data yet</p>;
  }

  const chartData = data.map((d) => ({
    ...d,
    band: d.lower != null && d.upper != null ? [d.lower, d.upper] : null,
  }));
  const hasBand = chartData.some((d) => d.band);

  return (
    <ResponsiveContainer width="100%" height={280}>
      <ComposedChart data={chartData} margin={{ top: 8, right: 16, bottom: 0, left: -16 }}>
        <CartesianGrid strokeDasharray="3 3" stroke="hsl(var(--border))" />
        <XAxis
          dataKey="date"
          tickFormatter={formatDate}
          tick={{ fontSize: 12 }}
          tickLine={false}
          axisLine={false}
          minTickGap={24}
        />
        <YAxis tick={{ fontSize: 12 }} tickLine={false} axisLine={false} />
        <Tooltip
          labelFormatter={formatDate}
          formatter={(value) =>
            Array.isArray(value) ? value.map((v) => format(Number(v))).join(" – ") : format(Number(value))
          }
          contentStyle={{ borderRadius: 8, border: "1px solid hsl(var(--border))", fontSize: 12 }}
        />
        {hasBand && (
          <Area
            type="monotone"
            dataKey="band"
            stroke="none"
            fill="hsl(var(--primary))"
            fillOpacity={0.12}
            name="Likely range"
            isAnimationActive={false}
          />
        )}
        <Line
          type="monotone"
          dataKey="value"
          name={label}
          stroke="hsl(var(--primary))"
          strokeWidth={2}
          dot={false}
          isAnimationActive={false}
        />
      </ComposedChart>
    </ResponsiveContainer>
  );
}
