"use client";

import { Bar, BarChart, CartesianGrid, Cell, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import type { FeatureContribution } from "@/lib/types";

interface WaterfallBar {
  label: string;
  base: number; // invisible offset bar
  delta: number; // visible contribution bar
  isTotal?: boolean;
  positive: boolean;
}

/** Renders a SHAP-style waterfall: baseline -> each feature's signed contribution -> final prediction. */
export function ShapWaterfallChart({
  baseline,
  contributions,
  total,
}: {
  baseline: number;
  contributions: FeatureContribution[];
  total: number;
}) {
  const bars: WaterfallBar[] = [{ label: "Baseline", base: 0, delta: baseline, positive: true, isTotal: true }];

  let running = baseline;
  for (const c of contributions) {
    const start = c.contribution >= 0 ? running : running + c.contribution;
    bars.push({
      label: c.feature,
      base: Math.min(start, running),
      delta: Math.abs(c.contribution),
      positive: c.contribution >= 0,
    });
    running += c.contribution;
  }

  bars.push({ label: "Final Prediction", base: 0, delta: total, positive: true, isTotal: true });

  return (
    <ResponsiveContainer width="100%" height={Math.max(280, bars.length * 40)}>
      <BarChart data={bars} layout="vertical" margin={{ top: 8, right: 24, bottom: 8, left: 24 }}>
        <CartesianGrid strokeDasharray="3 3" className="stroke-border" horizontal={false} />
        <XAxis type="number" tick={{ fontSize: 12 }} />
        <YAxis type="category" dataKey="label" width={140} tick={{ fontSize: 12 }} />
        <Tooltip
          contentStyle={{ borderRadius: 8, border: "1px solid hsl(var(--border))", fontSize: 12 }}
          formatter={(_value, _name, item) => {
            const bar = item.payload as WaterfallBar;
            return [bar.isTotal ? bar.delta.toFixed(1) : `${bar.positive ? "+" : "-"}${bar.delta.toFixed(1)}`, ""];
          }}
        />
        {/* invisible spacer bar so contribution bars float at the right offset */}
        <Bar dataKey="base" stackId="waterfall" fill="transparent" />
        <Bar dataKey="delta" stackId="waterfall" radius={4}>
          {bars.map((bar, i) => (
            <Cell
              key={i}
              fill={
                bar.isTotal
                  ? "hsl(var(--primary))"
                  : bar.positive
                    ? "hsl(var(--optimal))"
                    : "hsl(var(--critical))"
              }
            />
          ))}
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  );
}
