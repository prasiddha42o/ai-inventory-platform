"use client";

import { Bar, BarChart, Cell, LabelList, ResponsiveContainer, XAxis, YAxis } from "recharts";
import type { FeatureContribution } from "@/lib/types";

const MAX_FEATURES = 8;

/** The biggest drivers, with the long tail of small ones summed into one bar. */
function topContributions(all: FeatureContribution[]): FeatureContribution[] {
  const nonzero = all.filter((c) => c.contribution !== 0);
  if (nonzero.length <= MAX_FEATURES + 1) return nonzero;
  const rest = nonzero.slice(MAX_FEATURES);
  const contribution = rest.reduce((sum, c) => sum + c.contribution, 0);
  return [...nonzero.slice(0, MAX_FEATURES), { feature: `${rest.length} others`, value: 0, contribution }];
}

interface WaterfallBar {
  label: string;
  from: number;
  to: number;
  isTotal?: boolean;
}

const format = (n: number) => n.toLocaleString(undefined, { maximumFractionDigits: 1 });
const formatBar = (bar: WaterfallBar) =>
  bar.isTotal ? format(bar.to) : `${bar.to >= bar.from ? "+" : "−"}${format(Math.abs(bar.to - bar.from))}`;

/**
 * Waterfall: baseline -> each driver's signed contribution -> final prediction.
 *
 * The axis covers only the range the drivers move through. From zero, a
 * baseline of 170 reduces drivers of a few units to invisible slivers; every
 * bar carries its value, since the two totals' lengths aren't comparable.
 */
export function ShapWaterfallChart({
  baseline,
  contributions,
  total,
}: {
  baseline: number;
  contributions: FeatureContribution[];
  total: number;
}) {
  const bars: WaterfallBar[] = [{ label: "Baseline", from: 0, to: baseline, isTotal: true }];
  let running = baseline;
  for (const c of topContributions(contributions)) {
    bars.push({ label: c.feature.replaceAll("_", " "), from: running, to: running + c.contribution });
    running += c.contribution;
  }
  bars.push({ label: "Final prediction", from: 0, to: total, isTotal: true });

  const points = bars.flatMap((bar) => (bar.isTotal ? [bar.to] : [bar.from, bar.to]));
  const low = Math.min(...points);
  const high = Math.max(...points);
  const pad = (high - low || Math.abs(high) || 1) * 0.2;
  const floor = low - pad;
  const data = bars.map((bar) => {
    const start = bar.isTotal ? floor : Math.min(bar.from, bar.to);
    const end = bar.isTotal ? bar.to : Math.max(bar.from, bar.to);
    // measured from the floor, so the axis itself can start at 0
    return { ...bar, spacer: start - floor, length: end - start, text: formatBar(bar) };
  });

  return (
    <ResponsiveContainer width="100%" height={Math.max(280, bars.length * 40)}>
      <BarChart data={data} layout="vertical" margin={{ top: 8, right: 24, bottom: 8, left: 8 }}>
        <XAxis type="number" hide domain={[0, high + 2 * pad - floor]} />
        <YAxis type="category" dataKey="label" width={120} tick={{ fontSize: 12 }} tickLine={false} axisLine={false} />
        {/* invisible: floats each bar at its offset */}
        <Bar dataKey="spacer" stackId="waterfall" fill="transparent" isAnimationActive={false} />
        <Bar dataKey="length" stackId="waterfall" radius={3} minPointSize={2} isAnimationActive={false}>
          {data.map((bar) => (
            <Cell
              key={bar.label}
              fill={`hsl(var(--${bar.isTotal ? "primary" : bar.to >= bar.from ? "optimal" : "critical"}))`}
            />
          ))}
          <LabelList dataKey="text" position="right" fontSize={12} fill="hsl(var(--foreground))" />
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  );
}
