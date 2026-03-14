"use client";

import { Suspense, useEffect, useState } from "react";
import { useRouter, useSearchParams } from "next/navigation";
import { AppShell } from "@/components/layout/AppShell";
import { Card, CardContent, CardHeader, CardTitle, CardDescription } from "@/components/ui/card";
import { Label } from "@/components/ui/label";
import { UrgencyBadge } from "@/components/ui/badge";
import { api, ApiError } from "@/lib/api";
import type { Product, ScenarioResult } from "@/lib/types";

function SimulationInner() {
  const searchParams = useSearchParams();
  const router = useRouter();
  const productId = searchParams.get("product");

  const [products, setProducts] = useState<Product[]>([]);
  const [priceChangePct, setPriceChangePct] = useState(0);
  const [leadTimeDelta, setLeadTimeDelta] = useState(0);
  const [promoActive, setPromoActive] = useState(false);
  const [result, setResult] = useState<ScenarioResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [latencyMs, setLatencyMs] = useState<number | null>(null);

  useEffect(() => {
    api.get<Product[]>("/api/v1/products").then((res) => {
      setProducts(res);
      if (!productId && res.length > 0) router.replace(`/simulation?product=${res[0].id}`);
    });
  }, [productId, router]);

  useEffect(() => {
    if (!productId) return;
    const started = performance.now();
    setError(null);
    api
      .post<ScenarioResult>(`/api/v1/simulation/${productId}`, {
        price_change_pct: priceChangePct,
        lead_time_delta_days: leadTimeDelta,
        promo_active: promoActive,
        service_level: 0.95,
      })
      .then((res) => {
        setResult(res);
        setLatencyMs(Math.round(performance.now() - started));
      })
      .catch((err) => setError(err instanceof ApiError ? err.message : "Simulation failed"));
    // debounced-free: NFR-PERF-01 targets <800ms, so we can afford to fire on every slider tick
  }, [productId, priceChangePct, leadTimeDelta, promoActive]);

  return (
    <AppShell>
      <div className="mb-6 flex items-center justify-between">
        <h1 className="text-2xl font-bold">What-If Simulator</h1>
        <select
          className="h-10 rounded-md border border-border bg-background px-3 text-sm"
          value={productId ?? ""}
          onChange={(e) => router.push(`/simulation?product=${e.target.value}`)}
        >
          {products.map((p) => (
            <option key={p.id} value={p.id}>
              {p.name}
            </option>
          ))}
        </select>
      </div>

      <div className="grid gap-6 lg:grid-cols-2">
        <Card>
          <CardHeader>
            <CardTitle>Scenario parameters</CardTitle>
            <CardDescription>Adjust and watch the recommendation update instantly</CardDescription>
          </CardHeader>
          <CardContent className="flex flex-col gap-6">
            <SliderField
              label={`Price change: ${priceChangePct > 0 ? "+" : ""}${priceChangePct}%`}
              min={-50}
              max={50}
              value={priceChangePct}
              onChange={setPriceChangePct}
            />
            <SliderField
              label={`Lead time delta: ${leadTimeDelta > 0 ? "+" : ""}${leadTimeDelta} days`}
              min={-14}
              max={30}
              value={leadTimeDelta}
              onChange={setLeadTimeDelta}
            />
            <div className="flex items-center gap-3">
              <input
                id="promo"
                type="checkbox"
                checked={promoActive}
                onChange={(e) => setPromoActive(e.target.checked)}
                className="h-4 w-4"
              />
              <Label htmlFor="promo">Promotion active</Label>
            </div>
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <CardTitle>Projected outcome</CardTitle>
            <CardDescription>
              {latencyMs !== null ? `Recomputed in ${latencyMs}ms (NFR-PERF-01 target: <800ms)` : "Adjust a slider"}
            </CardDescription>
          </CardHeader>
          <CardContent className="flex flex-col gap-3">
            {error && <p className="text-sm text-critical">{error}</p>}
            {result && (
              <>
                <div className="flex items-center justify-between">
                  <span className="text-sm text-muted-foreground">Status</span>
                  <UrgencyBadge status={result.urgency_status} />
                </div>
                <Row label="Baseline avg daily demand" value={result.baseline_avg_daily_demand} />
                <Row label="Adjusted avg daily demand" value={result.adjusted_avg_daily_demand} />
                <Row label="Adjusted lead time" value={`${result.adjusted_lead_time_days} days`} />
                <Row label="Safety stock" value={result.safety_stock} />
                <Row label="Reorder point" value={result.reorder_point} />
                <Row label="Recommended order qty" value={result.recommended_order_qty} />
                <Row label="Days of supply" value={result.days_of_supply ?? "—"} />
              </>
            )}
          </CardContent>
        </Card>
      </div>
    </AppShell>
  );
}

function SliderField({
  label,
  min,
  max,
  value,
  onChange,
}: {
  label: string;
  min: number;
  max: number;
  value: number;
  onChange: (v: number) => void;
}) {
  return (
    <div className="flex flex-col gap-2">
      <Label>{label}</Label>
      <input
        type="range"
        min={min}
        max={max}
        value={value}
        onChange={(e) => onChange(Number(e.target.value))}
        className="w-full accent-[hsl(var(--primary))]"
      />
    </div>
  );
}

function Row({ label, value }: { label: string; value: number | string }) {
  return (
    <div className="flex items-center justify-between text-sm">
      <span className="text-muted-foreground">{label}</span>
      <span className="font-medium">{value}</span>
    </div>
  );
}

export default function SimulationPage() {
  return (
    <Suspense fallback={null}>
      <SimulationInner />
    </Suspense>
  );
}
