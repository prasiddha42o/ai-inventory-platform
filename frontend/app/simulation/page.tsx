"use client";

import { Suspense, useEffect, useId, useState } from "react";
import { AppShell } from "@/components/layout/AppShell";
import { Card, CardContent, CardHeader, CardTitle, CardDescription } from "@/components/ui/card";
import { Label } from "@/components/ui/label";
import { UrgencyBadge } from "@/components/ui/badge";
import { ProductPicker, useSelectedProduct } from "@/components/ProductPicker";
import { ErrorMessage, Muted, Row } from "@/components/ui/feedback";
import { api, errorMessage } from "@/lib/api";
import type { ScenarioResult } from "@/lib/types";

const DEBOUNCE_MS = 150;

function SimulationInner() {
  const { productId, products, select } = useSelectedProduct();
  const [priceChangePct, setPriceChangePct] = useState(0);
  const [leadTimeDelta, setLeadTimeDelta] = useState(0);
  const [promoActive, setPromoActive] = useState(false);
  const [outcome, setOutcome] = useState<{ productId: string; result: ScenarioResult; ms: number } | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!productId) return;
    const controller = new AbortController();
    const timer = setTimeout(() => {
      const started = performance.now();
      api
        .post<ScenarioResult>(
          `/api/v1/simulation/${productId}`,
          { price_change_pct: priceChangePct, lead_time_delta_days: leadTimeDelta, promo_active: promoActive },
          controller.signal,
        )
        .then((result) => {
          setOutcome({ productId, result, ms: Math.round(performance.now() - started) });
          setError(null);
        })
        .catch((err) => {
          if (controller.signal.aborted) return;
          setOutcome(null);
          setError(errorMessage(err, "Simulation failed"));
        });
    }, DEBOUNCE_MS);
    return () => {
      clearTimeout(timer);
      controller.abort();
    };
  }, [productId, priceChangePct, leadTimeDelta, promoActive]);

  // never show one product's numbers under another's name
  const result = outcome?.productId === productId ? outcome?.result : undefined;

  return (
    <AppShell>
      <div className="mb-6 flex flex-wrap items-center justify-between gap-4">
        <h1 className="text-2xl font-bold">What-If Simulator</h1>
        {products.data && products.data.length > 0 && (
          <ProductPicker products={products.data} value={productId} onChange={select} />
        )}
      </div>

      {products.error && <ErrorMessage message={products.error} onRetry={products.reload} />}
      {products.data?.length === 0 && <Muted>Add a product with sales history to simulate.</Muted>}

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
              {result && outcome ? `Recomputed in ${outcome.ms}ms` : "Adjust a slider"}
            </CardDescription>
          </CardHeader>
          <CardContent className="flex flex-col gap-3">
            {error && <ErrorMessage message={error} />}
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
  const id = useId();
  return (
    <div className="flex flex-col gap-2">
      <Label htmlFor={id}>{label}</Label>
      <input
        id={id}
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

export default function SimulationPage() {
  return (
    <Suspense fallback={null}>
      <SimulationInner />
    </Suspense>
  );
}
