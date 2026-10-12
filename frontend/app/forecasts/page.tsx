"use client";

import { Suspense } from "react";
import { AppShell } from "@/components/layout/AppShell";
import { Card, CardContent, CardHeader, CardTitle, CardDescription } from "@/components/ui/card";
import { DemandTrendChart, type TrendPoint } from "@/components/charts/DemandTrendChart";
import { ShapWaterfallChart } from "@/components/charts/ShapWaterfallChart";
import { ProductPicker, useSelectedProduct } from "@/components/ProductPicker";
import { ErrorMessage, Muted } from "@/components/ui/feedback";
import { useApi } from "@/lib/useApi";
import type { ForecastExplanation, ForecastResult } from "@/lib/types";

function ForecastsInner() {
  const { productId, products, select } = useSelectedProduct();
  const forecast = useApi<ForecastResult[]>(productId && `/api/v1/training/forecasts/${productId}`);
  const hasForecast = (forecast.data?.length ?? 0) > 0;
  const explained = useApi<ForecastExplanation>(hasForecast ? `/api/v1/explanations/${productId}` : null);
  const explanation = explained.data;

  const trend: TrendPoint[] = (forecast.data ?? []).map((f) => ({
    date: f.forecast_date,
    value: f.predicted_quantity,
    lower: f.confidence_lower,
    upper: f.confidence_upper,
  }));

  return (
    <AppShell>
      <div className="mb-6 flex flex-wrap items-center justify-between gap-4">
        <h1 className="text-2xl font-bold">Forecasts</h1>
        {products.data && products.data.length > 0 && (
          <ProductPicker products={products.data} value={productId} onChange={select} />
        )}
      </div>

      {products.error && <ErrorMessage message={products.error} onRetry={products.reload} />}
      {products.data?.length === 0 && <Muted>Add a product first, then train a forecast for it.</Muted>}

      <div className="grid gap-6 lg:grid-cols-2">
        <Card className="min-w-0">
          <CardHeader>
            <CardTitle>Predicted demand</CardTitle>
            <CardDescription>Forecast horizon from the most recent training job</CardDescription>
          </CardHeader>
          <CardContent>
            {forecast.error ? (
              <ErrorMessage message={forecast.error} onRetry={forecast.reload} />
            ) : forecast.loading ? (
              <Muted>Loading…</Muted>
            ) : (
              <DemandTrendChart data={trend} label="Predicted units" />
            )}
          </CardContent>
        </Card>

        <Card className="min-w-0">
          <CardHeader>
            <CardTitle>Why this forecast?</CardTitle>
            <CardDescription>
              {explanation ? `Drivers of the ${explanation.horizon_days}-day total — ${explanation.model_used}` : "What drives the forecast up or down"}
            </CardDescription>
          </CardHeader>
          <CardContent>
            {explanation ? (
              <ShapWaterfallChart
                baseline={explanation.baseline}
                contributions={explanation.contributions}
                total={explanation.predicted_total}
              />
            ) : (
              <Muted>
                {explained.error ??
                  (hasForecast || forecast.loading
                    ? "Loading…"
                    : "Run a training job on this product to see its forecast explanation.")}
              </Muted>
            )}
          </CardContent>
        </Card>
      </div>
    </AppShell>
  );
}

export default function ForecastsPage() {
  return (
    <Suspense fallback={null}>
      <ForecastsInner />
    </Suspense>
  );
}
