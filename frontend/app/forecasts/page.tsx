"use client";

import { Suspense, useEffect, useState } from "react";
import { useSearchParams, useRouter } from "next/navigation";
import { AppShell } from "@/components/layout/AppShell";
import { Card, CardContent, CardHeader, CardTitle, CardDescription } from "@/components/ui/card";
import { DemandTrendChart, type TrendPoint } from "@/components/charts/DemandTrendChart";
import { ShapWaterfallChart } from "@/components/charts/ShapWaterfallChart";
import { api, ApiError } from "@/lib/api";
import type { ForecastExplanation, ForecastResult, Product } from "@/lib/types";

function ForecastsInner() {
  const searchParams = useSearchParams();
  const router = useRouter();
  const productId = searchParams.get("product");

  const [products, setProducts] = useState<Product[]>([]);
  const [forecasts, setForecasts] = useState<ForecastResult[]>([]);
  const [explanation, setExplanation] = useState<ForecastExplanation | null>(null);
  const [explanationError, setExplanationError] = useState<string | null>(null);

  useEffect(() => {
    api.get<Product[]>("/api/v1/products").then((res) => {
      setProducts(res);
      if (!productId && res.length > 0) {
        router.replace(`/forecasts?product=${res[0].id}`);
      }
    });
  }, [productId, router]);

  useEffect(() => {
    if (!productId) return;

    api.get<ForecastResult[]>(`/api/v1/training/forecasts/${productId}`).then(setForecasts);

    setExplanation(null);
    setExplanationError(null);
    api
      .get<ForecastExplanation>(`/api/v1/explanations/${productId}`)
      .then(setExplanation)
      .catch((err) => setExplanationError(err instanceof ApiError ? err.message : "No explanation available"));
  }, [productId]);

  const trend: TrendPoint[] = forecasts.map((f) => ({
    date: f.forecast_date,
    value: f.predicted_quantity,
    lower: f.confidence_lower,
    upper: f.confidence_upper,
  }));

  return (
    <AppShell>
      <div className="mb-6 flex items-center justify-between">
        <h1 className="text-2xl font-bold">Forecasts</h1>
        <select
          className="h-10 rounded-md border border-border bg-background px-3 text-sm"
          value={productId ?? ""}
          onChange={(e) => router.push(`/forecasts?product=${e.target.value}`)}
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
            <CardTitle>Predicted demand</CardTitle>
            <CardDescription>Forecast horizon from the most recent training job</CardDescription>
          </CardHeader>
          <CardContent>
            <DemandTrendChart data={trend} label="Predicted units" />
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <CardTitle>Why this forecast?</CardTitle>
            <CardDescription>
              {explanation ? `Drivers of the ${explanation.horizon_days}-day total — ${explanation.model_used}` : "Explainable AI (SHAP)"}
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
              <p className="text-sm text-muted-foreground">
                {explanationError ?? "Run a training job on this product to see its forecast explanation."}
              </p>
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
