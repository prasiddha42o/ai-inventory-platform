"use client";

import { useState } from "react";
import Link from "next/link";
import { AppShell } from "@/components/layout/AppShell";
import { Card, CardContent, CardHeader, CardTitle, CardDescription } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { api, ApiError } from "@/lib/api";
import type { PredictionResponse } from "@/lib/types";

// Matches OVERRIDE_AWARE_MODELS in backend/app/schemas/prediction.py -- Prophet
// and the LSTM don't condition on these overrides at predict time, so they're
// deliberately left out of this picker rather than accepted-and-silently-ignored.
const MODEL_OPTIONS = [
  { value: "xgboost", label: "XGBoost" },
  { value: "random_forest", label: "Random Forest" },
  { value: "linear_regression", label: "Linear Regression" },
];

const WEATHER_OPTIONS = ["clear", "cloudy", "rain", "snow", "storm"];

interface OverrideField<T> {
  enabled: boolean;
  value: T;
}

function field<T>(value: T): OverrideField<T> {
  return { enabled: false, value };
}

export default function PredictPage({ params }: { params: { id: string } }) {
  const [modelName, setModelName] = useState("xgboost");
  const [forecastDate, setForecastDate] = useState(() => {
    const d = new Date();
    d.setDate(d.getDate() + 7);
    return d.toISOString().slice(0, 10);
  });

  const [unitPrice, setUnitPrice] = useState(field(""));
  const [promoActive, setPromoActive] = useState(field(true));
  const [discountPct, setDiscountPct] = useState(field(""));
  const [isHoliday, setIsHoliday] = useState(field(true));
  const [weather, setWeather] = useState(field("clear"));
  const [temperature, setTemperature] = useState(field(""));

  const [result, setResult] = useState<PredictionResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    setError(null);
    setResult(null);
    setBusy(true);

    try {
      const payload: Record<string, unknown> = { model_name: modelName, forecast_date: forecastDate };
      if (unitPrice.enabled && unitPrice.value !== "") payload.unit_price = Number(unitPrice.value);
      if (promoActive.enabled) payload.promo_active = promoActive.value;
      if (discountPct.enabled && discountPct.value !== "") payload.discount_percentage = Number(discountPct.value);
      if (isHoliday.enabled) payload.is_holiday = isHoliday.value;
      if (weather.enabled) payload.weather_condition = weather.value;
      if (temperature.enabled && temperature.value !== "") payload.temperature_celsius = Number(temperature.value);

      const res = await api.post<PredictionResponse>(`/api/v1/predictions/${params.id}`, payload);
      setResult(res);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Prediction failed");
    } finally {
      setBusy(false);
    }
  }

  return (
    <AppShell>
      <div className="mb-6 flex items-center justify-between">
        <div>
          <h1 className="text-2xl font-bold">Predict</h1>
          <p className="text-sm text-muted-foreground">
            Real model inference for one date under conditions you choose — different from the What-If
            Simulator, which uses a fast elasticity approximation instead of the actual trained model.
          </p>
        </div>
        <Link href={`/products/${params.id}`}>
          <Button variant="outline">Back to product</Button>
        </Link>
      </div>

      <div className="grid gap-6 lg:grid-cols-2">
        <Card>
          <CardHeader>
            <CardTitle>Scenario</CardTitle>
            <CardDescription>Leave a field unchecked to use the last known value for it.</CardDescription>
          </CardHeader>
          <CardContent>
            <form onSubmit={handleSubmit} className="flex flex-col gap-5">
              <div className="grid grid-cols-2 gap-4">
                <div className="flex flex-col gap-1.5">
                  <Label>Model</Label>
                  <select
                    className="h-10 rounded-md border border-border bg-background px-3 text-sm"
                    value={modelName}
                    onChange={(e) => setModelName(e.target.value)}
                  >
                    {MODEL_OPTIONS.map((m) => (
                      <option key={m.value} value={m.value}>
                        {m.label}
                      </option>
                    ))}
                  </select>
                </div>
                <div className="flex flex-col gap-1.5">
                  <Label>Forecast date</Label>
                  <Input
                    type="date"
                    required
                    value={forecastDate}
                    onChange={(e) => setForecastDate(e.target.value)}
                  />
                </div>
              </div>

              <OverrideRow label="Unit price" enabled={unitPrice.enabled} onToggle={(v) => setUnitPrice({ ...unitPrice, enabled: v })}>
                <Input
                  type="number"
                  step="0.01"
                  disabled={!unitPrice.enabled}
                  value={unitPrice.value}
                  onChange={(e) => setUnitPrice({ ...unitPrice, value: e.target.value })}
                />
              </OverrideRow>

              <OverrideRow label="Promotion active" enabled={promoActive.enabled} onToggle={(v) => setPromoActive({ ...promoActive, enabled: v })}>
                <select
                  className="h-10 w-full rounded-md border border-border bg-background px-3 text-sm disabled:opacity-50"
                  disabled={!promoActive.enabled}
                  value={promoActive.value ? "true" : "false"}
                  onChange={(e) => setPromoActive({ ...promoActive, value: e.target.value === "true" })}
                >
                  <option value="true">Yes</option>
                  <option value="false">No</option>
                </select>
              </OverrideRow>

              <OverrideRow label="Discount %" enabled={discountPct.enabled} onToggle={(v) => setDiscountPct({ ...discountPct, enabled: v })}>
                <Input
                  type="number"
                  step="1"
                  disabled={!discountPct.enabled}
                  value={discountPct.value}
                  onChange={(e) => setDiscountPct({ ...discountPct, value: e.target.value })}
                />
              </OverrideRow>

              <OverrideRow label="Holiday" enabled={isHoliday.enabled} onToggle={(v) => setIsHoliday({ ...isHoliday, enabled: v })}>
                <select
                  className="h-10 w-full rounded-md border border-border bg-background px-3 text-sm disabled:opacity-50"
                  disabled={!isHoliday.enabled}
                  value={isHoliday.value ? "true" : "false"}
                  onChange={(e) => setIsHoliday({ ...isHoliday, value: e.target.value === "true" })}
                >
                  <option value="true">Yes</option>
                  <option value="false">No</option>
                </select>
              </OverrideRow>

              <OverrideRow label="Weather" enabled={weather.enabled} onToggle={(v) => setWeather({ ...weather, enabled: v })}>
                <select
                  className="h-10 w-full rounded-md border border-border bg-background px-3 text-sm disabled:opacity-50"
                  disabled={!weather.enabled}
                  value={weather.value}
                  onChange={(e) => setWeather({ ...weather, value: e.target.value })}
                >
                  {WEATHER_OPTIONS.map((w) => (
                    <option key={w} value={w}>
                      {w}
                    </option>
                  ))}
                </select>
              </OverrideRow>

              <OverrideRow label="Temperature (°C)" enabled={temperature.enabled} onToggle={(v) => setTemperature({ ...temperature, enabled: v })}>
                <Input
                  type="number"
                  step="0.1"
                  disabled={!temperature.enabled}
                  value={temperature.value}
                  onChange={(e) => setTemperature({ ...temperature, value: e.target.value })}
                />
              </OverrideRow>

              {error && <p className="text-sm text-critical">{error}</p>}
              <Button type="submit" disabled={busy}>
                {busy ? "Predicting…" : "Generate prediction"}
              </Button>
            </form>
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <CardTitle>Result</CardTitle>
          </CardHeader>
          <CardContent>
            {result ? (
              <div className="flex flex-col gap-4">
                <div>
                  <p className="text-sm text-muted-foreground">Predicted demand on {result.forecast_date}</p>
                  <p className="text-4xl font-bold">{result.predicted_quantity} units</p>
                  <p className="text-sm text-muted-foreground">via {result.model_used}</p>
                </div>
                <div>
                  <p className="mb-2 text-sm font-medium">Features the model actually used</p>
                  <div className="grid grid-cols-2 gap-x-4 gap-y-1 text-xs">
                    {Object.entries(result.features_used).map(([k, v]) => (
                      <div key={k} className="flex justify-between border-b border-border py-1">
                        <span className="text-muted-foreground">{k}</span>
                        <span>{typeof v === "boolean" ? (v ? "true" : "false") : v}</span>
                      </div>
                    ))}
                  </div>
                </div>
              </div>
            ) : (
              <p className="text-sm text-muted-foreground">Fill out the form and generate a prediction.</p>
            )}
          </CardContent>
        </Card>
      </div>
    </AppShell>
  );
}

function OverrideRow({
  label,
  enabled,
  onToggle,
  children,
}: {
  label: string;
  enabled: boolean;
  onToggle: (v: boolean) => void;
  children: React.ReactNode;
}) {
  return (
    <div className="flex items-center gap-3">
      <input
        type="checkbox"
        checked={enabled}
        onChange={(e) => onToggle(e.target.checked)}
        className="h-4 w-4 shrink-0"
      />
      <div className="flex-1">
        <Label className="mb-1 block text-xs text-muted-foreground">{label}</Label>
        {children}
      </div>
    </div>
  );
}
