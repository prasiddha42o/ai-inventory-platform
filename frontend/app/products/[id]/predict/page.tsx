"use client";

import { cloneElement, useId, useState } from "react";
import { useParams } from "next/navigation";
import { AppShell } from "@/components/layout/AppShell";
import { Card, CardContent, CardHeader, CardTitle, CardDescription } from "@/components/ui/card";
import { Button, LinkButton } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { ErrorMessage, Muted } from "@/components/ui/feedback";
import { Field } from "@/components/ui/field";
import { Select } from "@/components/ui/select";
import { Label } from "@/components/ui/label";
import { api, errorMessage } from "@/lib/api";
import { useApi } from "@/lib/useApi";
import type { PredictionResponse, SalesRecord } from "@/lib/types";

// Matches OVERRIDE_AWARE_MODELS in backend/app/schemas/prediction.py -- Prophet
// and the LSTM don't condition on these overrides at predict time, so they're
// deliberately left out of this picker rather than accepted-and-silently-ignored.
const MODEL_OPTIONS = [
  { value: "xgboost", label: "XGBoost" },
  { value: "random_forest", label: "Random Forest" },
  { value: "linear_regression", label: "Linear Regression" },
];

const WEATHER_OPTIONS = ["clear", "cloudy", "rain", "snow", "storm"];

const MAX_DAYS_AHEAD = 90;

function addDays(iso: string, days: number): string {
  const d = new Date(`${iso}T00:00:00Z`);
  d.setUTCDate(d.getUTCDate() + days);
  return d.toISOString().slice(0, 10);
}

interface OverrideField<T> {
  enabled: boolean;
  value: T;
}

function field<T>(value: T): OverrideField<T> {
  return { enabled: false, value };
}

export default function PredictPage() {
  const params = useParams<{ id: string }>();
  const [modelName, setModelName] = useState("xgboost");
  // Predictions reach at most 90 days past the last sale, which may be a while
  // ago, so the default is a week after that rather than after today.
  const sales = useApi<SalesRecord[]>(`/api/v1/sales/${params.id}`);
  const lastSale = sales.data?.at(-1)?.record_date;
  const [chosenDate, setChosenDate] = useState<string | null>(null);
  const forecastDate = chosenDate ?? (lastSale ? addDays(lastSale, 7) : "");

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
      setError(errorMessage(err, "Prediction failed"));
    } finally {
      setBusy(false);
    }
  }

  return (
    <AppShell>
      <div className="mb-6 flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold">Predict</h1>
          <p className="text-sm text-muted-foreground">
            Real model inference for one date under conditions you choose — different from the What-If
            Simulator, which uses a fast elasticity approximation instead of the actual trained model.
          </p>
        </div>
        <LinkButton variant="outline" href={`/products/${params.id}`}>
          Back to product
        </LinkButton>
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
                <Field label="Model">
                  <Select
                    value={modelName}
                    onChange={(e) => setModelName(e.target.value)}
                  >
                    {MODEL_OPTIONS.map((m) => (
                      <option key={m.value} value={m.value}>
                        {m.label}
                      </option>
                    ))}
                  </Select>
                </Field>
                <Field label="Forecast date">
                  <Input
                    type="date"
                    required
                    value={forecastDate}
                    min={lastSale && addDays(lastSale, 1)}
                    max={lastSale && addDays(lastSale, MAX_DAYS_AHEAD)}
                    onChange={(e) => setChosenDate(e.target.value)}
                  />
                </Field>
              </div>

              <OverrideRow label="Unit price" enabled={unitPrice.enabled} onToggle={(v) => setUnitPrice({ ...unitPrice, enabled: v })}>
                <Input
                  type="number"
                  min={0}
                  step="0.01"
                  disabled={!unitPrice.enabled}
                  value={unitPrice.value}
                  onChange={(e) => setUnitPrice({ ...unitPrice, value: e.target.value })}
                />
              </OverrideRow>

              <OverrideRow label="Promotion active" enabled={promoActive.enabled} onToggle={(v) => setPromoActive({ ...promoActive, enabled: v })}>
                <Select
                  disabled={!promoActive.enabled}
                  value={promoActive.value ? "true" : "false"}
                  onChange={(e) => setPromoActive({ ...promoActive, value: e.target.value === "true" })}
                >
                  <option value="true">Yes</option>
                  <option value="false">No</option>
                </Select>
              </OverrideRow>

              <OverrideRow label="Discount %" enabled={discountPct.enabled} onToggle={(v) => setDiscountPct({ ...discountPct, enabled: v })}>
                <Input
                  type="number"
                  min={0}
                  max={100}
                  step="any"
                  disabled={!discountPct.enabled}
                  value={discountPct.value}
                  onChange={(e) => setDiscountPct({ ...discountPct, value: e.target.value })}
                />
              </OverrideRow>

              <OverrideRow label="Holiday" enabled={isHoliday.enabled} onToggle={(v) => setIsHoliday({ ...isHoliday, enabled: v })}>
                <Select
                  disabled={!isHoliday.enabled}
                  value={isHoliday.value ? "true" : "false"}
                  onChange={(e) => setIsHoliday({ ...isHoliday, value: e.target.value === "true" })}
                >
                  <option value="true">Yes</option>
                  <option value="false">No</option>
                </Select>
              </OverrideRow>

              <OverrideRow label="Weather" enabled={weather.enabled} onToggle={(v) => setWeather({ ...weather, enabled: v })}>
                <Select
                  disabled={!weather.enabled}
                  value={weather.value}
                  onChange={(e) => setWeather({ ...weather, value: e.target.value })}
                >
                  {WEATHER_OPTIONS.map((w) => (
                    <option key={w} value={w}>
                      {w}
                    </option>
                  ))}
                </Select>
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

              {sales.error && <ErrorMessage message={sales.error} onRetry={sales.reload} />}
              {sales.data?.length === 0 && <Muted>Upload sales history first.</Muted>}
              {error && <ErrorMessage message={error} />}
              <Button type="submit" disabled={busy || !lastSale}>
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
                        <span>{typeof v === "boolean" ? (v ? "true" : "false") : Number(v.toFixed(2))}</span>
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
  children: React.ReactElement<{ id?: string }>;
}) {
  const id = useId();
  return (
    <div className="flex items-center gap-3">
      <input
        type="checkbox"
        aria-label={`Set ${label.toLowerCase()}`}
        checked={enabled}
        onChange={(e) => onToggle(e.target.checked)}
        className="h-4 w-4 shrink-0"
      />
      <div className="flex-1">
        <Label htmlFor={id} className="mb-1 block text-xs text-muted-foreground">
          {label}
        </Label>
        {cloneElement(children, { id })}
      </div>
    </div>
  );
}
