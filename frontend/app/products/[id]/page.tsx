"use client";

import { useEffect, useState } from "react";
import Link from "next/link";
import { AppShell } from "@/components/layout/AppShell";
import { Card, CardContent, CardHeader, CardTitle, CardDescription } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { UrgencyBadge } from "@/components/ui/badge";
import { DemandTrendChart, type TrendPoint } from "@/components/charts/DemandTrendChart";
import { ModelLeaderboard } from "@/components/tables/ModelLeaderboard";
import { api, ApiError } from "@/lib/api";
import type { InventoryRecommendation, Product, TrainingJob } from "@/lib/types";

const MODEL_OPTIONS = ["linear_regression", "random_forest", "xgboost", "prophet", "pytorch_lstm"];

interface SalesRecord {
  record_date: string;
  quantity_sold: number;
}

export default function ProductDetailPage({ params }: { params: { id: string } }) {
  const [product, setProduct] = useState<Product | null>(null);
  const [sales, setSales] = useState<SalesRecord[]>([]);
  const [recommendation, setRecommendation] = useState<InventoryRecommendation | null>(null);
  const [job, setJob] = useState<TrainingJob | null>(null);
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState<string | null>(null);

  function load() {
    api.get<Product>(`/api/v1/products/${params.id}`).then(setProduct);
    api.get<SalesRecord[]>(`/api/v1/sales/${params.id}`).then(setSales);
    api
      .get<InventoryRecommendation>(`/api/v1/inventory/recommendations/${params.id}`)
      .then(setRecommendation)
      .catch(() => setRecommendation(null));
  }

  useEffect(load, [params.id]);

  async function startTraining() {
    setBusy(true);
    setMessage(null);
    try {
      const created = await api.post<TrainingJob>("/api/v1/training/jobs", {
        selected_models: MODEL_OPTIONS,
        horizon: 7,
        min_train_size: 30,
      });
      setJob(created);
      pollJob(created.id);
    } catch (err) {
      setMessage(err instanceof ApiError ? err.message : "Failed to start training");
      setBusy(false);
    }
  }

  function pollJob(jobId: string) {
    const interval = setInterval(async () => {
      const updated = await api.get<TrainingJob>(`/api/v1/training/jobs/${jobId}`);
      setJob(updated);
      if (updated.status === "COMPLETED" || updated.status === "FAILED") {
        clearInterval(interval);
        setBusy(false);
      }
    }, 2000);
  }

  async function generateRecommendation() {
    setBusy(true);
    setMessage(null);
    try {
      const rec = await api.post<InventoryRecommendation>(
        `/api/v1/inventory/recommendations/${params.id}/generate`,
        { service_level: 0.95, on_order: 0 },
      );
      setRecommendation(rec);
    } catch (err) {
      setMessage(err instanceof ApiError ? err.message : "Failed to generate recommendation");
    } finally {
      setBusy(false);
    }
  }

  const trend: TrendPoint[] = sales
    .slice()
    .sort((a, b) => a.record_date.localeCompare(b.record_date))
    .map((s) => ({ date: s.record_date, value: s.quantity_sold }));

  return (
    <AppShell>
      {product ? (
        <>
          <div className="mb-6 flex items-center justify-between">
            <div>
              <h1 className="text-2xl font-bold">{product.name}</h1>
              <p className="text-sm text-muted-foreground">
                {product.sku} · Lead time {product.lead_time_days}d · {product.current_stock} {product.unit} in
                stock
              </p>
            </div>
            <div className="flex gap-2">
              <Link href={`/products/${product.id}/upload`}>
                <Button variant="outline">Upload CSV</Button>
              </Link>
              <Link href={`/products/${product.id}/predict`}>
                <Button variant="outline">Predict</Button>
              </Link>
              <Link href={`/forecasts?product=${product.id}`}>
                <Button variant="outline">View forecasts</Button>
              </Link>
              <Link href={`/simulation?product=${product.id}`}>
                <Button variant="outline">What-if simulator</Button>
              </Link>
            </div>
          </div>

          <div className="grid gap-6 lg:grid-cols-3">
            <Card className="lg:col-span-2">
              <CardHeader>
                <CardTitle>Demand history</CardTitle>
                <CardDescription>Daily units sold</CardDescription>
              </CardHeader>
              <CardContent>
                <DemandTrendChart data={trend} label="Units sold" />
              </CardContent>
            </Card>

            <Card>
              <CardHeader>
                <CardTitle>Reorder recommendation</CardTitle>
              </CardHeader>
              <CardContent className="flex flex-col gap-3">
                {recommendation ? (
                  <>
                    <div className="flex items-center justify-between">
                      <span className="text-sm text-muted-foreground">Status</span>
                      <UrgencyBadge status={recommendation.urgency_status} />
                    </div>
                    <Row label="Safety stock" value={recommendation.safety_stock} />
                    <Row label="Reorder point" value={recommendation.reorder_point} />
                    <Row label="Recommended qty" value={recommendation.recommended_purchase_qty} />
                  </>
                ) : (
                  <p className="text-sm text-muted-foreground">No recommendation yet.</p>
                )}

                <div className="mt-2 flex flex-col gap-2">
                  <Button onClick={startTraining} disabled={busy}>
                    {job && (job.status === "PENDING" || job.status === "RUNNING")
                      ? `Training… (${job.status})`
                      : "Run training job"}
                  </Button>
                  <Button variant="outline" onClick={generateRecommendation} disabled={busy}>
                    Generate recommendation
                  </Button>
                </div>
                {message && <p className="text-sm text-critical">{message}</p>}
                {job?.status === "COMPLETED" && (
                  <p className="text-sm text-optimal">Best model: {job.best_model_name}</p>
                )}
                {job?.status === "FAILED" && <p className="text-sm text-critical">{job.error_message}</p>}
              </CardContent>
            </Card>
          </div>

          {job?.status === "COMPLETED" && job.metrics_summary?.[product.id] && (
            <Card className="mt-6">
              <CardHeader>
                <CardTitle>Model leaderboard</CardTitle>
                <CardDescription>
                  Rolling-CV mean metrics per candidate model, including the always-on seasonal_naive/
                  moving_average baselines. sigma_d source for the current recommendation:{" "}
                  {job.metrics_summary[product.id].residual_std !== null ? "model residual" : "historical fallback"}.
                </CardDescription>
              </CardHeader>
              <CardContent>
                <ModelLeaderboard
                  rows={job.metrics_summary[product.id].leaderboard}
                  bestModel={job.metrics_summary[product.id].best_model}
                />
              </CardContent>
            </Card>
          )}
        </>
      ) : (
        <p className="text-sm text-muted-foreground">Loading…</p>
      )}
    </AppShell>
  );
}

function Row({ label, value }: { label: string; value: number }) {
  return (
    <div className="flex items-center justify-between text-sm">
      <span className="text-muted-foreground">{label}</span>
      <span className="font-medium">{value}</span>
    </div>
  );
}
