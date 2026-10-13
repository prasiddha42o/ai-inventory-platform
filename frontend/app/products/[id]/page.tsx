"use client";

import { useEffect, useState } from "react";
import { useParams, useRouter } from "next/navigation";
import { AppShell } from "@/components/layout/AppShell";
import { ProductForm } from "@/components/ProductForm";
import { DemandTrendChart } from "@/components/charts/DemandTrendChart";
import { ModelLeaderboard } from "@/components/tables/ModelLeaderboard";
import { UrgencyBadge } from "@/components/ui/badge";
import { Button, LinkButton } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { ErrorMessage, Muted, Row } from "@/components/ui/feedback";
import { api, download, errorMessage } from "@/lib/api";
import { useApi } from "@/lib/useApi";
import type { InventoryRecommendation, Product, SalesRecord, TrainingJob } from "@/lib/types";

const MODEL_OPTIONS = ["linear_regression", "random_forest", "xgboost", "prophet", "pytorch_lstm"];
const EXPORTS = [
  { kind: "csv", label: "CSV", file: "forecast.csv" },
  { kind: "excel", label: "Excel", file: "report.xlsx" },
  { kind: "pdf", label: "PDF", file: "summary.pdf" },
];
const POLL_MS = 3000;
const isActive = (job: TrainingJob) => job.status === "PENDING" || job.status === "RUNNING";

export default function ProductDetailPage() {
  const params = useParams<{ id: string }>();
  const router = useRouter();
  const product = useApi<Product>(`/api/v1/products/${params.id}`);
  const sales = useApi<SalesRecord[]>(`/api/v1/sales/${params.id}`);
  const recommendations = useApi<InventoryRecommendation[]>("/api/v1/inventory/recommendations");
  const jobs = useApi<TrainingJob[]>("/api/v1/training/jobs");

  const [editing, setEditing] = useState(false);
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState<string | null>(null);

  const recommendation = recommendations.data?.find((r) => r.product_id === params.id) ?? null;
  const latestJob = jobs.data?.[0] ?? null; // newest first
  const training = latestJob !== null && isActive(latestJob);
  const summary = jobs.data?.find((j) => j.status === "COMPLETED" && j.metrics_summary?.[params.id])?.metrics_summary?.[
    params.id
  ];

  // Follows a job even if it was started before this page was opened. The
  // dependency on jobs.data schedules the next poll once this one is in.
  const { data: jobList, error: jobsError, reload: reloadJobs } = jobs;
  useEffect(() => {
    if (!training) return;
    const timer = setTimeout(reloadJobs, POLL_MS);
    return () => clearTimeout(timer);
  }, [training, jobList, jobsError, reloadJobs]);

  async function run(action: () => Promise<unknown>, failure: string) {
    setBusy(true);
    setMessage(null);
    try {
      await action();
    } catch (err) {
      setMessage(errorMessage(err, failure));
    } finally {
      setBusy(false);
    }
  }

  const startTraining = () =>
    run(async () => {
      await api.post("/api/v1/training/jobs", { selected_models: MODEL_OPTIONS, horizon: 7, min_train_size: 30 });
      reloadJobs();
    }, "Failed to start training");

  const generateRecommendation = () =>
    run(async () => {
      await api.post(`/api/v1/inventory/recommendations/${params.id}/generate`, {});
      recommendations.reload();
    }, "Failed to generate recommendation");

  const remove = () => {
    if (!window.confirm("Delete this product with all its sales history and forecasts? This can't be undone.")) return;
    run(async () => {
      await api.delete(`/api/v1/products/${params.id}`);
      router.replace("/products");
    }, "Failed to delete product");
  };

  if (!product.data) {
    return (
      <AppShell>
        {product.error ? <ErrorMessage message={product.error} onRetry={product.reload} /> : <Muted>Loading…</Muted>}
      </AppShell>
    );
  }
  const { data } = product;
  const skippedHere = latestJob?.status === "COMPLETED" && !latestJob.metrics_summary?.[params.id];

  return (
    <AppShell>
      <div className="mb-6 flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold">{data.name}</h1>
          <p className="text-sm text-muted-foreground">
            {data.sku} · Lead time {data.lead_time_days}d · {data.current_stock} {data.unit} in stock
          </p>
        </div>
        <div className="flex flex-wrap gap-2">
          <LinkButton variant="outline" href={`/products/${data.id}/upload`}>
            Upload CSV
          </LinkButton>
          <LinkButton variant="outline" href={`/products/${data.id}/predict`}>
            Predict
          </LinkButton>
          <LinkButton variant="outline" href={`/forecasts?product=${data.id}`}>
            View forecasts
          </LinkButton>
          <LinkButton variant="outline" href={`/simulation?product=${data.id}`}>
            What-if simulator
          </LinkButton>
          <Button variant="outline" onClick={() => setEditing((v) => !v)}>
            {editing ? "Close editor" : "Edit"}
          </Button>
          <Button variant="destructive" onClick={remove} disabled={busy}>
            Delete
          </Button>
        </div>
      </div>

      {editing && (
        <Card className="mb-6">
          <CardHeader>
            <CardTitle>Edit product</CardTitle>
          </CardHeader>
          <CardContent>
            <ProductForm
              product={data}
              onCancel={() => setEditing(false)}
              onSubmit={async (values) => {
                await api.patch(`/api/v1/products/${data.id}`, values);
                setEditing(false);
                product.reload();
              }}
            />
          </CardContent>
        </Card>
      )}

      <div className="grid gap-6 lg:grid-cols-3">
        <Card className="min-w-0 lg:col-span-2">
          <CardHeader>
            <CardTitle>Demand history</CardTitle>
            <CardDescription>Daily units sold</CardDescription>
          </CardHeader>
          <CardContent>
            {sales.error ? (
              <ErrorMessage message={sales.error} onRetry={sales.reload} />
            ) : sales.loading ? (
              <Muted>Loading…</Muted>
            ) : (
              <DemandTrendChart
                data={(sales.data ?? []).map((s) => ({ date: s.record_date, value: s.quantity_sold }))}
                label="Units sold"
              />
            )}
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <CardTitle>Reorder recommendation</CardTitle>
            {recommendation && (
              <CardDescription>
                From {new Date(recommendation.generated_at).toLocaleString()}, at {recommendation.current_stock}{" "}
                {data.unit} in stock
              </CardDescription>
            )}
          </CardHeader>
          <CardContent className="flex flex-col gap-3">
            {recommendations.error && (
              <ErrorMessage message={recommendations.error} onRetry={recommendations.reload} />
            )}
            {recommendation ? (
              <>
                <Row label="Status" value={<UrgencyBadge status={recommendation.urgency_status} />} />
                <Row label="Safety stock" value={recommendation.safety_stock} />
                <Row label="Reorder point" value={recommendation.reorder_point} />
                <Row label="Recommended qty" value={recommendation.recommended_purchase_qty} />
              </>
            ) : (
              !recommendations.loading && !recommendations.error && <Muted>No recommendation yet.</Muted>
            )}

            <div className="mt-2 flex flex-col gap-2">
              <Button onClick={startTraining} disabled={busy || training}>
                {training ? `Training… (${latestJob.status.toLowerCase()})` : "Run training job"}
              </Button>
              <p className="text-xs text-muted-foreground">Trains every product; can take several minutes.</p>
              <Button variant="outline" onClick={generateRecommendation} disabled={busy || training}>
                Generate recommendation
              </Button>
            </div>

            <div className="flex items-center gap-2 text-sm">
              <span className="text-muted-foreground">Export forecast</span>
              {EXPORTS.map(({ kind, label, file }) => (
                <Button
                  key={kind}
                  size="sm"
                  variant="outline"
                  disabled={busy}
                  onClick={() =>
                    run(() => download(`/api/v1/export/${data.id}/${kind}`, `${data.sku}_${file}`), "Export failed")
                  }
                >
                  {label}
                </Button>
              ))}
            </div>

            <div aria-live="polite" className="flex flex-col gap-2">
              {message && <ErrorMessage message={message} />}
              {jobs.error && <ErrorMessage message={jobs.error} onRetry={reloadJobs} />}
              {summary && !training && <p className="text-sm">Best model: {summary.best_model}</p>}
              {latestJob?.status === "FAILED" && (
                <p className="break-words text-sm text-critical">Last training failed: {latestJob.error_message}</p>
              )}
              {skippedHere && (
                <p className="break-words text-sm text-warning">
                  Not forecast in the last training. {latestJob.error_message}
                </p>
              )}
            </div>
          </CardContent>
        </Card>
      </div>

      {summary && (
        <Card className="mt-6">
          <CardHeader>
            <CardTitle>Model leaderboard</CardTitle>
            <CardDescription>
              Error predicting total demand over the forecast horizon, averaged over rolling backtests. The two
              baselines always run.
            </CardDescription>
          </CardHeader>
          <CardContent>
            <ModelLeaderboard rows={summary.leaderboard} bestModel={summary.best_model} />
          </CardContent>
        </Card>
      )}
    </AppShell>
  );
}
