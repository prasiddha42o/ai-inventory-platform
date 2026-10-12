"use client";

import Link from "next/link";
import { AppShell } from "@/components/layout/AppShell";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { UrgencyBadge } from "@/components/ui/badge";
import { ErrorMessage, Muted } from "@/components/ui/feedback";
import { useApi } from "@/lib/useApi";
import type { InventoryRecommendation, Product, UrgencyStatus } from "@/lib/types";

interface KpiTileProps {
  label: string;
  value: number | string;
  accent?: string;
}

function KpiTile({ label, value, accent }: KpiTileProps) {
  return (
    <Card>
      <CardContent className="pt-6">
        <p className="text-sm text-muted-foreground">{label}</p>
        <p className={`mt-1 text-3xl font-bold ${accent ?? ""}`}>{value}</p>
      </CardContent>
    </Card>
  );
}

const URGENCY_ORDER: UrgencyStatus[] = ["CRITICAL", "WARNING", "OVERSTOCKED", "OPTIMAL"];

export default function DashboardPage() {
  const products = useApi<Product[]>("/api/v1/products");
  const recs = useApi<InventoryRecommendation[]>("/api/v1/inventory/recommendations");
  const error = products.error ?? recs.error;

  const productById = new Map(products.data?.map((p) => [p.id, p]));
  const recommendations = [...(recs.data ?? [])].sort(
    (a, b) => URGENCY_ORDER.indexOf(a.urgency_status) - URGENCY_ORDER.indexOf(b.urgency_status),
  );
  const count = (status: UrgencyStatus) =>
    recs.data ? recommendations.filter((r) => r.urgency_status === status).length : "—";

  return (
    <AppShell>
      <h1 className="mb-6 text-2xl font-bold">Dashboard</h1>

      <div className="mb-8 grid grid-cols-2 gap-4 lg:grid-cols-5">
        <KpiTile label="Products tracked" value={products.data?.length ?? "—"} />
        <KpiTile label="Critical" value={count("CRITICAL")} accent="text-critical" />
        <KpiTile label="Warning" value={count("WARNING")} accent="text-warning" />
        <KpiTile label="Optimal" value={count("OPTIMAL")} accent="text-optimal" />
        <KpiTile label="Overstocked" value={count("OVERSTOCKED")} accent="text-overstocked" />
      </div>

      <Card>
        <CardHeader>
          <CardTitle>Reorder recommendations</CardTitle>
        </CardHeader>
        <CardContent>
          {error ? (
            <ErrorMessage
              message={error}
              onRetry={() => {
                products.reload();
                recs.reload();
              }}
            />
          ) : recs.loading ? (
            <Muted>Loading…</Muted>
          ) : recommendations.length === 0 ? (
            <p className="text-sm text-muted-foreground">
              No recommendations generated yet. Head to a product page to run a training job and generate one.
            </p>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full text-sm">
                <thead>
                  <tr className="border-b border-border text-left text-muted-foreground">
                    <th className="whitespace-nowrap pb-2 pr-4 font-medium">Product</th>
                    <th className="whitespace-nowrap pb-2 pr-4 font-medium">Current Stock</th>
                    <th className="whitespace-nowrap pb-2 pr-4 font-medium">Safety Stock</th>
                    <th className="whitespace-nowrap pb-2 pr-4 font-medium">Reorder Point</th>
                    <th className="whitespace-nowrap pb-2 pr-4 font-medium">Recommended Qty</th>
                    <th className="whitespace-nowrap pb-2 pr-4 font-medium">Status</th>
                  </tr>
                </thead>
                <tbody>
                  {recommendations.map((rec) => {
                    const product = productById.get(rec.product_id);
                    return (
                      <tr key={rec.id} className="border-b border-border last:border-0">
                        <td className="py-2.5 pr-4">
                          <Link href={`/products/${rec.product_id}`} className="font-medium hover:underline">
                            {product?.name ?? rec.product_id}
                          </Link>
                        </td>
                        <td className="py-2.5 pr-4 tabular-nums">{rec.current_stock}</td>
                        <td className="py-2.5 pr-4 tabular-nums">{rec.safety_stock}</td>
                        <td className="py-2.5 pr-4 tabular-nums">{rec.reorder_point}</td>
                        <td className="py-2.5 pr-4 tabular-nums">{rec.recommended_purchase_qty}</td>
                        <td className="py-2.5 pr-4">
                          <UrgencyBadge status={rec.urgency_status} />
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}
        </CardContent>
      </Card>
    </AppShell>
  );
}
