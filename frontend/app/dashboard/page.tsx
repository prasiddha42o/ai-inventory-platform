"use client";

import { useEffect, useState } from "react";
import Link from "next/link";
import { AppShell } from "@/components/layout/AppShell";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { UrgencyBadge } from "@/components/ui/badge";
import { api } from "@/lib/api";
import type { InventoryRecommendation, Product } from "@/lib/types";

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

export default function DashboardPage() {
  const [products, setProducts] = useState<Product[]>([]);
  const [recommendations, setRecommendations] = useState<InventoryRecommendation[]>([]);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    Promise.all([
      api.get<Product[]>("/api/v1/products"),
      api.get<InventoryRecommendation[]>("/api/v1/inventory/recommendations"),
    ])
      .then(([productsRes, recsRes]) => {
        setProducts(productsRes);
        setRecommendations(recsRes);
      })
      .finally(() => setLoading(false));
  }, []);

  const productById = new Map(products.map((p) => [p.id, p]));
  const counts = { CRITICAL: 0, WARNING: 0, OPTIMAL: 0, OVERSTOCKED: 0 };
  for (const rec of recommendations) counts[rec.urgency_status] += 1;

  return (
    <AppShell>
      <h1 className="mb-6 text-2xl font-bold">Dashboard</h1>

      <div className="mb-8 grid grid-cols-2 gap-4 lg:grid-cols-5">
        <KpiTile label="Products tracked" value={products.length} />
        <KpiTile label="Critical" value={counts.CRITICAL} accent="text-critical" />
        <KpiTile label="Warning" value={counts.WARNING} accent="text-warning" />
        <KpiTile label="Optimal" value={counts.OPTIMAL} accent="text-optimal" />
        <KpiTile label="Overstocked" value={counts.OVERSTOCKED} accent="text-overstocked" />
      </div>

      <Card>
        <CardHeader>
          <CardTitle>Reorder recommendations</CardTitle>
        </CardHeader>
        <CardContent>
          {loading ? (
            <p className="text-sm text-muted-foreground">Loading…</p>
          ) : recommendations.length === 0 ? (
            <p className="text-sm text-muted-foreground">
              No recommendations generated yet. Head to a product page to run a training job and generate one.
            </p>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full text-sm">
                <thead>
                  <tr className="border-b border-border text-left text-muted-foreground">
                    <th className="pb-2 font-medium">Product</th>
                    <th className="pb-2 font-medium">Current Stock</th>
                    <th className="pb-2 font-medium">Safety Stock</th>
                    <th className="pb-2 font-medium">Reorder Point</th>
                    <th className="pb-2 font-medium">Recommended Qty</th>
                    <th className="pb-2 font-medium">Status</th>
                  </tr>
                </thead>
                <tbody>
                  {recommendations.map((rec) => {
                    const product = productById.get(rec.product_id);
                    return (
                      <tr key={rec.id} className="border-b border-border last:border-0">
                        <td className="py-2.5">
                          <Link href={`/products/${rec.product_id}`} className="font-medium hover:underline">
                            {product?.name ?? rec.product_id}
                          </Link>
                        </td>
                        <td className="py-2.5">{rec.current_stock}</td>
                        <td className="py-2.5">{rec.safety_stock}</td>
                        <td className="py-2.5">{rec.reorder_point}</td>
                        <td className="py-2.5">{rec.recommended_purchase_qty}</td>
                        <td className="py-2.5">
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
