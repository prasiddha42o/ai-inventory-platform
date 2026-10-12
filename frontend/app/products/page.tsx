"use client";

import { useState } from "react";
import Link from "next/link";
import { AppShell } from "@/components/layout/AppShell";
import { ProductForm } from "@/components/ProductForm";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { ErrorMessage, Muted } from "@/components/ui/feedback";
import { Input } from "@/components/ui/input";
import { api } from "@/lib/api";
import { useApi } from "@/lib/useApi";
import type { Product } from "@/lib/types";

export default function ProductsPage() {
  const { data: products, error, loading, reload } = useApi<Product[]>("/api/v1/products");
  const [showForm, setShowForm] = useState(false);
  const [search, setSearch] = useState("");

  const query = search.trim().toLowerCase();
  const visible = (products ?? []).filter((p) =>
    [p.sku, p.name, p.category].some((text) => text?.toLowerCase().includes(query)),
  );

  return (
    <AppShell>
      <div className="mb-6 flex items-center justify-between gap-4">
        <h1 className="text-2xl font-bold">Products</h1>
        <Button onClick={() => setShowForm((v) => !v)}>{showForm ? "Cancel" : "Add product"}</Button>
      </div>

      {showForm && (
        <Card className="mb-6">
          <CardHeader>
            <CardTitle>New product</CardTitle>
          </CardHeader>
          <CardContent>
            <ProductForm
              onSubmit={async (values) => {
                await api.post("/api/v1/products", values);
                setShowForm(false);
                reload();
              }}
            />
          </CardContent>
        </Card>
      )}

      <Card>
        <CardContent className="pt-6">
          {error && <ErrorMessage message={error} onRetry={reload} />}
          {loading && <Muted>Loading…</Muted>}
          {products?.length === 0 && <Muted>No products yet. Add your first one above.</Muted>}
          {products && products.length > 0 && (
            <>
              <Input
                type="search"
                aria-label="Search products"
                placeholder="Search by SKU, name or category"
                className="mb-4 max-w-sm"
                value={search}
                onChange={(e) => setSearch(e.target.value)}
              />
              {visible.length === 0 ? (
                <Muted>No products match “{search}”.</Muted>
              ) : (
                <div className="overflow-x-auto">
                  <table className="w-full text-sm">
                    <thead>
                      <tr className="border-b border-border text-left text-muted-foreground">
                        {["SKU", "Name", "Category", "Stock", "Lead time"].map((heading) => (
                          <th key={heading} className="whitespace-nowrap pb-2 pr-4 font-medium">
                            {heading}
                          </th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      {visible.map((p) => (
                        <tr key={p.id} className="border-b border-border last:border-0">
                          <td className="py-2.5 pr-4 font-mono text-xs">{p.sku}</td>
                          <td className="py-2.5 pr-4">
                            <Link href={`/products/${p.id}`} className="font-medium hover:underline">
                              {p.name}
                            </Link>
                          </td>
                          <td className="py-2.5 pr-4 text-muted-foreground">{p.category ?? "—"}</td>
                          <td className="whitespace-nowrap py-2.5 pr-4">
                            {p.current_stock} {p.unit}
                          </td>
                          <td className="py-2.5 pr-4">{p.lead_time_days}d</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </>
          )}
        </CardContent>
      </Card>
    </AppShell>
  );
}
