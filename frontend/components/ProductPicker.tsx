"use client";

import { useEffect } from "react";
import { usePathname, useRouter, useSearchParams } from "next/navigation";
import { Select } from "@/components/ui/select";
import { useApi } from "@/lib/useApi";
import type { Product } from "@/lib/types";

/** The product chosen through ?product=, defaulting to the first one. */
export function useSelectedProduct() {
  const router = useRouter();
  const pathname = usePathname();
  const productId = useSearchParams().get("product");
  const products = useApi<Product[]>("/api/v1/products");
  const firstId = products.data?.[0]?.id;

  useEffect(() => {
    if (!productId && firstId) router.replace(`${pathname}?product=${firstId}`);
  }, [productId, firstId, pathname, router]);

  return { productId, products, select: (id: string) => router.push(`${pathname}?product=${id}`) };
}

export function ProductPicker({
  products,
  value,
  onChange,
}: {
  products: Product[];
  value: string | null;
  onChange: (id: string) => void;
}) {
  return (
    <Select
      aria-label="Product"
      className="w-auto max-w-full"
      value={value ?? ""}
      onChange={(e) => onChange(e.target.value)}
    >
      {products.map((p) => (
        <option key={p.id} value={p.id}>
          {p.name}
        </option>
      ))}
    </Select>
  );
}
