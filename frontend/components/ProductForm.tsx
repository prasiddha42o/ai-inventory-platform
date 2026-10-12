"use client";

import { useState } from "react";
import { Button } from "@/components/ui/button";
import { ErrorMessage } from "@/components/ui/feedback";
import { Field } from "@/components/ui/field";
import { Input } from "@/components/ui/input";
import { errorMessage } from "@/lib/api";
import type { Product } from "@/lib/types";

const TEXT_FIELDS = [
  { name: "sku", label: "SKU", required: true, max: 64 },
  { name: "name", label: "Name", required: true, max: 255 },
  { name: "category", label: "Category", required: false, max: 100 },
  { name: "brand", label: "Brand", required: false, max: 100 },
  { name: "supplier", label: "Supplier", required: false, max: 100 },
  { name: "unit", label: "Unit", required: true, max: 32 },
] as const;

const NUMBER_FIELDS = [
  { name: "purchase_price", label: "Purchase price", step: "0.01" },
  { name: "selling_price", label: "Selling price", step: "0.01" },
  { name: "current_stock", label: "Current stock", step: "1" },
  { name: "min_stock", label: "Min stock", step: "1" },
  { name: "max_stock", label: "Max stock", step: "1" },
  { name: "lead_time_days", label: "Lead time (days)", step: "1" },
] as const;

const DEFAULTS: Record<string, string> = {
  unit: "units",
  current_stock: "0",
  min_stock: "10",
  max_stock: "500",
  lead_time_days: "7",
};

/** Creates a product, or edits one when `product` is given (its SKU is fixed). */
export function ProductForm({
  product,
  onSubmit,
  onCancel,
}: {
  product?: Product;
  onSubmit: (values: Record<string, string | number | null>) => Promise<void>;
  onCancel?: () => void;
}) {
  const [values, setValues] = useState<Record<string, string>>(() =>
    Object.fromEntries(
      [...TEXT_FIELDS, ...NUMBER_FIELDS].map(({ name }) => [
        name,
        product ? String(product[name] ?? "") : (DEFAULTS[name] ?? ""),
      ]),
    ),
  );
  const [error, setError] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);
  const set = (name: string, value: string) => setValues((prev) => ({ ...prev, [name]: value }));

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    setError(null);
    setSaving(true);
    try {
      await onSubmit({
        ...Object.fromEntries(
          TEXT_FIELDS.filter(({ name }) => !(product && name === "sku")).map(({ name }) => [
            name,
            values[name].trim() || null,
          ]),
        ),
        ...Object.fromEntries(NUMBER_FIELDS.map(({ name }) => [name, Number(values[name])])),
      });
    } catch (err) {
      setError(errorMessage(err, "Failed to save product"));
      setSaving(false);
    }
  }

  return (
    <form onSubmit={handleSubmit} className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
      {TEXT_FIELDS.map(({ name, label, required, max }) => (
        <Field key={name} label={label}>
          <Input
            required={required}
            maxLength={max}
            disabled={name === "sku" && product !== undefined}
            value={values[name]}
            onChange={(e) => set(name, e.target.value)}
          />
        </Field>
      ))}
      {NUMBER_FIELDS.map(({ name, label, step }) => (
        <Field key={name} label={label}>
          <Input
            required
            type="number"
            min={0}
            max={name === "lead_time_days" ? 365 : undefined}
            step={step}
            value={values[name]}
            onChange={(e) => set(name, e.target.value)}
          />
        </Field>
      ))}
      <div className="col-span-full flex flex-col gap-3">
        {error && <ErrorMessage message={error} />}
        <div className="flex gap-2">
          <Button type="submit" disabled={saving}>
            {saving ? "Saving…" : "Save product"}
          </Button>
          {onCancel && (
            <Button type="button" variant="outline" onClick={onCancel}>
              Cancel
            </Button>
          )}
        </div>
      </div>
    </form>
  );
}
