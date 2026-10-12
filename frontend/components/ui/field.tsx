"use client";

import { cloneElement, useId } from "react";
import { Label } from "@/components/ui/label";

/** Ties a label to its single form control. */
export function Field({ label, children }: { label: string; children: React.ReactElement<{ id?: string }> }) {
  const id = useId();
  return (
    <div className="flex flex-col gap-1.5">
      <Label htmlFor={id}>{label}</Label>
      {cloneElement(children, { id })}
    </div>
  );
}
