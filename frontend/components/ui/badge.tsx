import * as React from "react";
import { cn } from "@/lib/utils";
import type { UrgencyStatus } from "@/lib/types";

type Variant = "default" | "critical" | "warning" | "optimal" | "overstocked";

const variantClasses: Record<Variant, string> = {
  default: "bg-muted text-muted-foreground",
  critical: "bg-critical/15 text-critical",
  warning: "bg-warning/15 text-warning",
  optimal: "bg-optimal/15 text-optimal",
  overstocked: "bg-overstocked/15 text-overstocked",
};

export function Badge({
  className,
  variant = "default",
  ...props
}: React.HTMLAttributes<HTMLSpanElement> & { variant?: Variant }) {
  return (
    <span
      className={cn(
        "inline-flex items-center rounded-full px-2.5 py-0.5 text-xs font-semibold",
        variantClasses[variant],
        className,
      )}
      {...props}
    />
  );
}

const URGENCY_VARIANT: Record<UrgencyStatus, Variant> = {
  CRITICAL: "critical",
  WARNING: "warning",
  OPTIMAL: "optimal",
  OVERSTOCKED: "overstocked",
};

export function UrgencyBadge({ status }: { status: UrgencyStatus }) {
  return <Badge variant={URGENCY_VARIANT[status]}>{status}</Badge>;
}
