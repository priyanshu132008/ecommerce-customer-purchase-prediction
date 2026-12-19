"use client";

import { ReactNode } from "react";

/** Soft highlight fill for Recharts hover cursors (replaces the default gray box). */
export const SOFT_CURSOR = "rgba(15, 23, 42, 0.04)";

function ChartTooltip({ children }: { children: ReactNode }) {
  return (
    <div className="rounded-lg bg-[#0F172A] px-3 py-2 text-xs text-slate-100 shadow-lg ring-1 ring-slate-600">
      <div className="[&_td]:tabular-nums [&_td]:border-0 [&_td]:px-0 [&_td]:py-0.5 [&_th]:hidden [&_table]:w-auto">
        {children}
      </div>
    </div>
  );
}

type GenericPayload = { name?: string | number; value?: number | string; dataKey?: string | number };

/** Recharts Tooltip factory: soft cursor + dark tabular-nums styled tooltip. */
export function styledTooltip(fmt: (payload: GenericPayload[], label: string) => ReactNode) {
  const StyledTooltipContent = (props: { active?: boolean; payload?: GenericPayload[]; label?: string }) => {
    const { active, payload, label } = props;
    if (!active || !payload?.length) return null;
    return <ChartTooltip>{fmt(payload, label ?? "")}</ChartTooltip>;
  };
  // Loosely typed: matches Recharts' content callback without importing TooltipProps.
  return StyledTooltipContent as unknown as (props: unknown) => ReactNode;
}
