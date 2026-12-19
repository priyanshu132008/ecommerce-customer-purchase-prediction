"use client";

import { TrendingUp, Users, Gauge, Target, ShoppingBag, Info } from "lucide-react";
import { eda, metrics, featureLabel, pct } from "@/lib/data";
import { LucideIcon } from "lucide-react";

const topDriver = metrics.coefficients_odds_ratios[0];

const kpis: { icon: LucideIcon; label: string; value: string; sub: string }[] = [
  { icon: Users, label: "Total shoppers analyzed", value: eda.dataset_overview.rows.toLocaleString("en-IN"), sub: "Session records in the study" },
  { icon: TrendingUp, label: "Baseline conversion rate", value: pct(eda.dataset_overview.conversion_rate), sub: "Shoppers who bought without targeting" },
  { icon: Gauge, label: "Model discrimination", value: metrics.roc_curve.auc.toFixed(3) + " ROC-AUC", sub: "How well the model ranks buyers above non-buyers" },
  { icon: Target, label: "Buyer capture rate", value: pct(metrics.test_metrics_optimal_threshold.recall), sub: `At the ${metrics.optimal_threshold} retargeting cutoff — of buyers caught` },
  { icon: ShoppingBag, label: "Top conversion driver", value: `${featureLabel(topDriver.feature).replace("(vs baseline)", "")}: ${topDriver.odds_ratio.toFixed(2)}x odds`, sub: "Strongest positive factor in the model" },
];

export default function KpiStrip() {
  return (
    <div className="grid grid-cols-1 gap-3 p-4 sm:grid-cols-2 lg:grid-cols-5" style={{
      background: "linear-gradient(135deg, #0F172A 0%, #1E293B 100%)",
    }}>
      {kpis.map((k) => (
        <div key={k.label} className="kpi-dark" title={k.sub}>
          <div className="flex items-center gap-2 text-xs font-medium text-slate-400">
            <k.icon size={16} className="text-emerald-400" aria-hidden />
            <span className="flex-1 truncate">{k.label}</span>
            <Info size={12} className="opacity-40" aria-hidden />
          </div>
          <div className="mt-2 text-xl font-bold tabular-nums">{k.value}</div>
          <div className="mt-1 text-[11px] leading-tight text-slate-500">{k.sub}</div>
        </div>
      ))}
    </div>
  );
}
