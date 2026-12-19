"use client";

import { TrendingUp, Users, Gauge, Target, ShoppingBag, Info } from "lucide-react";
import { artifacts, eda, metrics, featureLabel, pct } from "@/lib/data";
import { LucideIcon } from "lucide-react";

const topDriver = metrics.coefficients_odds_ratios[0];

const kpis: { icon: LucideIcon; label: string; value: string; sub: string }[] = [
  { icon: Users, label: "Total shoppers analyzed", value: eda.dataset_overview.rows.toLocaleString("en-IN"), sub: "Session records in the study" },
  { icon: TrendingUp, label: "Baseline conversion rate", value: pct(eda.dataset_overview.conversion_rate), sub: "Shoppers who bought without targeting" },
  { icon: Gauge, label: "Model discrimination", value: metrics.roc_curve.auc.toFixed(3) + " ROC-AUC", sub: "How well the model ranks buyers above non-buyers" },
  { icon: Target, label: "Buyer capture rate", value: pct(metrics.test_metrics_optimal_threshold.recall), sub: `At the ${metrics.optimal_threshold} retargeting cutoff — of buyers caught` },
  { icon: ShoppingBag, label: "Top conversion driver", value: `${featureLabel(topDriver.feature)}: ${topDriver.odds_ratio.toFixed(2)}x odds`, sub: "Strongest positive factor in the model" },
];

export default function KpiStrip() {
  return (
    <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-5">
      {kpis.map((k) => (
        <div key={k.label} className="kpi" title={k.sub}>
          <div className="flex items-center gap-2 text-xs font-medium text-ink-600">
            <k.icon size={16} className="text-brand-600" aria-hidden />
            {k.label}
            <Info size={12} className="ml-auto opacity-40" aria-hidden />
          </div>
          <div className="mt-2 text-xl font-semibold tabular-nums">{k.value}</div>
          <div className="mt-1 text-xs text-ink-600">{k.sub}</div>
        </div>
      ))}
    </div>
  );
}

export function modelBadge() {
  return `${artifacts.logistic_regression.best_C} ${artifacts.logistic_regression.best_class_weight}`;
}
