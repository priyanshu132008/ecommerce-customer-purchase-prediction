"use client";

import { useMemo, useState } from "react";
import {
  Bar, BarChart, CartesianGrid, Cell, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis,
} from "recharts";
import { featureLabel, metrics } from "@/lib/data";

const axis = { tickLine: false, axisLine: false, fontSize: 12 } as const;
const tooltipStyle = { fontSize: 12, borderRadius: 8, border: "1px solid #d4d4d4" };

const roc = metrics.roc_curve.fpr.map((fpr, i) => ({ fpr: +fpr.toFixed(3), tpr: metrics.roc_curve.tpr[i] }));

const odds = [...metrics.coefficients_odds_ratios]
  .sort((a, b) => Math.abs(b.odds_ratio - 1) - Math.abs(a.odds_ratio - 1))
  .slice(0, 10)
  .map((r) => ({ name: featureLabel(r.feature), ratio: r.odds_ratio, positive: r.odds_ratio >= 1 }))
  .filter((r) => Math.abs(r.ratio - 1) > 0.01)
  .sort((a, b) => b.ratio - a.ratio);

export default function ModelExplorer() {
  const [threshold, setThreshold] = useState(metrics.optimal_threshold);
  const row =
    metrics.threshold_sensitivity.find((r) => Math.abs(r.threshold - threshold) < 0.011) ??
    metrics.threshold_sensitivity[6];

  const cm = useMemo(
    () => [
      { key: "Correct buy signal (TP)", value: row.TP, cls: "bg-brand-500 text-white" },
      { key: "Missed buyers (FN)", value: row.FN, cls: "bg-accent-500 text-white" },
      { key: "Wasted retargeting (FP)", value: row.FP, cls: "bg-accent-500/80 text-white" },
      { key: "Correct pass (TN)", value: row.TN, cls: "bg-ink-100 text-ink-900" },
    ],
    [row]
  );

  return (
    <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
      <div className="lg:col-span-2">
        <div className="flex flex-wrap items-center gap-3">
          <h3 className="text-sm font-medium text-ink-600">Marketing cutoff</h3>
          <button
            onClick={() => setThreshold(0.5)}
            className={`rounded-full px-3 py-1 text-xs font-medium ring-1 ${threshold === 0.5 ? "bg-brand-500 text-white ring-brand-500" : "bg-white text-ink-600 ring-ink-300 hover:bg-brand-50"}`}
          >
            Balanced 0.50
          </button>
          <button
            onClick={() => setThreshold(metrics.optimal_threshold)}
            className={`rounded-full px-3 py-1 text-xs font-medium ring-1 ${Math.abs(threshold - metrics.optimal_threshold) < 0.001 ? "bg-brand-500 text-white ring-brand-500" : "bg-white text-ink-600 ring-ink-300 hover:bg-brand-50"}`}
          >
            Retargeting optimal {metrics.optimal_threshold}
          </button>
          <input
            type="range"
            min={metrics.threshold_sensitivity[0].threshold}
            max={metrics.threshold_sensitivity.at(-1)!.threshold}
            step={0.05}
            value={threshold}
            onChange={(e) => setThreshold(+e.target.value)}
            className="ml-auto h-1.5 w-56 accent-brand-500"
            aria-label="Choose the marketing cutoff"
          />
          <span className="w-10 text-sm font-semibold tabular-nums">{threshold.toFixed(2)}</span>
        </div>
        <p className="mt-1 text-xs text-ink-600">
          Cutoff = a shopper is flagged for retargeting when their predicted purchase chance is at or above this level.
        </p>
      </div>

      {/* Confusion matrix 2x2 */}
      <div>
        <h3 className="text-sm font-medium text-ink-600">Who gets flagged at this cutoff (test set)</h3>
        <div className="mt-2 grid grid-cols-2 overflow-hidden rounded-lg ring-1 ring-ink-300">
          {cm.map((c) => (
            <div key={c.key} className={`${c.cls} flex flex-col items-center justify-center gap-1 border border-ink-300/40 p-4`}>
              <span className="text-2xl font-semibold tabular-nums">{c.value.toLocaleString("en-IN")}</span>
              <span className="text-center text-[11px] leading-tight">{c.key}</span>
            </div>
          ))}
        </div>
        <div className="mt-3 grid grid-cols-4 gap-2 text-center">
          {[
            ["Accuracy", row.accuracy],
            ["Precision", row.precision],
            ["Recall", row.recall],
            ["F1", row.f1],
          ].map(([k, v]) => (
            <div key={k as string} className="rounded-lg bg-ink-100 py-2">
              <div className="text-xs text-ink-600">{k as string}</div>
              <div className="font-semibold tabular-nums">{(v as number).toFixed(3)}</div>
            </div>
          ))}
        </div>
      </div>

      <div>
        <h3 className="text-sm font-medium text-ink-600">Model discrimination (ROC, test set)</h3>
        <ResponsiveContainer width="100%" height={240}>
          <LineChart data={roc} margin={{ top: 8, left: -12 }}>
            <CartesianGrid stroke="#efefef" />
            <XAxis dataKey="fpr" {...axis} /><YAxis {...axis} />
            <Tooltip contentStyle={tooltipStyle} formatter={(v: number) => v.toFixed(3)} />
            <Line dataKey="tpr" stroke="#257de0" strokeWidth={2} dot={false} name={`ROC (AUC ${metrics.roc_curve.auc.toFixed(3)})`} />
            <Line dataKey={() => 0.5} stroke="#9c9c9c" strokeDasharray="4 4" strokeWidth={1} dot={false} name="Random guessing" />
          </LineChart>
        </ResponsiveContainer>
        <p className="mt-1 text-xs text-ink-600">
          The chart compares how often the model correctly ranks a real buyer above a non-buyer (AUC {metrics.roc_curve.auc.toFixed(3)}).
        </p>
      </div>

      <div className="lg:col-span-2">
        <h3 className="text-sm font-medium text-ink-600">Standardized conversion drivers (odds ratios, 1.0 = no effect)</h3>
        <ResponsiveContainer width="100%" height={odds.length * 34}>
          <BarChart data={odds} layout="vertical" margin={{ top: 4, left: 190, right: 24 }}>
            <CartesianGrid stroke="#efefef" horizontal={false} />
            <XAxis type="number" domain={[0.6, 2]} {...axis} />
            <YAxis type="category" dataKey="name" {...axis} width={200} tickLine={false} />
            <Tooltip contentStyle={tooltipStyle} />
            <Bar dataKey="ratio" name="Odds ratio" radius={[0, 4, 4, 0]}>
              {odds.map((d, i) => (
                <Cell key={i} fill={d.positive ? "#257de0" : "#f47230"} />
              ))}
            </Bar>
          </BarChart>
        </ResponsiveContainer>
        <p className="mt-1 text-xs text-ink-600">
          Blue bars push purchase likelihood up, orange pull it down. Values are per standardized step, so they are directly comparable.
        </p>
      </div>
    </div>
  );
}
