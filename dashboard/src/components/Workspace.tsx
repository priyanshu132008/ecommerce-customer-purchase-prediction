"use client";

import { useCallback, useEffect, useState } from "react";
import type { LucideIcon } from "lucide-react";
import {
  Activity, BarChart3, BrainCircuit, FileText, Flame, Gauge, LayoutDashboard,
  LineChart, Sparkles, X,
} from "lucide-react";
import KpiStrip from "@/components/KpiStrip";
import BehaviorExplorer from "@/components/BehaviorExplorer";
import ModelExplorer from "@/components/ModelExplorer";
import Simulator from "@/components/Simulator";
import AiStrategist from "@/components/AiStrategist";
import { metrics, pct } from "@/lib/data";

const TABS = [
  { key: "simulator", label: "Live ML Simulator", icon: Activity },
  { key: "overview", label: "Executive Overview", icon: LayoutDashboard },
  { key: "behavior", label: "Customer Behavior EDA", icon: BarChart3 },
  { key: "diagnostics", label: "Model Diagnostics & Thresholds", icon: LineChart },
] as const;
type TabKey = (typeof TABS)[number]["key"];

const PDF_URL =
  "https://github.com/priyanshu132008/ecommerce-customer-purchase-prediction/blob/main/reports/ecommerce_purchase_prediction_report.pdf";

function Header({ onOpenAi }: { onOpenAi: () => void }) {
  return (
    <header className="header-shell sticky top-0 z-40">
      <div className="mx-auto flex max-w-6xl flex-wrap items-center gap-x-4 gap-y-2 px-4 py-3">
        <div className="min-w-0 flex-1">
          <div className="inline-flex items-center rounded bg-emerald-500/15 px-2 py-0.5 text-[10px] font-semibold tracking-[0.14em] text-emerald-300 ring-1 ring-emerald-400/40">
            PROJECT 04 · ML CLASSIFICATION
          </div>
          <div className="mt-1 flex flex-wrap items-baseline gap-x-3 gap-y-0.5">
            <h1 className="text-base font-bold leading-tight lg:text-lg">Shopper Conversion Intelligence</h1>
            <span className="hidden truncate text-xs text-slate-400 xl:inline">
              Priyanshu Sawant · Logistic Regression Propensity Engine (n = 10,000)
            </span>
          </div>
        </div>
        <div className="flex items-center gap-2">
          <span
            className="hidden items-center gap-1.5 rounded-full bg-slate-800/80 px-3 py-1 text-xs font-medium text-slate-200 ring-1 ring-slate-600 sm:inline-flex"
            title="Live Logistic Regression shipped to production via model_artifacts.json"
          >
            <span className="relative flex h-2 w-2">
              <span className="absolute inline-flex h-full w-full animate-ping rounded-full bg-emerald-400 opacity-60" />
              <span className="relative inline-flex h-2 w-2 rounded-full bg-emerald-400" />
            </span>
            Live ML Active · ROC-AUC {metrics.roc_curve.auc.toFixed(3)}
          </span>
          <a
            href={PDF_URL}
            target="_blank"
            rel="noreferrer"
            className="hidden items-center gap-1.5 rounded-full bg-indigo-500/15 px-3 py-1 text-xs font-medium text-indigo-200 ring-1 ring-indigo-400/40 hover:bg-indigo-500/25 sm:inline-flex"
            title="Open the 7-page executive PDF report"
          >
            <FileText size={13} aria-hidden /> PDF Report · {metrics.test_metrics_optimal_threshold.f1.toFixed(3)} F1 @ {metrics.optimal_threshold}
          </a>
          <button
            onClick={onOpenAi}
            className="inline-flex items-center gap-1.5 rounded-full bg-emerald-500 px-4 py-1.5 text-xs font-semibold text-[#0F172A] shadow hover:bg-emerald-400"
          >
            <BrainCircuit size={14} aria-hidden /> AI Marketing Strategist
          </button>
        </div>
      </div>
    </header>
  );
}

function TabBar({ active, onChange }: { active: TabKey; onChange: (k: TabKey) => void }) {
  return (
    <nav className="sticky top-[68px] z-30 border-b border-slate-200 bg-slate-100/90 backdrop-blur">
      <div className="mx-auto flex max-w-6xl gap-1 overflow-x-auto px-4 py-2">
        {TABS.map((t) => (
          <button
            key={t.key}
            onClick={() => onChange(t.key)}
            className={`inline-flex shrink-0 items-center gap-1.5 rounded-lg px-3.5 py-2 text-sm font-medium transition ${
              active === t.key
                ? "bg-[#0F172A] text-white shadow"
                : "text-slate-600 hover:bg-white hover:text-slate-900 ring-1 ring-transparent hover:ring-slate-200"
            }`}
            aria-current={active === t.key ? "page" : undefined}
          >
            <t.icon size={15} aria-hidden />
            {t.label}
            {t.key === "simulator" && (
              <span className="ml-1 rounded-full bg-emerald-500/20 px-1.5 py-0.5 text-[10px] font-bold text-emerald-600">LIVE</span>
            )}
          </button>
        ))}
      </div>
    </nav>
  );
}

function Drawer({ open, onClose }: { open: boolean; onClose: () => void }) {
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);
  if (!open) return null;
  return (
    <div className="fixed inset-0 z-50" role="dialog" aria-modal="true" aria-label="AI Marketing Strategist">
      <div className="absolute inset-0 bg-slate-900/40 backdrop-blur-sm" onClick={onClose} aria-hidden />
      <div className="absolute right-0 top-0 flex h-full w-full max-w-lg flex-col bg-white shadow-2xl">
        <div className="header-shell flex items-center gap-2.5 px-5 py-3.5">
          <BrainCircuit size={18} className="text-emerald-300" aria-hidden />
          <h2 className="flex-1 text-base font-semibold">AI Marketing Strategist</h2>
          <button onClick={onClose} aria-label="Close" className="rounded p-1 text-slate-300 hover:bg-slate-700 hover:text-white">
            <X size={18} />
          </button>
        </div>
        <div className="flex-1 overflow-y-auto px-5 py-4">
          <AiStrategist />
        </div>
      </div>
    </div>
  );
}

export default function Workspace() {
  const [tab, setTab] = useState<TabKey>("simulator");
  const [aiOpen, setAiOpen] = useState(false);
  const close = useCallback(() => setAiOpen(false), []);

  return (
    <div className="min-h-screen pb-16">
      <Header onOpenAi={() => setAiOpen(true)} />
      <TabBar active={tab} onChange={setTab} />

      <main className="mx-auto mt-6 max-w-6xl space-y-6 px-4">
        {tab === "simulator" && <Simulator />}
        {tab === "overview" && (
          <>
            <KpiStrip />
            <ExecutiveOverview onOpenAi={() => setAiOpen(true)} />
          </>
        )}
        {tab === "behavior" && (
          <Card icon={BarChart3} title="Customer Behavior EDA"
            subtitle="How buyers and non-buyers differ across what they browse, their cart, and their history.">
            <BehaviorExplorer />
          </Card>
        )}
        {tab === "diagnostics" && (
          <Card icon={LineChart} title="Model Diagnostics & Thresholds"
            subtitle="Who gets flagged at each marketing cutoff, and which factors drive the score.">
            <ModelExplorer />
          </Card>
        )}
      </main>

      <Drawer open={aiOpen} onClose={close} />
    </div>
  );
}

function Card({
  icon: Icon, title, subtitle, children,
}: { icon: LucideIcon; title: string; subtitle: string; children: React.ReactNode }) {
  return (
    <section className="card">
      <div className="mb-4 flex items-start gap-2.5">
        <Icon size={20} className="mt-0.5 text-indigo-600" aria-hidden />
        <div>
          <h2 className="text-lg font-semibold text-slate-900">{title}</h2>
          <p className="text-sm text-slate-600">{subtitle}</p>
        </div>
      </div>
      {children}
    </section>
  );
}

/** Executive narrative: conversion takeaways + segment playbook (all numbers from verified JSONs). */
function ExecutiveOverview({ onOpenAi }: { onOpenAi: () => void }) {
  const conv = pct(metrics.test_metrics_optimal_threshold.recall);
  const plays = [
    {
      icon: Flame,
      title: "Retarget deep carts first",
      body: "Every extra item in the cart multiplies the purchase odds by 1.74x. Shoppers with a full cart and a live session are the cheapest revenue in the funnel — email them within 24 hours.",
    },
    {
      icon: Sparkles,
      title: "Upsell Premium",
      body: "Premium members convert at 72.1% vs the 64.8% baseline (+7.3 pts). Point upgrade offers at active New/Regular members showing browsing intent.",
    },
    {
      icon: Gauge,
      title: "Catch buyers early",
      body: `The 0.414 cutoff captures ${conv} of buyers (1,237 of 1,296 in the test set) vs 88.2% at the balanced 0.50 — spend the incremental ad budget on sessions the model scores just above the line.`,
    },
    {
      icon: Activity,
      title: "Treat returns as friction, not losses",
      body: "Each prior return cuts purchase odds by ~26% (0.74x). For these shoppers lead with confidence-builders: easy-exchange messaging and support, not discounts.",
    },
  ];
  return (
    <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
      {plays.map((p) => (
        <div key={p.title} className="card">
          <div className="flex items-center gap-2 text-sm font-semibold text-slate-900">
            <p.icon size={17} className="text-indigo-600" aria-hidden /> {p.title}
          </div>
          <p className="mt-2 text-sm leading-relaxed text-slate-600">{p.body}</p>
        </div>
      ))}
      <div className="card sm:col-span-2">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <p className="text-sm text-slate-600">
            Want these numbers turned into a budget plan? Ask the AI strategist.
          </p>
          <button
            onClick={onOpenAi}
            className="inline-flex items-center gap-1.5 rounded-full bg-[#0F172A] px-4 py-2 text-xs font-semibold text-white hover:bg-slate-700"
          >
            <BrainCircuit size={14} aria-hidden /> Open AI Marketing Strategist
          </button>
        </div>
      </div>
    </div>
  );
}
