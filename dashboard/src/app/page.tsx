import KpiStrip from "@/components/KpiStrip";
import BehaviorExplorer from "@/components/BehaviorExplorer";
import ModelExplorer from "@/components/ModelExplorer";
import Simulator from "@/components/Simulator";
import AiStrategist from "@/components/AiStrategist";
import { metrics, pct } from "@/lib/data";
import type { LucideIcon } from "lucide-react";
import { ShoppingCart, BarChart3, SlidersHorizontal, BrainCircuit, LineChart } from "lucide-react";

const best = metrics.best_params;

function Section({
  icon: Icon,
  title,
  subtitle,
  children,
}: {
  icon: LucideIcon;
  title: string;
  subtitle: string;
  children: React.ReactNode;
}) {
  return (
    <section>
      <div className="mb-4 flex items-start gap-2.5">
        <Icon size={20} className="mt-0.5 text-brand-600" aria-hidden />
        <div>
          <h2>{title}</h2>
          <p className="text-sm text-ink-600">{subtitle}</p>
        </div>
      </div>
      {children}
    </section>
  );
}

export default function Page() {
  return (
    <main className="mx-auto max-w-6xl space-y-6 px-4 py-8">
      <header>
        <h1 className="text-2xl font-bold">Shopper Conversion Intelligence</h1>
        <p className="text-sm text-ink-600">
          Who buys, why they buy, and where to spend — based on {""}
          {best.cv_roc_auc_mean.toFixed(3)} cross-validated ROC-AUC (5-fold), test ROC-AUC{" "}
          {metrics.roc_curve.auc.toFixed(3)}, test F1 {metrics.test_metrics_optimal_threshold.f1.toFixed(3)} at the{" "}
          {metrics.optimal_threshold} cutoff ({pct(metrics.test_metrics_optimal_threshold.recall)} of buyers captured).
        </p>
      </header>

      <KpiStrip />

      <Section
        icon={ShoppingCart}
        title="Customer Behavior & Conversion Explorer"
        subtitle="How buyers and non-buyers differ across what they browse, their cart, and their history."
      >
        <BehaviorExplorer />
      </Section>

      <Section
        icon={BarChart3}
        title="Model Accuracy & Threshold Explorer"
        subtitle="See exactly who gets flagged at each marketing cutoff, and which factors drive the score."
      >
        <ModelExplorer />
      </Section>

      <Section
        icon={SlidersHorizontal}
        title="Live Purchase Propensity Simulator"
        subtitle="Enter any shopper profile to get their real purchase probability, intent tier, and the recommended action."
      >
        <Simulator />
      </Section>

      <Section
        icon={BrainCircuit}
        title="AI Marketing Strategist"
        subtitle="Grounded strictly in the verified study numbers — no invented statistics."
      >
        <AiStrategist />
      </Section>

      <footer className="pb-4 text-center text-xs text-ink-600 flex items-center justify-center gap-1.5">
        <LineChart size={12} aria-hidden />
        All figures computed by the reproducible Python pipeline (train/test split 80/20, seed 42) and exported as verified JSON.
      </footer>
    </main>
  );
}
