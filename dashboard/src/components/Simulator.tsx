"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import { ArrowDownRight, ArrowUpRight, CircleDot, RotateCcw } from "lucide-react";
import { artifacts, featureLabel } from "@/lib/data";

const A = artifacts;
const numCols = A.numeric_features;
const catCols = A.onehot.feature_list;

type Inputs = Record<string, number | string>;

/** Strip trailing float noise for display/entry of medians: 1430.0749999999998 -> 1430, 10.83 -> 10.8, 0.501 -> 0.5 */
function cleanNum(v: number): number {
  if (v >= 100) return Math.round(v * 10 ** (v >= 1000 ? 0 : 1)) / 10 ** (v >= 1000 ? 0 : 1);
  if (v >= 1) return Math.round(v * 10) / 10;
  return Math.round(v * 100) / 100;
}

const initialInputs: Inputs = Object.fromEntries(
  Object.entries(A.default_inputs).map(([k, v]) => [k, typeof v === "number" ? cleanNum(v) : v])
) as Inputs;

/** One-click shopper profiles, grounded in the dataset (values sit within the fitted IQR-capped ranges). */
const PRESETS: { name: string; hint: string; values: Inputs }[] = [
  {
    name: "High-Intent Cart",
    hint: "Premium member deep in an email-driven session, 5-item cart",
    values: {
      Session_Duration_Min: 24, Pages_Viewed: 12, Products_Viewed: 7,
      Cart_Items: 5, Cart_Value_INR: 3600, Discount_Percent: 15,
      Previous_Orders: 6, Days_Since_Last_Visit: 2, Email_Open_Rate: 0.8,
      Customer_Rating: 4.5, Returns_Last_Year: 0,
      Gender: "Female", Device_Type: "Mobile", Traffic_Source: "Email",
      Membership_Type: "Premium", Payment_Method: "Credit Card",
    },
  },
  {
    name: "Frequent Returner",
    hint: "Active shopper but 4 returns last year — watch the 0.74x odds dampener",
    values: {
      Session_Duration_Min: 11, Pages_Viewed: 7, Products_Viewed: 4,
      Cart_Items: 2, Cart_Value_INR: 1500, Discount_Percent: 10,
      Previous_Orders: 6, Days_Since_Last_Visit: 5, Email_Open_Rate: 0.6,
      Customer_Rating: 3.5, Returns_Last_Year: 4,
      Gender: "Male", Device_Type: "Desktop", Traffic_Source: "Organic",
      Membership_Type: "Regular", Payment_Method: "UPI",
    },
  },
  {
    name: "Dormant Visitor",
    hint: "Long-time-away, empty cart — nurture, don't retarget",
    values: {
      Session_Duration_Min: 4, Pages_Viewed: 2, Products_Viewed: 1,
      Cart_Items: 0, Cart_Value_INR: 0, Discount_Percent: 5,
      Previous_Orders: 1, Days_Since_Last_Visit: 45, Email_Open_Rate: 0.2,
      Customer_Rating: 3.0, Returns_Last_Year: 1,
      Gender: "Female", Device_Type: "Mobile", Traffic_Source: "Paid Ads",
      Membership_Type: "New", Payment_Method: "Cash on Delivery",
    },
  },
];

/** Exact client-side replication of the fitted Python pipeline (imputation defaults,
 *  IQR capping, standardization, one-hot, logistic weights). Mirrors the pytest
 *  parity test in tests/test_dashboard_exports.py. */
function predict(inputs: Inputs): { prob: number; contributions: { label: string; value: number }[]; capped: string[] } {
  const z = new Array(A.feature_order.length).fill(0);
  const contributions: { label: string; value: number }[] = [];
  const capped: string[] = [];

  numCols.forEach((col, i) => {
    let v = Number(inputs[col]);
    if (Number.isNaN(v)) v = Number(A.default_inputs[col]);
    const bounds = A.capper_bounds[col];
    if (bounds) {
      const raw = v;
      v = Math.min(Math.max(v, bounds[0]), bounds[1]);
      if (raw !== v) capped.push(featureLabel(col).replace(" (min)", ""));
    }
    const standardized = (v - A.scaler.mean[i]) / A.scaler.scale[i];
    z[i] = standardized;
    contributions.push({ label: featureLabel(col), value: standardized * A.logistic_regression.coefficients[i] });
  });

  catCols.forEach((col) => {
    const val = String(inputs[col] ?? A.default_inputs[col]);
    for (let j = numCols.length; j < A.feature_order.length; j++) {
      const name = A.feature_order[j];
      if (name === `${col}_${val}`) {
        z[j] = 1;
        contributions.push({ label: featureLabel(name), value: A.logistic_regression.coefficients[j] });
      } else {
        z[j] = 0;
      }
    }
  });

  const logit = A.logistic_regression.coefficients.reduce((s, c, i) => s + c * z[i], A.logistic_regression.intercept);
  const prob = 1 / (1 + Math.exp(-logit));
  contributions.sort((a, b) => b.value - a.value);
  return { prob, contributions, capped };
}

function tierAndAction(prob: number): { tier: string; action: string; color: string } {
  if (prob >= 0.6)
    return { tier: "High Intent", color: "bg-emerald-400 text-emerald-950", action: "Fast-track: show the offer or free-shipping nudge now — this shopper is close to buying." };
  if (prob >= A.decision_threshold.optimal_f1)
    return { tier: "Moderate Intent", color: "bg-indigo-400 text-indigo-950", action: "Retarget: small discount or reminder email within 24h to close the gap." };
  return { tier: "Low Intent", color: "bg-amber-400 text-amber-950", action: "Nurture: hold ad spend; send content and category emails instead of offers." };
}

const numMeta: Record<string, { label: string; step: number; hint: string }> = {
  Age: { label: "Age", step: 1, hint: "years" },
  Session_Duration_Min: { label: "Time on site", step: 0.5, hint: "minutes" },
  Pages_Viewed: { label: "Pages viewed", step: 1, hint: "" },
  Products_Viewed: { label: "Products viewed", step: 1, hint: "" },
  Cart_Items: { label: "Items in cart", step: 1, hint: "" },
  Cart_Value_INR: { label: "Cart value", step: 100, hint: "₹" },
  Discount_Percent: { label: "Discount offered", step: 1, hint: "%" },
  Previous_Orders: { label: "Past orders", step: 1, hint: "" },
  Days_Since_Last_Visit: { label: "Days since last visit", step: 1, hint: "" },
  Email_Open_Rate: { label: "Email open rate", step: 0.05, hint: "0–1" },
  Customer_Rating: { label: "Customer rating", step: 0.1, hint: "1–5" },
  Returns_Last_Year: { label: "Returns last year", step: 1, hint: "" },
};

export default function Simulator() {
  const [inputs, setInputs] = useState<Inputs>(initialInputs);
  const result = useMemo(() => predict(inputs), [inputs]);
  const { prob, contributions, capped } = result;
  const { tier, action, color } = tierAndAction(prob);
  const top = contributions.filter((c) => c.value > 0.01).slice(0, 3);
  const bottom = contributions.filter((c) => c.value < -0.01).slice(-2);

  // Trigger the pipeline-strip pulse on every input change.
  const [pulse, setPulse] = useState(0);
  const first = useRef(true);
  useEffect(() => {
    if (first.current) return void (first.current = false);
    setPulse((p) => p + 1);
  }, [inputs]);

  const set = (k: string, v: number | string) => setInputs((s) => ({ ...s, [k]: v }));

  const stages = [
    { n: 1, title: "IQR Outlier Capping", detail: capped.length ? `${capped.length} input(s) clipped` : "no clipping needed" },
    { n: 2, title: "StandardScaler", detail: `${numCols.length} numeric features` },
    { n: 3, title: "One-Hot Encoding", detail: `${catCols.length} categorical features` },
    { n: 4, title: "Logistic Regression", detail: `${A.logistic_regression.coefficients.length} weights · cutoff ${A.decision_threshold.optimal_f1}` },
  ];

  return (
    <div className="space-y-5">
      {/* Live ML pipeline strip */}
      <div className="grid grid-cols-2 gap-2 sm:grid-cols-4" key={pulse}>
        {stages.map((s) => (
          <div key={s.n} className="stage-pulse rounded-lg bg-[#0F172A] px-3 py-2 text-white ring-1 ring-slate-600">
            <div className="flex items-center gap-2">
              <span className="inline-flex h-5 w-5 items-center justify-center rounded-full bg-emerald-500 text-[10px] font-bold text-emerald-950">{s.n}</span>
              <span className="truncate text-xs font-semibold">{s.title}</span>
            </div>
            <div className="mt-0.5 truncate pl-7 text-[11px] text-slate-400">{s.detail}</div>
          </div>
        ))}
      </div>

      <div className="grid grid-cols-1 gap-5 lg:grid-cols-5">
        <div className="lg:col-span-3">
          <div className="mb-3 flex flex-wrap gap-2">
            {PRESETS.map((p) => (
              <button
                key={p.name}
                onClick={() => setInputs({ ...initialInputs, ...p.values })}
                title={p.hint}
                className="rounded-full bg-indigo-50 px-3 py-1.5 text-xs font-medium text-indigo-700 ring-1 ring-indigo-300 hover:bg-indigo-100"
              >
                {p.name}
              </button>
            ))}
            <button
              onClick={() => setInputs(initialInputs)}
              className="inline-flex items-center gap-1 rounded-full px-3 py-1.5 text-xs font-medium text-slate-600 ring-1 ring-slate-300 hover:bg-slate-100"
            >
              <RotateCcw size={11} aria-hidden /> Reset to Median
            </button>
          </div>
          <div className="grid grid-cols-2 gap-3 sm:grid-cols-3">
            {numCols.map((col) => {
              const m = numMeta[col];
              return (
                <label key={col} className="block text-xs">
                  <span className="text-slate-600">{m.label}{m.hint && ` (${m.hint})`}</span>
                  <input
                    type="number"
                    step={m.step}
                    value={inputs[col] !== undefined ? String(inputs[col]) : ""}
                    onChange={(e) => set(col, e.target.value === "" ? A.default_inputs[col] : +e.target.value)}
                    className="mt-1 w-full rounded-md border border-slate-300 px-2 py-1.5 text-sm tabular-nums focus:border-indigo-500 focus:outline-none"
                  />
                </label>
              );
            })}
            {catCols.map((col) => (
              <label key={col} className="block text-xs">
                <span className="text-slate-600">{col.replace(/_/g, " ")}</span>
                <select
                  value={String(inputs[col])}
                  onChange={(e) => set(col, e.target.value)}
                  className="mt-1 w-full rounded-md border border-slate-300 px-2 py-1.5 text-sm focus:border-indigo-500 focus:outline-none"
                >
                  {A.onehot.categories[col].map((c) => (
                    <option key={c} value={c}>{c}</option>
                  ))}
                </select>
              </label>
            ))}
          </div>
        </div>

        <div className="lg:col-span-2">
          {/* High-contrast score gauge */}
          <div className="kpi-dark">
            <div className="text-xs uppercase tracking-wide text-slate-400">Estimated purchase chance</div>
            <div className="mt-1 flex items-center justify-center">
              <div
                className="relative my-2 flex h-36 w-36 items-center justify-center rounded-full"
                style={{
                  background: `conic-gradient(#34d399 ${prob * 360}deg, rgba(255,255,255,0.08) 0deg)`,
                }}
                role="img"
                aria-label={`Purchase probability ${(prob * 100).toFixed(1)} percent`}
              >
                <div className="flex h-28 w-28 flex-col items-center justify-center rounded-full bg-[#0F172A]">
                  <span className="text-3xl font-bold tabular-nums">{(prob * 100).toFixed(1)}%</span>
                  <span className={`mt-1 rounded-full px-2.5 py-0.5 text-[10px] font-bold ${color}`}>{tier}</span>
                </div>
              </div>
            </div>
            <div className="rounded-lg bg-white/10 p-3 text-sm leading-snug">{action}</div>
          </div>
          <div className="mt-3 space-y-1 text-sm">
            <div className="text-xs font-semibold text-slate-600">What is pushing this shopper up</div>
            {top.map((c) => (
              <div key={c.label} className="flex items-center gap-2">
                <ArrowUpRight size={14} className="text-emerald-600" aria-hidden />
                <span className="flex-1 truncate">{c.label}</span>
                <span className="tabular-nums text-emerald-600">+{c.value.toFixed(2)} log-odds</span>
              </div>
            ))}
            {bottom.length > 0 && (
              <div className="mt-2 text-xs font-semibold text-slate-600">What is holding them back</div>
            )}
            {bottom.map((c) => (
              <div key={c.label} className="flex items-center gap-2">
                <ArrowDownRight size={14} className="text-orange-600" aria-hidden />
                <span className="flex-1 truncate">{c.label}</span>
                <span className="tabular-nums text-orange-600">{c.value.toFixed(2)} log-odds</span>
              </div>
            ))}
            {top.length === 0 && bottom.length === 0 && (
              <div className="flex items-center gap-2 text-xs text-slate-600">
                <CircleDot size={12} aria-hidden /> Inputs are close to the average shopper.
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
