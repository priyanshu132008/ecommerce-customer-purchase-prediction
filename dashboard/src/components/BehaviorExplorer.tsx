"use client";

import {
  Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis,
} from "recharts";
import { eda, fmtINR, featureLabel } from "@/lib/data";
import { styledTooltip, SOFT_CURSOR } from "./ChartTooltip";

const convChart = (key: keyof typeof eda.conversion_by_categories) =>
  Object.entries(eda.conversion_by_categories[key])
    .filter(([k]) => k !== "nan")
    .map(([name, v]) => ({ name, conversion: +(v.conversion_rate * 100).toFixed(1) }));

const membership = convChart("Membership_Type");
const traffic = convChart("Traffic_Source");
const device = convChart("Device_Type");

const cartValue = [
  { name: "Non-buyers", value: eda.num_means_by_class["Cart_Value_INR"].mean_no_purchase },
  { name: "Buyers", value: eda.num_means_by_class["Cart_Value_INR"].mean_purchase },
];

const behaviour = ["Cart_Items", "Pages_Viewed", "Products_Viewed", "Session_Duration_Min", "Discount_Percent", "Previous_Orders"].map((f) => ({
  short: { "Cart_Items": "Cart items", "Pages_Viewed": "Pages", "Products_Viewed": "Products", "Session_Duration_Min": "Time (min)", "Discount_Percent": "Discount %", "Previous_Orders": "Past orders" }[f],
  name: featureLabel(f),
  Non: +eda.num_means_by_class[f].mean_no_purchase.toFixed(1),
  Buyers: +eda.num_means_by_class[f].mean_purchase.toFixed(1),
}));

const axis = { tickLine: false, axisLine: false, fontSize: 12 } as const;

const conversionTooltip = styledTooltip((p, label) => (
  <div>
    <div className="font-medium">{label}</div>
    <div className="font-mono">{p[0]?.name}: {p[0]?.value}%</div>
  </div>
));
const rupeeTooltip = styledTooltip((p, label) => (
  <div>
    <div className="font-medium">{label}</div>
    <div className="font-mono">Avg cart value ₹{p[0]?.value}</div>
  </div>
));
const behaviourTooltip = styledTooltip((p, label) => (
  <div>
    <div className="font-medium">{label}</div>
    {p.map((d) => (
      <div key={String(d.dataKey)} className="font-mono">{d.name}: {d.value}</div>
    ))}
  </div>
));

export default function BehaviorExplorer() {
  return (
    <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
      <div>
        <h3 className="text-sm font-medium text-slate-600">Conversion rate by membership tier</h3>
        <ResponsiveContainer width="100%" height={230}>
          <BarChart data={membership} margin={{ top: 8, left: -12 }}>
            <CartesianGrid stroke="#e2e8f0" vertical={false} />
            <XAxis dataKey="name" {...axis} interval={0} />
            <YAxis unit="%" {...axis} domain={[50, 80]} width={40} />
            <Tooltip cursor={{ fill: SOFT_CURSOR }} content={conversionTooltip} />
            <Bar dataKey="conversion" name="conversion rate (%)" fill="#6366f1" radius={[4, 4, 0, 0]} />
          </BarChart>
        </ResponsiveContainer>
      </div>
      <div>
        <h3 className="text-sm font-medium text-slate-600">Conversion rate by traffic source (%)</h3>
        <ResponsiveContainer width="100%" height={230}>
          <BarChart data={traffic} margin={{ top: 8, left: -12 }}>
            <CartesianGrid stroke="#e2e8f0" vertical={false} />
            <XAxis dataKey="name" {...axis} interval={0} angle={-20} textAnchor="end" height={45} />
            <YAxis unit="%" {...axis} domain={[50, 80]} width={40} />
            <Tooltip cursor={{ fill: SOFT_CURSOR }} content={conversionTooltip} />
            <Bar dataKey="conversion" name="conversion rate (%)" fill="#6366f1" radius={[4, 4, 0, 0]} />
          </BarChart>
        </ResponsiveContainer>
      </div>
      <div>
        <h3 className="text-sm font-medium text-slate-600">Average cart value (₹)</h3>
        <ResponsiveContainer width="100%" height={230}>
          <BarChart data={cartValue} margin={{ top: 8, left: -8 }}>
            <CartesianGrid stroke="#e2e8f0" vertical={false} />
            <XAxis dataKey="name" {...axis} interval={0} />
            <YAxis {...axis} width={40} />
            <Tooltip cursor={{ fill: SOFT_CURSOR }} content={rupeeTooltip} />
            <Bar dataKey="value" name="avg cart value (₹)" fill="#6366f1" radius={[4, 4, 0, 0]} />
          </BarChart>
        </ResponsiveContainer>
        <p className="mt-1 text-xs text-slate-600">
          Buyers fill carts worth {fmtINR(cartValue[1].value)} on average vs {fmtINR(cartValue[0].value)} for non-buyers.
        </p>
      </div>
      <div>
        <h3 className="text-sm font-medium text-slate-600">Browsing behaviour: buyers vs non-buyers (avg)</h3>
        <ResponsiveContainer width="100%" height={230}>
          <BarChart data={behaviour} margin={{ top: 8, left: -12 }}>
            <CartesianGrid stroke="#e2e8f0" vertical={false} />
            <XAxis dataKey="short" {...axis} interval={0} fontSize={10.5} angle={-25} textAnchor="end" height={55} />
            <YAxis {...axis} width={40} />
            <Tooltip cursor={{ fill: SOFT_CURSOR }} content={behaviourTooltip} />
            <Legend wrapperStyle={{ fontSize: 12 }} />
            <Bar dataKey="Non" name="Non-buyers" fill="#f47230" radius={[3, 3, 0, 0]} />
            <Bar dataKey="Buyers" name="Buyers" fill="#6366f1" radius={[3, 3, 0, 0]} />
          </BarChart>
        </ResponsiveContainer>
        <p className="mt-1 text-xs text-slate-600">
          Buyers browse longer, view more products, put more items in the cart — and see slightly bigger discounts.
        </p>
      </div>
      <div className="lg:col-span-2">
        <h3 className="text-sm font-medium text-slate-600">Conversion rate by device</h3>
        <ResponsiveContainer width="100%" height={200}>
          <BarChart data={device} margin={{ top: 8, left: -12 }}>
            <CartesianGrid stroke="#e2e8f0" vertical={false} />
            <XAxis dataKey="name" {...axis} interval={0} />
            <YAxis unit="%" {...axis} domain={[50, 80]} width={40} />
            <Tooltip cursor={{ fill: SOFT_CURSOR }} content={conversionTooltip} />
            <Bar dataKey="conversion" name="conversion rate (%)" fill="#6366f1" radius={[4, 4, 0, 0]} />
          </BarChart>
        </ResponsiveContainer>
        <p className="mt-1 text-xs text-slate-600">
          Purchases are near-even across devices — targeting by device type adds little; cart engagement matters far more.
        </p>
      </div>
    </div>
  );
}
