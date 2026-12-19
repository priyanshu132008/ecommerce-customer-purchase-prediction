"use client";

import {
  Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis,
} from "recharts";
import { eda, fmtINR, featureLabel, pct } from "@/lib/data";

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
  name: featureLabel(f),
  Non: eda.num_means_by_class[f].mean_no_purchase,
  Buyers: eda.num_means_by_class[f].mean_purchase,
}));

const axis = { tickLine: false, axisLine: false, fontSize: 12 } as const;
const tooltipStyle = { fontSize: 12, borderRadius: 8, border: "1px solid #d4d4d4" };

export default function BehaviorExplorer() {
  return (
    <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
      <div>
        <h3 className="text-sm font-medium text-ink-600">Conversion rate by membership tier</h3>
        <ResponsiveContainer width="100%" height={220}>
          <BarChart data={membership} margin={{ top: 8, left: -12 }}>
            <CartesianGrid stroke="#efefef" vertical={false} />
            <XAxis dataKey="name" {...axis} /><YAxis unit="%" {...axis} domain={[50, 80]} />
            <Tooltip formatter={(v: number) => `${v}%`} contentStyle={tooltipStyle} />
            <Bar dataKey="conversion" fill="#257de0" radius={[4, 4, 0, 0]} />
          </BarChart>
        </ResponsiveContainer>
      </div>
      <div>
        <h3 className="text-sm font-medium text-ink-600">Conversion rate by traffic source (%)</h3>
        <ResponsiveContainer width="100%" height={220}>
          <BarChart data={traffic} margin={{ top: 8, left: -12 }}>
            <CartesianGrid stroke="#efefef" vertical={false} />
            <XAxis dataKey="name" {...axis} angle={0} /><YAxis unit="%" {...axis} domain={[50, 80]} />
            <Tooltip formatter={(v: number) => `${v}%`} contentStyle={tooltipStyle} />
            <Bar dataKey="conversion" fill="#257de0" radius={[4, 4, 0, 0]} />
          </BarChart>
        </ResponsiveContainer>
      </div>
      <div>
        <h3 className="text-sm font-medium text-ink-600">Average cart value (₹)</h3>
        <ResponsiveContainer width="100%" height={220}>
          <BarChart data={cartValue} margin={{ top: 8, left: -8 }}>
            <CartesianGrid stroke="#efefef" vertical={false} />
            <XAxis dataKey="name" {...axis} /><YAxis {...axis} />
            <Tooltip formatter={(v: number) => fmtINR(v)} contentStyle={tooltipStyle} />
            <Bar dataKey="value" fill="#257de0" radius={[4, 4, 0, 0]} />
          </BarChart>
        </ResponsiveContainer>
        <p className="mt-1 text-xs text-ink-600">
          Buyers fill carts worth {fmtINR(cartValue[1].value)} on average vs {fmtINR(cartValue[0].value)} for non-buyers.
        </p>
      </div>
      <div>
        <h3 className="text-sm font-medium text-ink-600">Browsing behaviour: buyers vs non-buyers (avg)</h3>
        <ResponsiveContainer width="100%" height={220}>
          <BarChart data={behaviour} margin={{ top: 8, left: -12 }}>
            <CartesianGrid stroke="#efefef" vertical={false} />
            <XAxis dataKey="name" {...axis} /><YAxis {...axis} />
            <Tooltip contentStyle={tooltipStyle} />
            <Legend wrapperStyle={{ fontSize: 12 }} />
            <Bar dataKey="Non" fill="#f47230" radius={[3, 3, 0, 0]} />
            <Bar dataKey="Buyers" fill="#257de0" radius={[3, 3, 0, 0]} />
          </BarChart>
        </ResponsiveContainer>
        <p className="mt-1 text-xs text-ink-600">
          Buyers browse longer, view more products, put more items in the cart — and see slightly bigger discounts.
        </p>
      </div>
      <div className="lg:col-span-2">
        <h3 className="text-sm font-medium text-ink-600">Conversion rate by device</h3>
        <ResponsiveContainer width="100%" height={200}>
          <BarChart data={device} margin={{ top: 8, left: -12 }}>
            <CartesianGrid stroke="#efefef" vertical={false} />
            <XAxis dataKey="name" {...axis} /><YAxis unit="%" {...axis} domain={[50, 80]} />
            <Tooltip formatter={(v: number) => `${v}%`} contentStyle={tooltipStyle} />
            <Bar dataKey="conversion" fill="#257de0" radius={[4, 4, 0, 0]} />
          </BarChart>
        </ResponsiveContainer>
        <p className="mt-1 text-xs text-ink-600">
          Purchases are near-even across devices — targeting by device type adds little; cart engagement matters far more.
        </p>
      </div>
    </div>
  );
}
