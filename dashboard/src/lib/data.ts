// Typed single source of truth: imports the Python-exported JSONs directly.
import edaSummary from "@/../public/data/eda_summary.json";
import modelMetrics from "@/../public/data/model_metrics.json";
import modelArtifacts from "@/../public/data/model_artifacts.json";

export interface CategoryStats {
  [category: string]: { customers: number; conversion_rate: number };
}

export interface ClassMeans {
  mean_no_purchase: number;
  mean_purchase: number;
}

export interface CappingStat {
  lower_bound: number;
  upper_bound: number;
  rows_capped: number;
  pct_rows_capped: number;
  pre_cap_max: number;
  post_cap_max: number;
  pre_cap_p99: number;
  post_cap_p99: number;
}

export interface EdaSummary {
  dataset_overview: {
    rows: number;
    columns: number;
    duplicate_rows: number;
    total_missing_values: number;
    missing_by_column: Record<string, { count: number; pct: number }>;
    purchase_customers: number;
    non_purchase_customers: number;
    conversion_rate: number;
  };
  conversion_by_categories: Record<string, CategoryStats>;
  num_means_by_class: Record<string, ClassMeans>;
  outlier_capping: Record<string, CappingStat>;
  top_mutual_information: { feature: string; score: number }[];
}

export interface MetricRow {
  threshold: number;
  accuracy: number;
  precision: number;
  recall: number;
  f1: number;
  TN: number;
  FP: number;
  FN: number;
  TP: number;
}

export interface ConfusionCounts {
  TN: number;
  FP: number;
  FN: number;
  TP: number;
}

export interface ModelMetrics {
  cv_grid: { C: number; class_weight: string; cv_roc_auc_mean: number; cv_roc_auc_std: number; cv_f1_mean: number; cv_f1_std: number }[];
  best_params: { C: number; class_weight: string; cv_roc_auc_mean: number; cv_roc_auc_std: number; cv_f1_mean: number; cv_f1_std: number };
  test_metrics_default_threshold: { threshold: number; accuracy: number; precision: number; recall: number; f1: number };
  test_metrics_optimal_threshold: { threshold: number; accuracy: number; precision: number; recall: number; f1: number };
  optimal_threshold: number;
  confusion_matrix_optimal: ConfusionCounts;
  confusion_matrix_default: ConfusionCounts;
  threshold_sensitivity: MetricRow[];
  roc_curve: { fpr: number[]; tpr: number[]; auc: number };
  pr_curve: { precision: number[]; recall: number[]; thresholds: number[]; f1_optimal: number };
  coefficients_odds_ratios: { feature: string; coefficient: number; odds_ratio: number }[];
}

export interface ModelArtifacts {
  generated_by: string;
  target: { column: string; "1": string; "0": string };
  feature_order: string[];
  numeric_features: string[];
  capped_features: string[];
  capper_bounds: Record<string, [number, number]>;
  scaler: { feature_list: string[]; mean: number[]; scale: number[] };
  onehot: { feature_list: string[]; categories: Record<string, string[]> };
  logistic_regression: { coefficients: number[]; intercept: number; best_C: number; best_class_weight: string };
  decision_threshold: { optimal_f1: number; default: number };
  default_inputs: Record<string, number | string>;
}

export const eda = edaSummary as unknown as EdaSummary;
export const metrics = modelMetrics as unknown as ModelMetrics;
export const artifacts = modelArtifacts as unknown as ModelArtifacts;

export const fmtINR = (v: number) =>
  new Intl.NumberFormat("en-IN", { style: "currency", currency: "INR", maximumFractionDigits: 0 }).format(v);

export const pct = (v: number) => `${(v * 100).toFixed(1)}%`;

// Business-friendly display names for model features.
export const FEATURE_LABELS: Record<string, string> = {
  Age: "Shopper age",
  Session_Duration_Min: "Time on site (min)",
  Pages_Viewed: "Pages viewed",
  Products_Viewed: "Products viewed",
  Cart_Items: "Items in cart",
  Cart_Value_INR: "Cart value",
  Discount_Percent: "Discount offered (%)",
  Previous_Orders: "Past orders",
  Days_Since_Last_Visit: "Days since last visit",
  Email_Open_Rate: "Email open rate",
  Customer_Rating: "Customer rating",
  Returns_Last_Year: "Returns last year",
  Gender_Female: "Female shopper (vs baseline)",
  Gender_Male: "Male shopper (vs baseline)",
  Gender_Other: "Other gender (vs baseline)",
  Device_Type_Desktop: "Desktop Device (vs baseline)",
  Device_Type_Mobile: "Mobile Device (vs baseline)",
  Device_Type_Tablet: "Tablet Device (vs baseline)",
  Traffic_Source_Email: "Email Traffic (vs baseline)",
  Traffic_Source_Organic: "Organic Search (vs baseline)",
  Traffic_Source_Paid_Ads: "Paid Ads (vs baseline)",
  "Traffic_Source_Referral": "Referral Traffic (vs baseline)",
  "Traffic_Source_Social Media": "Social Media Traffic (vs baseline)",
  Membership_Type_New: "New Member (vs baseline)",
  Membership_Type_Premium: "Premium Member (vs baseline)",
  Membership_Type_Regular: "Standard Member (vs baseline)",
  "Payment_Method_Credit Card": "Credit Card Payment (vs baseline)",
  "Payment_Method_Debit Card": "Debit Card Payment (vs baseline)",
  "Payment_Method_Cash on Delivery": "Cash on Delivery (vs baseline)",
  Payment_Method_UPI: "UPI Payment (vs baseline)",
  Payment_Method_Wallet: "Wallet Payment (vs baseline)",
};

export const featureLabel = (f: string) => FEATURE_LABELS[f] ?? f;
