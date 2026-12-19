"""Dashboard export tests: JSON validity and exact client-side inference parity."""
import json

import numpy as np
import pandas as pd
import pytest

from src import config, train_evaluate


@pytest.fixture(scope="module")
def exported():
    results = train_evaluate.run_pipeline()
    from src import export_artifacts
    export_artifacts.export_artifacts(results)
    out = {name: json.loads((config.EXPORT_DIR / name).read_text())
           for name in ("eda_summary.json", "model_metrics.json", "model_artifacts.json")}
    return out, results


def test_json_files_exist_and_parse(exported):
    out, _ = exported
    assert set(out) == {"eda_summary.json", "model_metrics.json", "model_artifacts.json"}


def test_metrics_keys(exported):
    out, _ = exported
    m = out["model_metrics.json"]
    for k in ("cv_grid", "best_params", "test_metrics_default_threshold",
              "test_metrics_optimal_threshold", "optimal_threshold",
              "confusion_matrix_optimal", "threshold_sensitivity",
              "roc_curve", "pr_curve", "coefficients_odds_ratios"):
        assert k in m
    assert len(m["threshold_sensitivity"]) == 13


def test_artifacts_has_all_weights(exported):
    out, _ = exported
    a = out["model_artifacts.json"]
    n_num = len(a["numeric_features"])
    assert len(a["scaler"]["mean"]) == n_num
    assert len(a["scaler"]["scale"]) == n_num
    assert len(a["feature_order"]) == len(a["logistic_regression"]["coefficients"])
    assert a["onehot"]["feature_list"] == config.CAT_FEATURES
    assert set(a["default_inputs"]) == set(a["numeric_features"] + config.CAT_FEATURES)


def test_metrics_match_model(exported):
    out, results = exported
    m = out["model_metrics.json"]
    assert m["optimal_threshold"] == results["optimal_threshold"]
    assert m["test_metrics_optimal_threshold"]["accuracy"] == results["test_opt"]["accuracy"]


def test_predict_proba_parity(exported):
    """Rebuilding predict_proba from model_artifacts.json alone must match sklearn exactly."""
    out, results = exported
    a = out["model_artifacts.json"]
    model = results["_fitted"]["model"]
    pre = results["_fitted"]["pre"]
    sample = results["_fitted"]["Xte_df"].sample(50, random_state=0)

    names = a["feature_order"]
    coef = np.array(a["logistic_regression"]["coefficients"])
    intercept = a["logistic_regression"]["intercept"]
    num_cols, cat_cols = a["numeric_features"], a["onehot"]["feature_list"]
    n_num = len(num_cols)

    X = np.zeros((len(sample), len(names)))
    for row_i, (_, row) in enumerate(sample.iterrows()):
        for i, col in enumerate(num_cols):
            v = float(row[col]) if not pd.isna(row[col]) else float(a["default_inputs"][col])
            if col in a["capped_features"]:
                lo, hi = a["capper_bounds"][col]
                v = min(max(v, lo), hi)
            X[row_i, i] = (v - a["scaler"]["mean"][i]) / a["scaler"]["scale"][i]
        for cat_col in cat_cols:
            # The shipping simulator always sends a value; missing rows use the
            # imputed default (train-mode category), matching SimpleImputer fit.
            val = a["default_inputs"][cat_col] if pd.isna(row[cat_col]) else str(row[cat_col])
            for j, name in enumerate(names):
                if j >= n_num and name == f"{cat_col}_{val}":
                    X[row_i, j] = 1.0

    p_client = 1.0 / (1.0 + np.exp(-(X @ coef + intercept)))
    p_sklearn = model.predict_proba(pre.transform(sample))[:, 1]
    assert np.allclose(p_client, p_sklearn, atol=1e-8)


def test_dashboard_schema_matches(exported):
    """JSON exports must carry every field the Next.js dashboard consumes."""
    out, _ = exported
    e, m, a = out["eda_summary.json"], out["model_metrics.json"], out["model_artifacts.json"]
    # KPI strip + behavior explorer
    assert {"rows", "conversion_rate", "purchase_customers"} <= set(e["dataset_overview"])
    for col in ("Membership_Type", "Traffic_Source", "Device_Type", "Payment_Method"):
        assert col in e["conversion_by_categories"]
    assert "Cart_Value_INR" in e["num_means_by_class"]
    # Threshold explorer: per-threshold confusion counts + curves + odds ratios
    assert all({"TN", "FP", "FN", "TP"} <= set(r) for r in m["threshold_sensitivity"])
    assert list(m["roc_curve"]["fpr"]) and list(m["roc_curve"]["tpr"])
    # Simulator: all inference inputs present
    for k in ("capper_bounds", "scaler", "onehot", "logistic_regression",
              "decision_threshold", "default_inputs", "feature_order"):
        assert k in a
    for col in a["onehot"]["feature_list"]:
        assert col in a["default_inputs"]


def test_report_pdf_generated():
    """Executive PDF report exists and is a non-empty PDF."""
    pdf = config.ROOT / "reports" / "ecommerce_purchase_prediction_report.pdf"
    assert pdf.exists()
    assert pdf.stat().st_size > 100_000  # figures included -> much larger than text-only
    assert pdf.read_bytes()[:4] == b"%PDF"

def test_notebook_executed_cleanly():
    """Notebook exists and contains no error outputs."""
    nb = config.ROOT / "notebooks" / "ecommerce_purchase_prediction.ipynb"
    assert nb.exists()
    data = json.loads(nb.read_text())
    for cell in data["cells"]:
        for o in cell.get("outputs", []):
            assert o.get("output_type") != "error"
