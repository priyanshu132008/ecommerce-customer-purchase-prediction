"""Export verified JSON artifacts to dashboard/public/data/ (single source of truth)."""
from __future__ import annotations

import json

import numpy as np

from src import config, train_evaluate


def _clean(obj):
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, float) and (np.isnan(obj) if isinstance(obj, float) else False):
        return None
    if obj is np.nan:
        return None
    return obj


def export_artifacts(results) -> None:
    config.EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    fitted = results["_fitted"]
    pre, model, feat_names = fitted["pre"], fitted["model"], fitted["feat_names"]
    Xtr = fitted["Xtr_df"]

    scaler = pre.named_transformers_["num"].named_steps["scaler"]
    capper = pre.named_transformers_["num"].named_steps["capper"]
    enc = pre.named_transformers_["cat"].named_steps["encoder"]

    # Exact parity support: per-feature default medians/modes + one-hot category lists
    default_inputs = {}
    for i, col in enumerate(config.NUM_FEATURES):
        default_inputs[col] = _clean(float(Xtr[col].median()))
    for col in config.CAT_FEATURES:
        default_inputs[col] = str(Xtr[col].mode(dropna=True).iloc[0])

    artifacts = {
        "generated_by": "src/export_artifacts.py",
        "target": {"column": config.TARGET, "1": "Purchase", "0": "No Purchase"},
        "feature_order": feat_names,
        "numeric_features": config.NUM_FEATURES,
        "capped_features": config.CAPPED_FEATURES,
        "capper_bounds": capper.bounds_,
        "scaler": {
            "feature_list": config.NUM_FEATURES,
            "mean": _clean(scaler.mean_.tolist()),
            "scale": _clean(scaler.scale_.tolist()),
        },
        "onehot": {
            "feature_list": config.CAT_FEATURES,
            "categories": {
                col: [None if str(v) == "nan" else str(v) for v in cats]
                for col, cats in zip(config.CAT_FEATURES, enc.categories_)
            },
        },
        "logistic_regression": {
            "coefficients": [float(c) for c in model.coef_[0]],
            "intercept": float(model.intercept_[0]),
            "best_C": results["best"]["C"],
            "best_class_weight": results["best"]["class_weight"],
        },
        "decision_threshold": {
            "optimal_f1": results["optimal_threshold"],
            "default": 0.5,
        },
        "default_inputs": default_inputs,
    }
    (config.EXPORT_DIR / "model_artifacts.json").write_text(json.dumps(_clean(artifacts), indent=2))

    metrics = {
        "cv_grid": results["grid"],
        "best_params": results["best"],
        "test_metrics_default_threshold": results["test_default"],
        "test_metrics_optimal_threshold": results["test_opt"],
        "optimal_threshold": results["optimal_threshold"],
        "confusion_matrix_optimal": results["confusion_opt"],
        "confusion_matrix_default": results["confusion_default"],
        "threshold_sensitivity": results["threshold_table"],
        "roc_curve": results["roc"],
        "pr_curve": results["pr"],
        "coefficients_odds_ratios": results["coef_table"],
    }
    (config.EXPORT_DIR / "model_metrics.json").write_text(json.dumps(_clean(metrics), indent=2))

    (config.EXPORT_DIR / "eda_summary.json").write_text(json.dumps(_clean(results["eda"]), indent=2))
    print(f"Exported 3 JSON files to {config.EXPORT_DIR}")


def main():
    results = preprocess_or_load()
    export_artifacts(results)


def preprocess_or_load():
    return train_evaluate.main()


if __name__ == "__main__":
    main()
