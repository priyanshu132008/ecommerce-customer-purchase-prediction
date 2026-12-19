"""Train/evaluate Logistic Regression: 5-fold CV grid search, threshold analysis, figures."""
from __future__ import annotations

import json
import warnings

warnings.filterwarnings("ignore")  # sklearn C-deprecation + exp overflow in client parity

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

from src import config, data_loader, preprocess

# Palette (validated, light surface only — figures are static PNGs)
BLUE, ORANGE, TEXT, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e5e5e5"
plt.rcParams.update({
    "figure.dpi": 150, "font.size": 9, "axes.edgecolor": MUTED,
    "axes.labelcolor": TEXT, "text.color": TEXT, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
})
np.set_printoptions(suppress=True)


def tune_and_fit(Xtr, ytr):
    """5-fold StratifiedKFold grid over C x class_weight; refit best on full train."""
    cv = StratifiedKFold(n_splits=config.N_CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)
    grid = []
    for c in config.C_GRID:
        for cw in config.CLASS_WEIGHTS:
            model = LogisticRegression(C=c, class_weight=cw, max_iter=1000,
                                       random_state=config.RANDOM_STATE)
            auc = cross_val_score(model, Xtr, ytr, cv=cv, scoring="roc_auc")
            f1 = cross_val_score(model, Xtr, ytr, cv=cv, scoring="f1")
            row = {"C": c, "class_weight": cw or "None",
                   "cv_roc_auc_mean": round(float(auc.mean()), 4),
                   "cv_roc_auc_std": round(float(auc.std()), 4),
                   "cv_f1_mean": round(float(f1.mean()), 4),
                   "cv_f1_std": round(float(f1.std()), 4)}
            grid.append(row)
    best = max(grid, key=lambda r: (r["cv_roc_auc_mean"], r["cv_f1_mean"]))
    final = LogisticRegression(C=best["C"], max_iter=1000,
                               class_weight=None if best["class_weight"] == "None" else "balanced",
                               random_state=config.RANDOM_STATE).fit(Xtr, ytr)
    return grid, best, final


def metrics_at(y_true, p, thr):
    yhat = (p >= thr).astype(int)
    return {
        "threshold": round(float(thr), 3),
        "accuracy": round(float(accuracy_score(y_true, yhat)), 4),
        "precision": round(float(precision_score(y_true, yhat, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, yhat)), 4),
        "f1": round(float(f1_score(y_true, yhat)), 4),
    }


def confusion_counts(y_true, yhat):
    cm = confusion_matrix(y_true, yhat)
    return {"TN": int(cm[0, 0]), "FP": int(cm[0, 1]),
            "FN": int(cm[1, 0]), "TP": int(cm[1, 1])}


def optimal_threshold(y_true, p):
    precision, recall, thresholds = precision_recall_curve(y_true, p)
    f1 = 2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1] + 1e-12)
    return float(thresholds[int(np.argmax(f1))])


def run_pipeline():
    # ---- Load & split ----
    df, audit = data_loader.load_and_audit()
    dfa = df.drop(columns=[config.ID_COL])
    y = dfa.pop(config.TARGET)
    Xtr, Xte, ytr, yte = train_test_split(
        dfa, y, test_size=config.TEST_SIZE, stratify=y, random_state=config.RANDOM_STATE)

    # ---- Preprocess (fitted strictly on train) ----
    pre = preprocess.build_preprocessor().fit(Xtr, ytr)
    Xtr_t = pre.transform(Xtr)
    Xte_t = pre.transform(Xte)
    feat_names = preprocess.get_feature_names(pre)
    cap_stats = preprocess.capper_stats(pre)

    # ---- Model ----
    grid, best, model = tune_and_fit(Xtr_t, ytr)
    p_test = model.predict_proba(Xte_t)[:, 1]
    p_train = model.predict_proba(Xtr_t)[:, 1]
    auc_test = float(roc_auc_score(yte, p_test))
    thr_opt = optimal_threshold(ytr, p_train)  # tuned on train, not test

    test_default = metrics_at(yte, p_test, 0.50)
    test_opt = metrics_at(yte, p_test, thr_opt)
    cm_opt = confusion_counts(yte, (p_test >= thr_opt).astype(int))
    cm_default = confusion_counts(yte, (p_test >= 0.5).astype(int))

    threshold_table = [metrics_at(yte, p_test, t) for t in config.THRESHOLD_GRID]
    for row, t in zip(threshold_table, config.THRESHOLD_GRID):
        row.update(confusion_counts(yte, (p_test >= t).astype(int)))

    fpr, tpr, _ = roc_curve(yte, p_test)
    precision_curve, recall_curve, pr_thresholds = precision_recall_curve(yte, p_test)
    pr_f1 = 2 * precision_curve[:-1] * recall_curve[:-1] / (precision_curve[:-1] + recall_curve[:-1] + 1e-12)

    # ---- Coefficients & odds ratios ----
    coef = model.coef_[0]
    # Approximate SE via Fisher information (diagonal), on transformed train design.
    w = p_train * (1 - p_train)
    Xd = np.hstack([np.ones((len(Xtr_t), 1)), Xtr_t])
    se = np.sqrt(np.diag(np.linalg.pinv(Xd.T @ (Xd * w[:, None]))))
    coef_table = [
        {"feature": n, "coefficient": round(float(b), 4),
         "odds_ratio": round(float(np.exp(b)), 3),
         "abs_coef": abs(float(b))}
        for n, b in zip(feat_names, coef)
    ]
    coef_table.sort(key=lambda r: r["abs_coef"], reverse=True)
    for r in coef_table:
        r.pop("abs_coef")

    # ---- EDA aggregates ----
    eda = {
        "dataset_overview": {
            "rows": audit["rows"], "columns": audit["columns"],
            "duplicate_rows": audit["duplicate_rows"],
            "total_missing_values": audit["total_missing_cells"],
            "missing_by_column": audit["missing_values"],
            "purchase_customers": audit["class_distribution"]["1_purchase"],
            "non_purchase_customers": audit["class_distribution"]["0_no_purchase"],
            "conversion_rate": audit["conversion_rate"],
        },
        "conversion_by_categories": {
            col: {
                str(val): {
                    "customers": int(n), "conversion_rate": round(float(sub.mean()), 4),
                }
                for val, sub in df.groupby(col, dropna=False)[config.TARGET]
                for n in [len(sub)]
            }
            for col in config.CAT_FEATURES
        },
        "num_means_by_class": {
            col: {
                "mean_no_purchase": round(float(df.loc[df[config.TARGET] == 0, col].mean()), 3),
                "mean_purchase": round(float(df.loc[df[config.TARGET] == 1, col].mean()), 3),
            }
            for col in config.NUM_FEATURES
        },
        "outlier_capping": cap_stats,
    }
    mi = mutual_info_classif(Xtr_t, ytr, random_state=config.RANDOM_STATE)
    eda["top_mutual_information"] = [
        {"feature": n, "score": round(float(s), 4)}
        for n, s in sorted(zip(feat_names, mi), key=lambda t: -t[1])[:8]
    ]

    # ---- Figures ----
    figs = make_figures(df, pre, grid, best, fpr, tpr, auc_test,
                        precision_curve, recall_curve, cm_opt, coef, feat_names)

    return {
        "audit": audit, "grid": grid, "best": best,
        "test_default": test_default, "test_opt": test_opt,
        "optimal_threshold": round(thr_opt, 3),
        "confusion_opt": cm_opt, "confusion_default": cm_default,
        "threshold_table": threshold_table,
        "roc": {"fpr": [round(v, 4) for v in fpr], "tpr": [round(v, 4) for v in tpr],
                "auc": round(auc_test, 4)},
        "pr": {"precision": [round(v, 4) for v in precision_curve],
               "recall": [round(v, 4) for v in recall_curve],
               "thresholds": [round(v, 4) for v in pr_thresholds],
               "f1_optimal": round(float(np.nanmax(pr_f1)), 4)},
        "coef_table": coef_table,
        "eda": eda,
        "_fitted": {"pre": pre, "model": model, "feat_names": feat_names,
                    "Xtr_df": Xtr, "Xte_df": Xte, "ytr": ytr, "yte": yte,
                    "p_test": p_test, "p_train": p_train, "figures": figs},
    }


# ---- Figure helpers ----

def _labels(ax):
    ax.set_xlabel(ax.get_xlabel(), fontsize=9)
    ax.tick_params(length=0)


def make_figures(df, pre, grid, best, fpr, tpr, auc_test, prec, rec,
                 cm, coef, feat_names):
    out = {}
    fig_dir = config.FIGURES_DIR
    fig_dir.mkdir(parents=True, exist_ok=True)

    # 1. EDA overview: conversion by membership / traffic / device + class balance
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.4))
    specs = [("Membership_Type", axes[0, 0]), ("Traffic_Source", axes[0, 1]),
             ("Device_Type", axes[1, 0])]
    for col, ax in specs:
        rate = df.groupby(col, dropna=False)[config.TARGET].mean()
        ax.bar([str(i) for i in rate.index], rate.values, color=BLUE, width=0.6)
        ax.set_ylim(0, 1)
        ax.set_ylabel("conversion rate")
        ax.set_title(f"Conversion rate by {col.replace('_', ' ')}", loc="left")
        ax.set_axisbelow(True)
        ax.bar_label(ax.containers[0], fmt="%.2f", padding=2, fontsize=7, color=TEXT)
        _labels(ax)
    ax2 = axes[1, 1]
    counts = df[config.TARGET].value_counts()
    ax2.bar(["No Purchase", "Purchase"], [counts.get(0, 0), counts.get(1, 0)],
            color=[ORANGE, BLUE], width=0.6)
    ax2.set_title("Class balance (target)", loc="left")
    ax2.set_axisbelow(True)
    ax2.bar_label(ax2.containers[0], fmt="%.0f", padding=2, fontsize=8, color=TEXT)
    _labels(ax2)
    fig.suptitle("EDA overview — E-Commerce purchase dataset", fontsize=11, x=0.02, ha="left")
    fig.tight_layout()
    fig.savefig(fig_dir / config.FIGURES["eda"], bbox_inches="tight")
    plt.close(fig)
    out["eda"] = fig_dir / config.FIGURES["eda"]

    # 2. ROC + PR curves
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.4))
    ax1.plot(fpr, tpr, color=BLUE, lw=2, label=f"ROC-AUC = {auc_test:.3f}")
    ax1.plot([0, 1], [0, 1], color=MUTED, lw=1, ls="--", label="Chance")
    ax1.set_xlabel("False positive rate"); ax1.set_ylabel("True positive rate")
    ax1.set_title("ROC curve (test set)", loc="left")
    ax1.legend(frameon=False)
    baseline = float(df[config.TARGET].mean())
    ax2.plot(rec, prec, color=BLUE, lw=2, label="Precision-Recall")
    ax2.plot([0, 1], [baseline, baseline], color=MUTED, lw=1, ls="--", label="Baseline")
    ax2.set_xlabel("Recall"); ax2.set_ylabel("Precision")
    ax2.set_title("Precision-Recall curve (test set)", loc="left")
    ax2.legend(frameon=False)
    for ax in (ax1, ax2):
        ax.set_axisbelow(True); _labels(ax)
    fig.tight_layout()
    fig.savefig(fig_dir / config.FIGURES["curves"], bbox_inches="tight")
    plt.close(fig)
    out["curves"] = fig_dir / config.FIGURES["curves"]

    # 3. Confusion matrix (optimal threshold)
    fig, ax = plt.subplots(figsize=(4.6, 4))
    m = np.array([[cm["TN"], cm["FP"]], [cm["FN"], cm["TP"]]], dtype=float)
    vmax = m.max()
    im = ax.imshow(m, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#ffffff", BLUE]))
    for (i, j), v in np.ndenumerate(m):
        ax.text(j, i, f"{int(v)}", ha="center", va="center",
                color="#ffffff" if v > 0.55 * vmax else TEXT, fontsize=13)
    ax.set_xticks([0, 1], labels=["Predicted: No", "Predicted: Yes"])
    ax.set_yticks([0, 1], labels=["Actual: No", "Actual: Yes"])
    ax.set_title("Confusion matrix — test set (optimal threshold)", loc="left")
    ax.grid(False); ax.tick_params(length=0)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(fig_dir / config.FIGURES["cm"], bbox_inches="tight")
    plt.close(fig)
    out["cm"] = fig_dir / config.FIGURES["cm"]

    # 4. Odds ratios (top |coef|, log scale, blue = positive, orange = negative)
    top = sorted(zip(feat_names, coef), key=lambda t: abs(t[1]))[-12:]
    names = [n for n, _ in top]
    vals = [np.exp(c) for _, c in top]
    colors = [BLUE if c > 0 else ORANGE for _, c in top]
    fig, ax = plt.subplots(figsize=(8.4, 5.2))
    ax.barh(names, vals, color=colors, height=0.62)
    ax.axvline(1, color=MUTED, lw=1)
    ax.set_xscale("log")
    ax.set_xlabel("Odds ratio, log scale")
    ax.set_title("Odds ratios — purchase drivers (blue = higher odds, orange = lower)",
                 loc="left", fontsize=10)
    ax.set_axisbelow(True); ax.tick_params(length=0)
    fig.tight_layout()
    fig.savefig(fig_dir / config.FIGURES["odds"], bbox_inches="tight")
    plt.close(fig)
    out["odds"] = fig_dir / config.FIGURES["odds"]
    return out


def main():
    warnings.filterwarnings("ignore")
    results = run_pipeline()
    print(json.dumps({
        "best_params": results["best"],
        "test_default": results["test_default"],
        "test_optimal": results["test_opt"],
        "optimal_threshold": results["optimal_threshold"],
        "confusion": results["confusion_opt"],
        "top_drivers": results["coef_table"][:5],
    }, indent=2))
    return results


if __name__ == "__main__":
    main()
