"""Model pipeline tests: metric bounds, leakage check, CV sanity."""
import numpy as np
import pytest
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_score, StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline

from src import config, data_loader, preprocess, train_evaluate


@pytest.fixture(scope="module")
def results():
    return train_evaluate.run_pipeline()


def _metric_bounds(m):
    for k in ("accuracy", "precision", "recall", "f1"):
        assert 0.0 <= m[k] <= 1.0
    assert m["roc_auc"] <= 1.0


def test_test_metrics_within_bounds(results):
    _metric_bounds({**results["test_default"], "roc_auc": results["roc"]["auc"]})
    assert 0.5 <= results["roc"]["auc"] <= 1.0
    assert 0.5 <= results["test_opt"]["f1"] <= 1.0


def test_cv_auc_beats_chance(results):
    best = results["best"]
    assert best["cv_roc_auc_mean"] > 0.5
    assert all(r["cv_roc_auc_mean"] > 0.4 for r in results["grid"])


def test_optimal_threshold_in_grid_band(results):
    assert 0.20 <= results["optimal_threshold"] <= 0.80


def test_confusion_matrix_counts_match_test_size(results, yte_n=2000):
    cm = results["confusion_opt"]
    total = sum(cm.values())
    assert total == yte_n
    assert cm["TP"] >= 0 and cm["FP"] >= 0


def test_no_feature_leakage(results):
    """Target-shuffled CV AUC must collapse to ~0.5 (model is not memorizing)."""
    from sklearn.linear_model import LogisticRegression
    df, _ = data_loader.load_and_audit()
    y_shuffled = df[config.TARGET].sample(frac=1, random_state=7).reset_index(drop=True)
    X = df.drop(columns=[config.ID_COL, config.TARGET])
    Xtr, _, ytr, _ = train_test_split(X, y_shuffled, test_size=0.2, stratify=y_shuffled,
                                      random_state=config.RANDOM_STATE)
    pipe = make_pipeline(preprocess.build_preprocessor(),
                         LogisticRegression(max_iter=1000, random_state=config.RANDOM_STATE))
    cv = StratifiedKFold(5, shuffle=True, random_state=config.RANDOM_STATE)
    auc = cross_val_score(pipe, Xtr, ytr, cv=cv, scoring="roc_auc").mean()
    assert auc < 0.65


def test_scaler_stats_computed_from_train_only(results):
    """Exported scaler means must exactly match train-split statistics (no test leakage)."""
    fitted = results["_fitted"]
    pre, Xtr = fitted["pre"], fitted["Xtr_df"]
    num = config.NUM_FEATURES
    capper = pre.named_transformers_["num"].named_steps["capper"]
    arr = Xtr[num].apply(lambda s: s.fillna(s.median())).to_numpy(float)
    for idx, col in enumerate(num):
        if col in capper.bounds_:
            lo, hi = capper.bounds_[col]
            arr[:, idx] = np.clip(arr[:, idx], lo, hi)
    assert np.allclose(arr.mean(axis=0),
                       pre.named_transformers_["num"].named_steps["scaler"].mean_, atol=1e-9)
