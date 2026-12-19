"""Preprocessing tests: no NaNs after pipeline, capping bounds respected, leak-free fit."""
import numpy as np
import pytest
from sklearn.model_selection import train_test_split

from src import config, data_loader, preprocess


@pytest.fixture(scope="module")
def fitted():
    df, _ = data_loader.load_and_audit()
    y = df[config.TARGET]
    X = df.drop(columns=[config.ID_COL, config.TARGET])
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y,
                                          random_state=config.RANDOM_STATE)
    pre = preprocess.build_preprocessor().fit(Xtr, ytr)
    return Xtr, Xte, ytr, pre


def test_no_nans_after_transform(fitted):
    Xtr, Xte, _, pre = fitted
    for arr in (pre.transform(Xtr), pre.transform(Xte)):
        assert not np.isnan(np.asarray(arr, dtype=float)).any()


def test_train_test_feature_dims_match(fitted):
    Xtr, Xte, _, pre = fitted
    assert pre.transform(Xtr).shape[1] == pre.transform(Xte).shape[1]
    assert pre.transform(Xtr).shape[0] == len(Xtr)


def test_capping_respects_train_bounds(fitted):
    """Transform of test data must not exceed fitted IQR bounds (no test leakage)."""
    _, Xte, _, pre = fitted
    bounds = pre.named_transformers_["num"].named_steps["capper"].bounds_
    arr = pre.transform(Xte)
    names = list(pre.get_feature_names_out())
    for col, (lo, hi) in bounds.items():
        # Check the capper stage on raw-scale data (bounds are pre-scaling).
        capper = pre.named_transformers_["num"].named_steps["capper"]
        nums = Xte[config.NUM_FEATURES].apply(lambda s: s.fillna(s.median())).to_numpy(float)
        out = np.asarray(capper.transform(nums), dtype=float)
        idx = config.NUM_FEATURES.index(col)
        assert out[:, idx].min() >= lo
        assert out[:, idx].max() <= hi


def test_capper_records_stats(fitted):
    _, _, _, pre = fitted
    stats = preprocess.capper_stats(pre)
    for col in config.CAPPED_FEATURES:
        assert col in stats
        assert stats[col]["rows_capped"] >= 0
        assert stats[col]["lower_bound"] < stats[col]["upper_bound"]


def test_numeric_scaled_unit_variance(fitted):
    Xtr, _, _, pre = fitted
    arr = pre.transform(Xtr)
    # First len(NUM_FEATURES) columns are the standardized numerics.
    num = arr[:, :len(config.NUM_FEATURES)]
    assert np.allclose(num.mean(axis=0), 0, atol=1e-9)
    assert np.allclose(num.std(axis=0, ddof=0), 1, atol=1e-9)


def test_onehot_unknown_category_ignored(fitted):
    """An unseen category at inference must not crash (handle_unknown='ignore')."""
    Xtr, _, _, pre = fitted
    weird = Xtr.iloc[[0]].copy()
    for c in config.CAT_FEATURES:
        weird[c] = "Nonexistent"
    arr = pre.transform(weird)
    assert arr.shape[1] == len(pre.get_feature_names_out())
    assert not np.isnan(np.asarray(arr, dtype=float)).any()
