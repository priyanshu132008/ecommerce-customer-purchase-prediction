"""Leak-free preprocessing: imputation -> IQR capping -> scaling / one-hot encoding."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src import config


class IQRCapper(BaseEstimator, TransformerMixin):
    """Winsorize selected columns to [Q1 - 1.5*IQR, Q3 + 1.5*IQR] fitted on training data.

    Lives inside a full-numeric pipeline; only the columns listed in ``cols``
    (by position) are clipped, the rest pass through. Records pre/post-capping
    stats at fit time for the audit log.
    """

    def __init__(self, col_names: list[str], capped: list[str] | None = None):
        self.col_names = col_names
        self.capped = capped
        self.stats_: dict = {}

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        names = list(self.col_names)
        capped = set(self.capped or [])
        self.bounds_ = {}
        for idx, name in enumerate(names):
            if name not in capped:
                continue
            q1, q3 = np.percentile(X[:, idx], [25, 75])
            iqr = q3 - q1
            lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
            self.bounds_[name] = (float(lo), float(hi))
            col = X[:, idx]
            clipped = np.clip(col, lo, hi)
            n_capped = int((col != clipped).sum())
            self.stats_[name] = {
                "lower_bound": lo,
                "upper_bound": hi,
                "rows_capped": n_capped,
                "pct_rows_capped": round(100 * n_capped / len(col), 2),
                "pre_cap_max": float(col.max()),
                "post_cap_max": float(clipped.max()),
                "pre_cap_p99": float(np.percentile(col, 99)),
                "post_cap_p99": float(np.percentile(clipped, 99)),
            }
        return self

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.col_names, dtype=object)

    def transform(self, X):
        X = np.asarray(X, dtype=float).copy()
        for name, (lo, hi) in self.bounds_.items():
            idx = self.col_names.index(name)
            X[:, idx] = np.clip(X[:, idx], lo, hi)
        return X


def build_preprocessor() -> ColumnTransformer:
    num_steps: list = [
        ("imputer", SimpleImputer(strategy="median")),
        ("capper", IQRCapper(config.NUM_FEATURES, config.CAPPED_FEATURES)),
        ("scaler", StandardScaler()),
    ]
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer(
        [("num", Pipeline(num_steps), config.NUM_FEATURES),
         ("cat", cat_pipe, config.CAT_FEATURES)],
        verbose_feature_names_out=False,
    )


def get_feature_names(preprocessor: ColumnTransformer) -> list[str]:
    return list(preprocessor.get_feature_names_out())


def capper_stats(preprocessor: ColumnTransformer) -> dict:
    fitted = preprocessor.named_transformers_["num"].named_steps["capper"]
    return fitted.stats_
