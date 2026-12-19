"""Load the raw dataset, normalize the target, and produce a structured audit."""
from __future__ import annotations

import pandas as pd

from src import config


def load_raw(path=None) -> pd.DataFrame:
    path = path or config.find_dataset()
    df = pd.read_csv(path) if path.suffix.lower() == ".csv" else pd.read_excel(path)
    if df[config.TARGET].dtype == object:  # normalize e.g. "Yes"/"No" targets
        df[config.TARGET] = (
            df[config.TARGET]
            .astype(str)
            .str.strip()
            .str.lower()
            .map({"1": 1, "yes": 1, "true": 1, "purchased": 1, "0": 0, "no": 0, "false": 0})
        )
    df[config.TARGET] = pd.to_numeric(df[config.TARGET], errors="coerce").astype(int)
    return df


def audit(df: pd.DataFrame) -> dict:
    """Row/column/missing/duplicate/class-balance summary."""
    y = df[config.TARGET]
    missing = df.isna().sum()
    return {
        "source_file": config.find_dataset().name,
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "column_names": list(df.columns),
        "dtypes": {c: str(t) for c, t in df.dtypes.items()},
        "duplicate_rows": int(df.duplicated().sum()),
        "missing_values": {
            c: {"count": int(n), "pct": round(100 * n / len(df), 2)}
            for c, n in missing[missing > 0].items()
        },
        "total_missing_cells": int(missing.sum()),
        "class_distribution": {
            "0_no_purchase": int((y == 0).sum()),
            "1_purchase": int((y == 1).sum()),
        },
        "conversion_rate": round(float(y.mean()), 4),
    }


def load_and_audit(path=None) -> tuple[pd.DataFrame, dict]:
    df = load_raw(path)
    return df, audit(df)


if __name__ == "__main__":
    frame, report = load_and_audit()
    import json

    print(json.dumps(report, indent=2))
