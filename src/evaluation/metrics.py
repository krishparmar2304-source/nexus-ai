"""Forecast error metrics."""
from __future__ import annotations

import numpy as np
import pandas as pd


def compute_metrics(actual, predicted) -> dict:
    """MAE, RMSE, WAPE, MAPE and bias.

    WAPE (total error / total demand) is the main metric. MAPE is reported only when
    at least 80 % of the actual values are above zero: it divides by the actual value,
    so it is undefined at zero.
    """
    a, p = np.asarray(actual, dtype=float), np.asarray(predicted, dtype=float)
    if len(a) == 0:
        raise ValueError("Cannot compute metrics without any data points.")
    error, positive, total = p - a, a > 0, np.abs(a).sum()
    return {
        "mae": float(np.abs(error).mean()),
        "rmse": float(np.sqrt((error ** 2).mean())),
        "wape": float(np.abs(error).sum() / total * 100) if total else float("nan"),
        "mape": (float((np.abs(error[positive]) / a[positive]).mean() * 100)
                 if positive.mean() >= .8 else None),
        "bias": float(error.sum() / total * 100) if total else float("nan"),
        "n_points": len(a),
    }


def to_level(bt: pd.DataFrame, level: str, category: dict[str, str]) -> pd.DataFrame:
    """Add a 'key' column and sum predictions to product, category or overall level."""
    if level == "product":
        key = bt["product_id"]
    elif level == "category":
        key = bt["product_id"].map(category)
    else:
        key = pd.Series("All products", index=bt.index)
    return (bt.assign(key=key).groupby(["key", "origin", "date"], as_index=False)
            [["actual", "predicted"]].sum())


def to_windows(df: pd.DataFrame, days: int) -> pd.DataFrame:
    """Totals over consecutive, non-overlapping windows of ``days`` days."""
    block = ((df["date"] - df["origin"]).dt.days - 1) // days
    grouped = df.assign(block=block).groupby(["key", "origin", "block"])
    out = grouped[["actual", "predicted"]].sum()
    return out[grouped.size() == days].reset_index()


def metrics_table(backtest: pd.DataFrame, category: dict[str, str],
                  windows=(1, 7, 30, 90)) -> pd.DataFrame:
    """Metrics for every model x split x level x window."""
    rows = []
    for (model, split), bt in backtest.groupby(["model_name", "split"]):
        for level in ("product", "category", "overall"):
            data = to_level(bt, level, category)
            for days in windows:
                d = data if days == 1 else to_windows(data, days)
                if len(d):
                    rows.append({"model_name": model, "split": split, "level": level,
                                 "window_days": days,
                                 **compute_metrics(d["actual"], d["predicted"])})
    return pd.DataFrame(rows)
