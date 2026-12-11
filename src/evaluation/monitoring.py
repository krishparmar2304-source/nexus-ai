"""Model monitoring: data drift, and how past forecasts turned out."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.evaluation.metrics import compute_metrics
from src.features.engineering import cap_outliers

RECENT_DAYS = 60


def psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index. Under 0.10 is stable; over 0.25 is a large change."""
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:  # nearly constant: compare "same value" with "different value"
        edges = np.array([edges[0], np.nextafter(edges[0], np.inf), np.inf])
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(expected, edges)[0] / len(expected)
    a = np.histogram(actual, edges)[0] / len(actual)
    return _psi(e, a)


def psi_categories(expected: pd.Series, actual: pd.Series) -> float:
    keys = sorted(set(expected) | set(actual))
    e = expected.value_counts(normalize=True).reindex(keys, fill_value=0).to_numpy()
    a = actual.value_counts(normalize=True).reindex(keys, fill_value=0).to_numpy()
    return _psi(e, a)


def _psi(e: np.ndarray, a: np.ndarray) -> float:
    e, a = np.clip(e, 1e-4, None), np.clip(a, 1e-4, None)
    return float(((a - e) * np.log(a / e)).sum())


def rate(value: float) -> str:
    return "Stable" if value < .10 else "Moderate change" if value < .25 else "Large change"


def drift_report(sales: pd.DataFrame) -> pd.DataFrame:
    """Compare the last 60 days with the same 60 days a year earlier.

    Using the same season avoids mistaking normal seasonality for drift.
    """
    end = sales["date"].max()
    sales = sales.assign(quantity_sold=cap_outliers(sales))
    recent = sales[sales["date"] > end - pd.Timedelta(days=RECENT_DAYS)]
    shift = pd.Timedelta(days=364)
    reference = sales[(sales["date"] > end - shift - pd.Timedelta(days=RECENT_DAYS))
                      & (sales["date"] <= end - shift)]
    if len(reference) < 100 or len(recent) < 100:
        return pd.DataFrame(columns=["signal", "psi", "result"])
    rows = [("Units per transaction", psi(reference["quantity_sold"].to_numpy(),
                                          recent["quantity_sold"].to_numpy())),
            ("Discount", psi(reference["discount"].to_numpy(), recent["discount"].to_numpy()))]
    for col, label in (("product_id", "Product mix"), ("region", "Region mix"),
                       ("sales_channel", "Channel mix")):
        rows.append((label, psi_categories(reference[col], recent[col])))
    out = pd.DataFrame(rows, columns=["signal", "psi"])
    return out.assign(result=out["psi"].map(rate))


def realised_accuracy(all_forecasts: pd.DataFrame, sales: pd.DataFrame) -> pd.DataFrame:
    """For past runs: stored forecasts compared with the sales that then happened."""
    end = sales["date"].max()
    due = all_forecasts[all_forecasts["forecast_date"] <= end]
    if due.empty:
        return pd.DataFrame()
    actual = (sales.assign(q=cap_outliers(sales)).groupby(["product_id", "date"])["q"].sum()
              .rename("actual").reset_index())
    merged = due.merge(actual, how="left", left_on=["product_id", "forecast_date"],
                       right_on=["product_id", "date"])
    merged["actual"] = merged["actual"].fillna(0)
    rows = [{"run_id": run, "days_checked": g["forecast_date"].nunique(),
             **compute_metrics(g["actual"], g["predicted_demand"])}
            for run, g in merged.groupby("run_id")]
    return pd.DataFrame(rows)
