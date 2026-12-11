"""Turn the stored product forecasts into category, overall and revenue views.

Category and overall forecasts are the sum of the product forecasts, so the three
levels always agree with each other. Their ranges come from the backtest errors
measured at that same level.
"""
from __future__ import annotations

import pandas as pd

from config.settings import settings
from src.evaluation.metrics import to_level, to_windows
from src.forecasting.intervals import apply_interval, fit_intervals, total_error_range

LEVELS = ("overall", "category", "product")
MIN_RANGE_WINDOWS = 10  # fewer past periods than this cannot support a range


def net_prices(sales: pd.DataFrame, days: int = 90) -> pd.Series:
    """Average price actually received per unit (after discounts), recent days."""
    recent = sales[sales["date"] > sales["date"].max() - pd.Timedelta(days=days)]

    def price(df: pd.DataFrame) -> pd.Series:
        g = df.groupby("product_id")[["revenue", "quantity_sold"]].sum()
        return g["revenue"] / g["quantity_sold"]

    return price(recent).combine_first(price(sales))


def add_keys(forecasts: pd.DataFrame, level: str, category: dict[str, str]) -> pd.Series:
    if level == "product":
        return forecasts["product_id"]
    if level == "category":
        return forecasts["product_id"].map(category)
    return pd.Series("All products", index=forecasts.index)


def daily_forecast(forecasts: pd.DataFrame, backtest: pd.DataFrame, champion: str, level: str,
                   key: str, category: dict[str, str]) -> pd.DataFrame:
    """Daily units for one product, category or the whole business: date, predicted, low, high."""
    f = forecasts[add_keys(forecasts, level, category) == key]
    out = f.groupby("forecast_date", as_index=False)[
        ["predicted_demand", "lower_bound", "upper_bound"]].sum()
    out.columns = ["date", "predicted", "low", "high"]
    if level != "product":
        errors = backtest[backtest["model_name"] == champion]
        if len(errors):
            intervals = fit_intervals(to_level(errors, level, category))
            out["low"], out["high"] = apply_interval(out["predicted"], key, intervals)
    return out


def horizon_totals(forecasts: pd.DataFrame, backtest: pd.DataFrame, champion: str, level: str,
                   category: dict[str, str], prices: pd.Series) -> pd.DataFrame:
    """Total units and revenue for the next 7, 30 and 90 days, with a likely range."""
    f = forecasts.assign(
        key=add_keys(forecasts, level, category),
        revenue=forecasts["predicted_demand"] * forecasts["product_id"].map(prices))
    start = forecasts["forecast_date"].min()
    errors = backtest[backtest["model_name"] == champion]
    errors = to_level(errors, level, category) if len(errors) else None
    rows = []
    for days in settings.horizons:
        part = f[f["forecast_date"] < start + pd.Timedelta(days=days)]
        low, high, n = total_error_range(to_windows(errors, days)) if errors is not None else (
            float("nan"), float("nan"), 0)
        if n < MIN_RANGE_WINDOWS:
            low = high = float("nan")
        for key, g in part.groupby("key"):
            units = g["predicted_demand"].sum()
            rows.append({"key": key, "days": days, "units": units,
                         "units_low": units * (1 + low), "units_high": units * (1 + high),
                         "revenue": g["revenue"].sum(), "range_windows": n})
    return pd.DataFrame(rows)
