"""Production planning SIMULATION for datasets without production records.

Nothing here is recorded data except the stock, when the dataset has any. Capacity, batch
size, lead time and opening stock are assumptions that the user can change.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from src.inventory.optimizer import plan_inventory
from src.production.planner import plan_production

RECENT_DAYS = 90


@dataclass(frozen=True)
class Assumptions:
    capacity_pct: int = 110     # daily capacity, as a share of recent average daily sales
    batch_size: int = 50
    lead_time: int = 7          # days
    opening_days: int = 14      # opening stock, in days of forecast demand (no stock data)


def recent_daily_sales(sales: pd.DataFrame) -> pd.Series:
    start = sales["date"].max() - pd.Timedelta(days=RECENT_DAYS)
    recent = sales[sales["date"] > start]
    return recent.groupby("product_id")["quantity_sold"].sum() / RECENT_DAYS


def opening_stock(forecasts: pd.DataFrame, days: int) -> pd.DataFrame:
    """Assumed stock: enough for this many days of average forecast demand."""
    units = (forecasts.groupby("product_id")["predicted_demand"].mean() * days).round().astype(int)
    return pd.DataFrame({"product_id": units.index, "current_stock": units.to_numpy(),
                         "reserved_stock": 0, "available_stock": units.to_numpy(),
                         "warehouse_location": "Assumed"})


def simulate(products: pd.DataFrame, forecasts: pd.DataFrame, sales: pd.DataFrame,
             inventory: pd.DataFrame, suppliers: pd.DataFrame, production: pd.DataFrame,
             assumed: Assumptions, horizon: int, service_level: float) -> pd.DataFrame:
    """A production plan as if every product were made in-house."""
    made = products.assign(sourcing="make", lead_time_days=assumed.lead_time,
                           min_batch_size=assumed.batch_size)
    stock = inventory if len(inventory) else opening_stock(forecasts, assumed.opening_days)
    plan = plan_inventory(made, stock, suppliers, forecasts, sales, service_level)
    capacity = recent_daily_sales(sales) * 7 * assumed.capacity_pct / 100
    return plan_production(made, plan, production, forecasts, horizon,
                           weekly_capacity=capacity.to_dict())
