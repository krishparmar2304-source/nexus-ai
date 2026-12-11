"""Production planning for the products the company makes itself.

    Required production = forecast demand + desired ending stock - available stock

The recommendation is rounded up to full batches and never exceeds capacity.
"""
from __future__ import annotations

import math

import pandas as pd

from config.settings import settings

RECENT_WEEKS = 8  # capacity and run-rate are measured over the last 8 weeks


def required_production(demand: float, ending_stock: float, available: float) -> float:
    return max(0.0, demand + ending_stock - available)


def recommended_production(required: float, capacity: float | None, batch: int) -> int:
    """Full batches covering the requirement, within capacity (None = unknown)."""
    batch = max(1, int(batch))
    quantity = math.ceil(required / batch) * batch
    if capacity is not None:
        quantity = min(quantity, math.floor(max(capacity, 0) / batch) * batch)
    return int(quantity)


def plan_production(products: pd.DataFrame, inventory_plan: pd.DataFrame,
                    production: pd.DataFrame, forecasts: pd.DataFrame,
                    horizon: int = 30,
                    weekly_capacity: dict[str, float] | None = None) -> pd.DataFrame:
    """One row per manufactured product, most urgent first.

    ``weekly_capacity`` gives assumed capacities when there are no production records.
    """
    stock = inventory_plan.set_index("product_id")
    recent = pd.DataFrame(columns=production.columns)
    if len(production):
        cutoff = production["production_date"].max() - pd.Timedelta(weeks=RECENT_WEEKS)
        recent = production[production["production_date"] > cutoff]

    rows = []
    for p in products[products["sourcing"] == "make"].itertuples():
        pid = p.product_id
        f = forecasts[forecasts["product_id"] == pid].sort_values("forecast_date")
        if f.empty or pid not in stock.index or pd.isna(stock.at[pid, "days_left"]):
            continue
        s = stock.loc[pid]
        demand = float(f["predicted_demand"].head(horizon).sum())
        # Aim to end with safety stock plus two weeks of the demand that follows the plan.
        later = f["predicted_demand"].iloc[horizon : horizon + settings.ending_cover_days]
        pace = later.mean() if len(later) else f["predicted_demand"].tail(30).mean()
        ending = float(s["safety_stock"] + pace * settings.ending_cover_days)
        required = required_production(demand, ending, s["available_stock"])

        runs = recent[recent["product_id"] == pid]
        weeks = horizon / 7
        capacity = float(runs["production_capacity"].sum() / RECENT_WEEKS * weeks) if len(runs) else None
        if weekly_capacity is not None:
            capacity = float(weekly_capacity.get(pid, 0.0) * weeks)
        planned = float(runs["units_produced"].sum() / RECENT_WEEKS * weeks) if len(runs) else 0.0

        recommended = recommended_production(required, capacity, p.min_batch_size)
        unmet = max(0.0, demand - max(s["available_stock"], 0) - recommended)
        gap = max(0.0, required - recommended)
        if unmet > 0 or s["days_left"] < s["lead_time"]:
            priority = "Urgent"
        elif required > planned:
            priority = "High"
        elif required > 0:
            priority = "Normal"
        else:
            priority = "Hold"
        rows.append({
            "product_id": pid, "product_name": p.product_name, "category": p.category,
            "priority": priority, "demand": demand, "available_stock": int(s["available_stock"]),
            "ending_stock_target": ending, "required": required, "capacity": capacity,
            "recommended": recommended, "run_rate": planned, "capacity_gap": gap,
            "unmet_demand": unmet, "shortfall_vs_run_rate": max(0.0, required - planned),
            "surplus_vs_run_rate": max(0.0, planned - required),
            "utilisation": recommended / capacity if capacity else float("nan"),
            "batch_size": p.min_batch_size, "days_left": s["days_left"],
            "unit_production_cost": p.production_cost,
            "production_cost": recommended * p.production_cost,
        })
    columns = ["product_id", "product_name", "category", "priority", "demand", "available_stock",
               "ending_stock_target", "required", "capacity", "recommended", "run_rate",
               "capacity_gap", "unmet_demand", "shortfall_vs_run_rate", "surplus_vs_run_rate",
               "utilisation", "batch_size", "days_left", "unit_production_cost",
               "production_cost"]
    plan = pd.DataFrame(rows, columns=columns)
    plan["capacity"] = plan["capacity"].astype(float)
    order = {"Urgent": 0, "High": 1, "Normal": 2, "Hold": 3}
    return plan.sort_values(["priority", "days_left"],
                            key=lambda c: c.map(order) if c.name == "priority" else c,
                            ignore_index=True)
