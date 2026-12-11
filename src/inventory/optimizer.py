"""Inventory planning: deterministic formulas applied to the ML demand forecast.

    Expected demand during lead time = sum of the daily forecasts until new stock arrives
    Safety stock   = z(service level) x daily forecast error x sqrt(lead time)
    Reorder point  = expected demand during lead time + safety stock
    Reorder amount = demand over (lead time + cover days) + safety stock - available stock,
                     raised to the minimum order quantity (or rounded up to full batches)
"""
from __future__ import annotations

import math
from statistics import NormalDist

import numpy as np
import pandas as pd

from config.settings import settings

NORMAL = NormalDist()
INTERVAL_Z = NORMAL.inv_cdf((1 + settings.interval_coverage) / 2)
MAX_DAYS = 999


def safety_stock(daily_error: float, lead_time: float, service_level: float) -> float:
    return NORMAL.inv_cdf(service_level) * daily_error * math.sqrt(max(lead_time, 0))


def reorder_quantity(available: float, target: float, minimum: int = 1, batch: int = 1) -> int:
    """Units to order to reach the target, respecting the minimum and the batch size."""
    need = target - available
    if need <= 0:
        return 0
    quantity = max(math.ceil(need), minimum)
    return math.ceil(quantity / batch) * batch


def days_of_stock(available: float, daily: np.ndarray) -> float:
    """Days until the stock runs out if demand follows the daily forecast."""
    if available <= 0:
        return 0.0
    cumulative = np.cumsum(daily)
    if len(daily) == 0 or cumulative[-1] <= 0:
        return float(MAX_DAYS)
    if available >= cumulative[-1]:  # lasts beyond the forecast: continue at the recent pace
        pace = max(daily[-30:].mean(), 1e-9)
        return float(min(MAX_DAYS, len(daily) + (available - cumulative[-1]) / pace))
    day = int(np.argmax(cumulative > available))
    before = cumulative[day - 1] if day else 0.0
    return float(day + (available - before) / daily[day])


def stockout_probability(available: float, demand: float, daily_error: float,
                         lead_time: float) -> float:
    """Chance that demand during the lead time exceeds the available stock."""
    spread = daily_error * math.sqrt(max(lead_time, 0))
    if spread <= 0:
        return float(available < demand)
    return 1 - NORMAL.cdf((available - demand) / spread)


def classify(available: float, days_left: float, lead_time: float, reorder_point: float) -> str:
    if available <= 0:
        return "Out of stock"
    if days_left < lead_time:
        return "Stockout risk"
    if available <= reorder_point:
        return "Reorder"
    if days_left > max(settings.overstock_days, lead_time * 2):
        return "Overstock"
    return "Healthy"


def plan_inventory(products: pd.DataFrame, inventory: pd.DataFrame, suppliers: pd.DataFrame,
                   forecasts: pd.DataFrame, sales: pd.DataFrame,
                   service_level: float | None = None) -> pd.DataFrame:
    """One row per product with stock position, risk and replenishment advice."""
    level = service_level or settings.service_level
    stock = inventory.groupby("product_id")[
        ["current_stock", "reserved_stock", "available_stock"]].sum()
    # When a product has several suppliers, plan with the cheapest one.
    best = suppliers.sort_values("supplier_cost").drop_duplicates("product_id").set_index("product_id")
    daily = {p: g.sort_values("forecast_date") for p, g in forecasts.groupby("product_id")}

    if len(sales):
        cutoff = sales["date"].max() - pd.Timedelta(days=365)
        year = sales[sales["date"] > cutoff]
        span = min(365, (sales["date"].max() - sales["date"].min()).days + 1)
        cogs = year.groupby("product_id")["cost"].sum() * 365 / span
    else:
        cogs = pd.Series(dtype=float)

    rows = []
    for p in products.itertuples():
        pid, buy = p.product_id, p.sourcing == "buy"
        supplier = best.loc[pid] if pid in best.index else None
        if buy and supplier is not None:
            lead, lead_source = int(supplier["lead_time"]), "supplier"
        else:
            lead, lead_source = int(p.lead_time_days), "product"
        lead = max(lead, 0)
        has_stock = pid in stock.index
        current, reserved, available = stock.loc[pid] if has_stock else (0, 0, 0)

        f = daily.get(pid)
        base = {
            "product_id": pid, "product_name": p.product_name, "category": p.category,
            "sourcing": p.sourcing, "current_stock": int(current), "reserved_stock": int(reserved),
            "available_stock": int(available), "lead_time": lead, "lead_time_source": lead_source,
            "inventory_value": max(current, 0) * p.unit_cost,
        }
        if f is None or not has_stock:
            rows.append(base | {"status": "No stock record" if not has_stock else "No forecast"})
            continue

        d = f["predicted_demand"].to_numpy()
        n = len(d)
        mean = d.mean()

        def demand(days: int) -> float:
            return float(d[:days].sum() + max(0, days - n) * mean)

        window = slice(0, max(1, min(lead, n)))
        error = float((f["upper_bound"] - f["lower_bound"]).to_numpy()[window].mean()
                      / (2 * INTERVAL_Z))
        lead_demand = demand(lead)
        safety = safety_stock(error, lead, level)
        rop = lead_demand + safety
        left = days_of_stock(available, d)
        status = classify(available, left, lead, rop)

        target = demand(lead + settings.order_cover_days) + safety
        quantity = 0
        if status in {"Out of stock", "Stockout risk", "Reorder"}:
            if buy:
                moq = int(supplier["minimum_order_quantity"]) if supplier is not None else 1
                quantity = reorder_quantity(available, target, minimum=moq)
            else:
                quantity = reorder_quantity(available, target, batch=max(1, p.min_batch_size))
        cost = float(supplier["supplier_cost"]) if buy and supplier is not None else p.unit_cost
        excess = (max(0.0, available - demand(settings.overstock_days) - safety)
                  if status == "Overstock" else 0.0)
        value = base["inventory_value"]
        rows.append(base | {
            "status": status, "daily_demand": mean, "demand_30d": demand(30),
            "demand_90d": demand(90), "lead_time_demand": lead_demand, "forecast_error": error,
            "safety_stock": safety, "reorder_point": rop, "days_left": left,
            "stockout_probability": stockout_probability(available, lead_demand, error, lead),
            "reorder_quantity": quantity, "order_value": quantity * cost,
            "replenish_by": "Purchase" if buy else "Production",
            "supplier_name": supplier["supplier_name"] if supplier is not None else None,
            "excess_units": excess, "excess_value": excess * p.unit_cost,
            "turnover": cogs.get(pid, 0.0) / value if value > 0 else float("nan"),
        })
    columns = ["product_id", "product_name", "category", "sourcing", "status", "current_stock",
               "reserved_stock", "available_stock", "lead_time", "lead_time_source",
               "inventory_value", "daily_demand", "demand_30d", "demand_90d", "lead_time_demand",
               "forecast_error", "safety_stock", "reorder_point", "days_left",
               "stockout_probability", "reorder_quantity", "order_value", "replenish_by",
               "supplier_name", "excess_units", "excess_value", "turnover"]
    out = pd.DataFrame(rows).reindex(columns=columns)
    for col in ("reorder_quantity", "order_value", "excess_units", "excess_value"):
        out[col] = out[col].astype(float).fillna(0.0)
    return out
