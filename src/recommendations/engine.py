"""Turn forecasts and plans into business recommendations.

Each recommendation says where it comes from:
    "ML forecast"          driven by a model prediction
    "Business rule"        driven by recorded data and a fixed rule only
    "ML forecast + rule"   a fixed rule applied to a model prediction
"""
from __future__ import annotations

import pandas as pd

from config.settings import money, settings
from src.features.engineering import cap_outliers

SEVERITIES = ["Critical", "High", "Medium", "Low"]
ML, RULE, BOTH = "ML forecast", "Business rule", "ML forecast + rule"
COLUMNS = ["product_id", "product_name", "category", "severity", "type", "problem", "metrics",
           "action", "reason", "basis", "impact"]


def _n(value: float) -> str:
    return f"{value:,.0f}"


def _worth(value: float) -> str:
    """' (₹1.20 L)', or nothing when the dataset has no costs to work it out from."""
    return f" ({money(value)})" if value > 0 else ""


def _monthly_units(sales: pd.DataFrame) -> pd.DataFrame:
    """Units per complete calendar month: rows are months, columns are products."""
    month = sales["date"].dt.to_period("M")
    table = sales.groupby([month, "product_id"])["quantity_sold"].sum().unstack()
    first, last = sales["date"].min(), sales["date"].max()
    if last != last + pd.offsets.MonthEnd(0):
        table = table.drop(index=last.to_period("M"))
    if first.day != 1 and first.to_period("M") in table.index:
        table = table.drop(index=first.to_period("M"))
    return table


def stock_rules(inv: pd.DataFrame, production: pd.DataFrame, price: pd.Series) -> list[dict]:
    out = []
    gap = production.set_index("product_id")["unmet_demand"] if len(production) else pd.Series(dtype=float)
    for r in inv.itertuples():
        base = {"product_id": r.product_id, "product_name": r.product_name, "category": r.category}
        if r.status in {"Out of stock", "Stockout risk"}:
            lost_units = max(0.0, r.lead_time_demand - max(r.available_stock, 0))
            lost = lost_units * price.get(r.product_id, 0)
            if r.replenish_by == "Purchase":
                action = (f"Order {_n(r.reorder_quantity)} units from {r.supplier_name or 'the supplier'} "
                          f"today{_worth(r.order_value)} and ask for faster delivery.")
            else:
                action = f"Put this product first in the production queue: make {_n(r.reorder_quantity)} units."
                if gap.get(r.product_id, 0) > 0:
                    action += " Capacity is too low, so also buy finished units from outside."
            out.append(base | {
                "severity": "Critical", "type": "Stockout risk",
                "problem": ("Stock has run out." if r.status == "Out of stock"
                            else "Stock will run out before new stock can arrive."),
                "metrics": {"Available stock": _n(r.available_stock),
                            "Stock lasts": f"{r.days_left:.0f} days",
                            "Lead time": f"{r.lead_time} days",
                            "Demand in lead time": _n(r.lead_time_demand)},
                "action": action,
                "reason": f"Forecast demand until new stock arrives is {_n(r.lead_time_demand)} units, "
                          f"but only {_n(r.available_stock)} are available. About "
                          f"{money(lost)} of sales is at risk.",
                "basis": BOTH, "impact": lost})
        elif r.status == "Reorder":
            verb = (f"Order {_n(r.reorder_quantity)} units from {r.supplier_name or 'the supplier'}"
                    if r.replenish_by == "Purchase" else f"Schedule production of {_n(r.reorder_quantity)} units")
            out.append(base | {
                "severity": "High", "type": "Reorder", "problem": "Stock has reached the reorder point.",
                "metrics": {"Available stock": _n(r.available_stock),
                            "Reorder point": _n(r.reorder_point),
                            "Safety stock": _n(r.safety_stock),
                            "Stockout chance": f"{r.stockout_probability:.0%}"},
                "action": f"{verb}{_worth(r.order_value)}.",
                "reason": f"Stock covers {r.days_left:.0f} days and replenishment takes {r.lead_time}. "
                          f"Below the reorder point, the risk of running out is higher than the "
                          f"{1 - settings.service_level:.0%} the company accepts.",
                "basis": BOTH, "impact": r.order_value})
        elif r.status == "Overstock" and r.excess_units >= 1:
            out.append(base | {
                "severity": "High" if r.excess_value >= 1_000_000 else "Medium", "type": "Overstock",
                "problem": "There is more stock than the next 90 days need.",
                "metrics": {"Available stock": _n(r.available_stock),
                            "90-day demand": _n(r.demand_90d),
                            "Excess units": _n(r.excess_units),
                            **({"Cash tied up": money(r.excess_value)} if r.excess_value > 0 else {})},
                "action": ("Pause production and consider a promotion." if r.sourcing == "make"
                           else "Stop reordering and consider a promotion."),
                "reason": f"Stock would last about {r.days_left:.0f} days. The forecast looks 90 days "
                          "ahead, so check whether a busy season follows before discounting.",
                "basis": BOTH, "impact": r.excess_value or 0.0})
    return out


def production_rules(plan: pd.DataFrame, price: pd.Series) -> list[dict]:
    out = []
    for r in plan.itertuples():
        base = {"product_id": r.product_id, "product_name": r.product_name, "category": r.category}
        if r.unmet_demand >= 1:
            value = r.unmet_demand * price.get(r.product_id, 0)
            out.append(base | {
                "severity": "Critical", "type": "Capacity shortfall",
                "problem": "Production capacity cannot meet the expected demand.",
                "metrics": {"Expected demand": _n(r.demand), "Available stock": _n(r.available_stock),
                            "Capacity": _n(r.capacity), "Unmet demand": _n(r.unmet_demand)},
                "action": f"Add overtime or outside manufacturing for about {_n(r.unmet_demand)} units.",
                "reason": f"Even at full capacity, {_n(r.unmet_demand)} units of forecast demand "
                          f"({money(value)} of sales) cannot be supplied.",
                "basis": BOTH, "impact": value})
        elif r.capacity_gap >= max(1, .1 * r.required):
            out.append(base | {
                "severity": "Medium", "type": "Thin buffer",
                "problem": "Demand can be met, but the target ending stock cannot.",
                "metrics": {"Required": _n(r.required), "Capacity": _n(r.capacity),
                            "Gap": _n(r.capacity_gap)},
                "action": "Run at full capacity and start the next plan early.",
                "reason": f"Capacity is {_n(r.capacity_gap)} units below what is needed to end the "
                          "plan with a safe level of stock.",
                "basis": BOTH, "impact": r.capacity_gap * price.get(r.product_id, 0)})
        elif r.run_rate > 0 and r.surplus_vs_run_rate > .25 * r.run_rate:
            out.append(base | {
                "severity": "Medium" if r.priority == "Hold" else "Low", "type": "Production surplus",
                "problem": "Production is running faster than needed.",
                "metrics": {"Recent pace": _n(r.run_rate), "Required": _n(r.required),
                            "Surplus": _n(r.surplus_vs_run_rate)},
                "action": f"Reduce production to about {_n(r.recommended)} units for this period.",
                "reason": f"At the pace of the last 8 weeks, {_n(r.surplus_vs_run_rate)} more units "
                          "would be made than the plan requires.",
                "basis": BOTH, "impact": r.surplus_vs_run_rate * r.unit_production_cost})
    return out


DIP = 0.7         # last 30 days below 70% of the normal level count as a dip
NORMAL_DAYS = 90  # the "normal level" is the 90 days before the last 30


def _normal_month(sales: pd.DataFrame, end: pd.Timestamp) -> tuple[pd.Series, dict]:
    """Per product: 30 days' worth of sales at the level of the 90 days before the last 30,
    and the share of days without sales (before, last 30 days)."""
    first = sales.groupby("product_id")["date"].min()
    daily = sales.groupby(["product_id", "date"])["quantity_sold"].sum()
    old = end - pd.Timedelta(days=30 + NORMAL_DAYS)
    normal, zeros = {}, {}
    for pid, s in daily.groupby(level=0):
        if first[pid] > old:  # too new to have a normal level
            continue
        s = s.droplevel(0).reindex(pd.date_range(old + pd.Timedelta(days=1), end), fill_value=0)
        prior, recent = s.iloc[:NORMAL_DAYS], s.iloc[NORMAL_DAYS:]
        normal[pid] = prior.mean() * 30
        zeros[pid] = (float((prior == 0).mean()), float((recent == 0).mean()))
    return pd.Series(normal, dtype=float), zeros


def _dip(p, before: float, after: float, normal: float, zeros: tuple[float, float]) -> dict:
    drop = (1 - before / normal) * 100
    more_zeros = zeros[1] > zeros[0] + 0.1
    metrics = {"Last 30 days": _n(before), "Normal 30 days": _n(normal), "Next 30 days": _n(after),
               "Days without sales": f"{zeros[1]:.0%} (normally {zeros[0]:.0%})"}
    return {
        "product_id": p.product_id, "product_name": p.product_name, "category": p.category,
        "severity": "Medium", "type": "Sales dip",
        "problem": f"Sales in the last 30 days were {drop:.0f}% below normal."
                   + (" The product went unsold on more days than usual." if more_zeros else ""),
        "metrics": metrics,
        "action": "Check whether the product was out of stock or unavailable before ordering more.",
        "reason": f"The forecast of {_n(after)} units is mostly a return to the normal level of about "
                  f"{_n(normal)} units, which is not new demand. Normal = the 90 days before the "
                  "last 30.",
        "basis": BOTH, "impact": 0.0}


def demand_rules(sales: pd.DataFrame, forecasts: pd.DataFrame, products: pd.DataFrame,
                 price: pd.Series) -> list[dict]:
    out, end = [], sales["date"].max()
    last30 = sales[sales["date"] > end - pd.Timedelta(days=30)].groupby("product_id")["quantity_sold"].sum()
    ly = sales[(sales["date"] > end - pd.Timedelta(days=364))
               & (sales["date"] <= end - pd.Timedelta(days=334))].groupby("product_id")["quantity_sold"].sum()
    start = forecasts["forecast_date"].min()
    next30 = (forecasts[forecasts["forecast_date"] < start + pd.Timedelta(days=30)]
              .groupby("product_id")["predicted_demand"].sum())
    ml_made = ~forecasts.groupby("product_id")["model_name"].first().str.contains("limited")
    normal30, zero_share = _normal_month(sales, end)
    for p in products.itertuples():
        before, after = last30.get(p.product_id, 0), next30.get(p.product_id)
        # Very small volumes give meaningless percentages.
        if after is None or before < 30 or not ml_made.get(p.product_id, False):
            continue
        normal = normal30.get(p.product_id, 0.0)
        if before < DIP * normal and after > before * (1 + settings.demand_change_pct / 100):
            # A forecast that only climbs back from a recent dip is not rising demand.
            out.append(_dip(p, before, after, normal, zero_share.get(p.product_id, (0.0, 0.0))))
            if after <= normal * (1 + settings.demand_change_pct / 100):
                continue
            before = normal  # rising only beyond the normal level counts
        change = (after / before - 1) * 100
        if abs(change) < settings.demand_change_pct:
            continue
        up = change > 0
        last_year = ly.get(p.product_id)
        metrics = {"Last 30 days": _n(before), "Next 30 days": _n(after), "Change": f"{change:+.0f}%"}
        if last_year:
            metrics["Same 30 days last year"] = _n(last_year)
        value = abs(after - before) * price.get(p.product_id, 0)
        supply = "production" if p.sourcing == "make" else "orders"
        out.append({
            "product_id": p.product_id, "product_name": p.product_name, "category": p.category,
            "severity": ("High" if change >= 40 else "Medium") if up else "Low",
            "type": "Demand rising" if up else "Demand falling",
            "problem": f"Demand is expected to {'rise' if up else 'fall'} by {abs(change):.0f}%.",
            "metrics": metrics,
            "action": f"{'Increase' if up else 'Reduce'} {supply} to match about {_n(after)} units "
                      "over the next 30 days.",
            "reason": f"The model forecasts {_n(after)} units, compared with {_n(before)} in the last "
                      "30 days, based on recent sales, season, weekday and festival patterns.",
            "basis": ML, "impact": value})
    return out


def performance_rules(sales: pd.DataFrame, products: pd.DataFrame, forecasts: pd.DataFrame) -> list[dict]:
    out, monthly = [], _monthly_units(sales)
    start = forecasts["forecast_date"].min()
    n30 = (forecasts[forecasts["forecast_date"] < start + pd.Timedelta(days=30)]
           .groupby("product_id")["predicted_demand"].sum())
    for p in products.itertuples():
        base = {"product_id": p.product_id, "product_name": p.product_name, "category": p.category}
        m = monthly[p.product_id].dropna() if p.product_id in monthly else pd.Series(dtype=float)

        # Falling three months in a row AND below last year, so normal seasons do not trigger it.
        if len(m) >= 16:
            last4, ly3 = m.iloc[-4:].to_numpy(), m.iloc[-15:-12].sum()
            falling = all(last4[i + 1] < last4[i] for i in range(3))
            yoy = (m.iloc[-3:].sum() / ly3 - 1) * 100 if ly3 else 0
            if falling and yoy < -5:
                out.append(base | {
                    "severity": "Medium", "type": "Declining sales",
                    "problem": "Sales have fallen for three months in a row.",
                    "metrics": {"Last four months": " → ".join(_n(v) for v in last4),
                                "Against last year": f"{yoy:+.0f}%"},
                    "action": "Investigate price, competitors and reviews; decide whether to revive it.",
                    "reason": "The drop is not just seasonal: sales are also below the same months "
                              "last year.",
                    "basis": RULE, "impact": abs(m.iloc[-3:].sum() - ly3) * p.unit_price})
            elif yoy <= -20:
                out.append(base | {
                    "severity": "Medium", "type": "Underperforming",
                    "problem": f"Sales are {abs(yoy):.0f}% below last year.",
                    "metrics": {"Last three months": _n(m.iloc[-3:].sum()),
                                "Same months last year": _n(ly3)},
                    "action": "Review the product's price and marketing, or plan to phase it out.",
                    "reason": "Comparing the same months removes seasonal effects, so this is a real "
                              "loss of demand.",
                    "basis": RULE, "impact": abs(m.iloc[-3:].sum() - ly3) * p.unit_price})

        margin = (p.unit_price - p.unit_cost) / p.unit_price * 100 if p.unit_price else 0
        if margin < settings.low_margin_pct:
            out.append(base | {
                "severity": "High" if margin <= 0 else "Low", "type": "Low margin",
                "problem": f"The margin at list price is only {margin:.0f}%.",
                "metrics": {"Price": money(p.unit_price), "Cost": money(p.unit_cost)},
                "action": "Negotiate costs or review the price.",
                "reason": f"This is below the {settings.low_margin_pct:.0f}% target, and discounts "
                          "reduce it further.",
                "basis": RULE, "impact": n30.get(p.product_id, 0) * max(
                    0, p.unit_price * settings.low_margin_pct / 100 - (p.unit_price - p.unit_cost))})

        history = sales[sales["product_id"] == p.product_id]["date"]
        days = (sales["date"].max() - history.min()).days + 1 if len(history) else 0
        if days < settings.min_history_days:
            out.append(base | {
                "severity": "Low", "type": "Limited history",
                "problem": "There is too little sales history for a reliable forecast.",
                "metrics": {"Days of history": str(days), "Needed": str(settings.min_history_days)},
                "action": "Check this product by hand each week until more data is collected.",
                "reason": "NEXUS uses a simple average for this product instead of machine learning."
                          if days >= settings.min_any_forecast_days
                          else "NEXUS makes no forecast for this product yet.",
                "basis": RULE, "impact": 0.0})
    return out


def generate(sales: pd.DataFrame, products: pd.DataFrame, forecasts: pd.DataFrame,
             inventory_plan: pd.DataFrame, production_plan: pd.DataFrame,
             prices: pd.Series) -> pd.DataFrame:
    """All recommendations, most severe first, then by money involved."""
    items = stock_rules(inventory_plan, production_plan, prices)
    items += production_rules(production_plan, prices)
    if len(sales) and len(forecasts):
        sales = sales.assign(quantity_sold=cap_outliers(sales))  # ignore typing errors
        items += demand_rules(sales, forecasts, products, prices)
        items += performance_rules(sales, products, forecasts)
    out = pd.DataFrame(items, columns=COLUMNS)
    # A paused overstock product needs no separate "slow production down" advice.
    overstocked = set(out.loc[out["type"] == "Overstock", "product_id"])
    out = out[~((out["type"] == "Production surplus") & out["product_id"].isin(overstocked))]
    out["impact"] = out["impact"].astype(float)
    rank = out["severity"].map({s: i for i, s in enumerate(SEVERITIES)})
    return (out.assign(rank=rank).sort_values(["rank", "impact"], ascending=[True, False])
            .drop(columns="rank").reset_index(drop=True))
