"""Tables about things only some datasets have: events, weather, promotions and deliveries."""
from __future__ import annotations

import pandas as pd


def delivery_by_mode(orders: pd.DataFrame) -> pd.DataFrame:
    """DataCo: delivery performance per shipping mode, cancelled shipments left out."""
    sent = orders[~orders["delivery_status"].str.lower().str.contains("cancel")]
    if sent.empty:
        return pd.DataFrame(columns=["shipping_mode", "order_lines", "late_pct", "days_scheduled",
                                     "days_actual"])
    g = sent.assign(late=sent["late"].astype(float)).groupby("shipping_mode")
    out = g.agg(order_lines=("late", "size"), late_pct=("late", "mean"),
                days_scheduled=("days_scheduled", "mean"), days_actual=("days_actual", "mean"))
    out["late_pct"] *= 100
    return out.sort_values("late_pct", ascending=False).reset_index()


def delivery_recommendations(by_mode: pd.DataFrame, limit: float = 50.0) -> list[dict]:
    """One recommendation for each shipping mode that is late more often than not."""
    return [{
        "product_id": f"shipping: {r.shipping_mode}", "product_name": r.shipping_mode,
        "category": "Delivery", "severity": "High", "type": "Late delivery",
        "problem": f"{r.late_pct:.0f}% of order lines arrive late.",
        "metrics": {"Order lines": f"{r.order_lines:,}", "Promised": f"{r.days_scheduled:.1f} days",
                    "Actual": f"{r.days_actual:.1f} days"},
        "action": "Promise a longer delivery time, or use a faster carrier for this shipping mode.",
        "reason": f"Delivery takes {r.days_actual:.1f} days on average, against "
                  f"{r.days_scheduled:.1f} promised.",
        "basis": "Business rule", "impact": 0.0}
        for r in by_mode.itertuples() if r.late_pct > limit]


def chain_share(sales: pd.DataFrame, totals: pd.DataFrame, start: pd.Timestamp,
                end: pd.Timestamp) -> dict | None:
    """Revenue of the products shown against the whole chain's, for the same days and categories.

    ``totals`` are the dataset's category totals, which cover every product. None when the
    dataset has no such totals.
    """
    cats = totals[totals["level"] == "category"]
    if cats.empty or sales.empty:
        return None
    same = cats[(cats["date"] >= start) & (cats["date"] <= end)
                & cats["key"].isin(sales["category"].unique())]
    chain, shown = float(same["revenue"].sum()), float(sales["revenue"].sum())
    if chain <= 0:
        return None
    return {"shown": shown, "chain": chain, "share": 100 * shown / chain}


def event_effect(totals: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """M5: units sold on event days against the same weekday in the four weeks either side."""
    daily = totals[totals["level"] == "store"].groupby("date")["units"].sum()
    special = set(events["date"])
    rows = []
    for event, g in events.groupby("event"):
        ratios = []
        for day in g["date"]:
            around = [day + pd.Timedelta(days=7 * k) for k in (-4, -3, -2, -1, 1, 2, 3, 4)]
            normal = daily.reindex([d for d in around if d not in special]).dropna()
            if day in daily.index and len(normal) and normal.mean() > 0:
                ratios.append(daily[day] / normal.mean() - 1)
        if ratios:
            rows.append({"event": event, "times_seen": len(ratios),
                         "effect_pct": sum(ratios) / len(ratios) * 100})
    out = pd.DataFrame(rows, columns=["event", "times_seen", "effect_pct"])
    return out.sort_values("effect_pct", ascending=False, ignore_index=True)


def average_sales_by(days: pd.DataFrame, column: str) -> pd.DataFrame:
    """Retail: average units per store, product and day for each value of a column."""
    out = days.groupby(column)["units_sold"].agg(average_units="mean", rows="size")
    return out.sort_values("average_units", ascending=False).reset_index()
