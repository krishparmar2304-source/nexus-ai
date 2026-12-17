"""Page 1: Executive overview."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from config.settings import money, settings
from config.sources import active
from dashboard import common, datasets
from src.eda import analysis, charts
from src.features.engineering import cap_outliers


def _delta(now: float, before: float) -> str | None:
    return f"{(now / before - 1) * 100:+.1f}% in a year" if before else None


def render() -> None:
    d = common.require()
    common.header("Executive overview", d)
    sales, scoped, start, end, ids = common.filters(d, "overview")
    datasets.product_scope(d, sales, start, end)
    inv, _, recs = common.plans()
    inv, recs = inv[inv["product_id"].isin(ids)], recs[
        recs["product_id"].isin(ids) | (recs["category"] == "Delivery")]

    now = analysis.kpis(sales)
    before_sales = analysis.previous_period(scoped, start, end)
    before = analysis.kpis(before_sales) if len(before_sales) else {}

    forecast = d.forecasts[d.forecasts["product_id"].isin(ids)]
    first = d.forecasts["forecast_date"].min()
    horizon = settings.main_horizon
    next30 = forecast[forecast["forecast_date"] < first + pd.Timedelta(days=horizon)]
    forecast_revenue = (next30["predicted_demand"] * next30["product_id"].map(d.prices)).sum()
    critical = int((recs["severity"] == "Critical").sum())

    source = active()
    top_row = [
        ("Revenue", money(now["revenue"]), _delta(now["revenue"], before.get("revenue", 0))),
        ("Units sold", f"{now['units']:,}", _delta(now["units"], before.get("units", 0))),
    ]
    if source.has_cost:  # elsewhere a row is one product line or one day, not an order
        top_row.append((
         "Average order value", money(now["aov"]), _delta(now["aov"], before.get("aov", 0)),
         "Revenue divided by the number of transactions."))
    if source.has_profit:
        top_row.append((
         "Gross profit" if source.has_cost else "Profit", money(now["gross_profit"]),
         _delta(now["gross_profit"], before.get("gross_profit", 0)),
         f"Margin {now['margin']:.1f}%. " + ("Uses each product's current unit cost."
                                             if source.has_cost else "As recorded in the dataset.")))
    common.metric_row(top_row)
    stock_card = [("Inventory value", money(inv["inventory_value"].sum()), None, "Current stock at cost.")]
    common.metric_row([
        *(stock_card if source.has_stock and source.has_cost else []),
        (f"Forecast sales, next {horizon} days", money(forecast_revenue), None,
         "Predicted units times the average price received over the last 90 days."
         + ("" if source.synthetic else " Covers only the products that are forecast.")),
        ("Critical alerts", f"{critical}", None, "See the AI recommendations page."),
    ])

    dark = common.is_dark()
    left, right = st.columns(2)
    with left:
        t = analysis.trend(sales, "Monthly" if (end - start).days > 120 else "Weekly")
        common.chart("Revenue trend",
                     charts.lines(t, "date", {"revenue": "Revenue"}, dark, is_money=True),
                     t, "overview_trend", "The first and last points may cover only part of a period.")
    with right:
        # Suspected typing errors are capped here, or one would flatten the whole chart.
        shown = scoped
        if not source.synthetic:  # compare like with like: only the products that are forecast
            shown = scoped[scoped["product_id"].isin(d.forecasts["product_id"])]
        history = (shown.assign(q=cap_outliers(shown)).groupby("date")["q"].sum()
                   .tail(90).rename("units").reset_index())
        f = forecast.groupby("forecast_date")["predicted_demand"].sum().head(horizon)
        both = pd.concat([history.assign(kind="Actual"),
                          pd.DataFrame({"date": f.index, "units": f.to_numpy(), "kind": "Forecast"})])
        wide = both.pivot(index="date", columns="kind", values="units").reset_index()
        common.chart("Sales and forecast",
                     charts.lines(wide, "date", {"Actual": "Actual", "Forecast": "Forecast"}, dark),
                     wide, "overview_forecast", f"Units per day: last 90 days and next {horizon} days"
                     + ("" if source.synthetic else ", for the products that are forecast"))

    left, right = st.columns(2)
    with left:
        by_category = analysis.group_by(sales, "category")
        common.chart("Revenue by category",
                     charts.bars(by_category, "category", "revenue", dark, is_money=True),
                     by_category, "overview_category")
    with right:
        top = analysis.group_by(sales, "product_name").head(10)
        common.chart("Top 10 products by revenue",
                     charts.bars(top, "product_name", "revenue", dark, is_money=True),
                     top, "overview_top")

    growth = analysis.yoy_growth(scoped, like_for_like=not source.synthetic)
    if len(growth):
        common.chart("Business growth", charts.growth_bars(growth, dark), growth, "overview_growth",
                     "Monthly revenue compared with the same month a year earlier (all dates)"
                     + ("" if source.synthetic else "; complete months, products sold in both years"))

    st.subheader("Most urgent actions")
    urgent = recs[recs["severity"].isin(["Critical", "High"])].head(3)
    if urgent.empty:
        st.success("Nothing urgent.")
    for i, r in enumerate(urgent.itertuples()):
        common.recommendation_card(r, f"overview_rec_{i}")
