"""Page 2: Sales analytics."""
from __future__ import annotations

import streamlit as st

from config.settings import money
from config.sources import active
from dashboard import common, datasets
from src.eda import analysis, charts


def render() -> None:
    d = common.require(forecast=False)
    common.header("Sales analytics", d)
    datasets.product_rule()
    sales, scoped, start, end, ids = common.filters(d, "sales")
    dark = common.is_dark()

    k = analysis.kpis(sales)
    source = active()
    cards = [("Revenue", money(k["revenue"])), ("Units sold", f"{k['units']:,}")]
    if source.has_orders:
        cards.append(("Transactions" if source.synthetic else "Order lines", f"{k['orders']:,}"))
    if source.has_profit:
        cards.append(("Gross margin" if source.has_cost else "Profit margin", f"{k['margin']:.1f}%"))
    common.metric_row(cards)

    a, b = st.columns(2)
    frequency = a.segmented_control("Group by", list(analysis.FREQUENCIES), default="Monthly",
                                    key="sales_frequency") or "Monthly"
    profit = "Gross profit" if source.has_cost else "Profit"
    measure = b.segmented_control("Measure", ["Revenue", "Units", *([profit] if source.has_profit else [])],
                                  default="Revenue", key="sales_measure") or "Revenue"
    column = {"Revenue": "revenue", "Units": "quantity_sold", profit: "gross_profit"}[measure]
    is_money = measure != "Units"

    t = analysis.trend(sales, frequency)
    common.chart(f"{frequency} {measure.lower()}",
                 charts.lines(t, "date", {column: measure}, dark, is_money=is_money), t,
                 "sales_trend", "The first and last points may cover only part of a period.")

    monthly = analysis.category_trend(sales)
    largest = list(d.sales.groupby("category")["revenue"].sum().nlargest(8).index)
    shown = d.categories if len(d.categories) <= 8 else largest
    if monthly["date"].nunique() > 1 and len(d.categories) > 1:
        common.chart("Category revenue by month", charts.category_lines(monthly, shown, dark),
                     monthly, "sales_category_trend",
                     "" if len(d.categories) <= 8 else "The 8 largest categories")

    splits = [("region", source.group.lower())] if sales["region"].nunique() > 1 else []
    if source.has_channel:
        splits.append(("sales_channel", "sales channel"))
    for col, (field, title) in zip(st.columns(2), splits):
        with col:
            g = analysis.group_by(sales, field)
            common.chart(f"Revenue by {title}",
                         charts.bars(g, field, "revenue", dark, is_money=True), g, f"sales_{field}")

    by_product = analysis.group_by(sales, "product_name")
    left, right = st.columns(2)
    with left:
        common.chart(f"Top 10 products by {measure.lower()}", charts.bars(
            by_product.sort_values(column, ascending=False), "product_name", column, dark,
            is_money=is_money), by_product, "sales_top")
    with right:
        lowest = by_product.sort_values(column)
        common.chart(f"Lowest 10 products by {measure.lower()}", charts.bars(
            lowest, "product_name", column, dark, is_money=is_money), lowest, "sales_lowest")

    left, right = st.columns(2)
    with left:
        if source.has_profit:
            margins = by_product.sort_values("margin", ascending=False)
            common.chart("Gross margin by product" if source.has_cost else "Profit margin by product",
                         charts.bars(margins, "product_name", "margin", dark, suffix="%", limit=30),
                         margins, "sales_margin",
                         "After discounts" if len(margins) <= 30 else "After discounts; the highest 30")
    with right:
        season = analysis.seasonality(scoped[scoped["category"].isin(shown)]
                                      if scoped["category"].isin(shown).any() else scoped)
        common.chart("Seasonal demand", charts.seasonality_heatmap(season, dark),
                     season.round(2).rename(columns=lambda m: charts.MONTHS[m - 1]).reset_index(), "sales_season",
                     "1.0 is each category's average month (all dates)")
        flagged = sales[sales["is_outlier"]]
        if len(flagged):
            with st.container(border=True):
                st.markdown(f"**{len(flagged)} unusually large transactions**")
                st.caption("These may be typing errors. They count towards the revenue shown here, "
                           "but are capped when the models are trained.")
                st.dataframe(flagged[["transaction_id", "date", "product_name", "quantity_sold",
                                      "revenue"]], hide_index=True, width="stretch",
                             column_config={"date": st.column_config.DateColumn(),
                                            "revenue": st.column_config.NumberColumn(format="localized")})

    if not source.synthetic:
        datasets.sales_extras(d)
