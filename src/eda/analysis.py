"""Exploratory data analysis: plain functions that take sales and return tables.

Used by both the dashboard and the notebook.
"""
from __future__ import annotations

import pandas as pd

from src.features.engineering import cap_outliers

FREQUENCIES = {"Daily": "D", "Weekly": "W-MON", "Monthly": "MS"}


def kpis(sales: pd.DataFrame) -> dict:
    revenue, profit = sales["revenue"].sum(), sales["gross_profit"].sum()
    return {
        "revenue": revenue, "units": int(sales["quantity_sold"].sum()),
        "orders": len(sales), "aov": revenue / len(sales) if len(sales) else 0.0,
        "gross_profit": profit, "margin": profit / revenue * 100 if revenue else 0.0,
    }


def previous_period(sales: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """The same dates one year earlier (empty when the history does not cover them all)."""
    shift = pd.DateOffset(years=1)
    if sales.empty or start - shift < sales["date"].min():
        return sales.iloc[0:0]
    return sales[(sales["date"] >= start - shift) & (sales["date"] <= end - shift)]


def trend(sales: pd.DataFrame, frequency: str = "Monthly") -> pd.DataFrame:
    """Revenue, units and profit per day, week or month."""
    rule = FREQUENCIES[frequency]
    kwargs = {"label": "left", "closed": "left"} if frequency == "Weekly" else {}
    return (sales.set_index("date")[["revenue", "quantity_sold", "gross_profit"]]
            .resample(rule, **kwargs).sum().reset_index())


def group_by(sales: pd.DataFrame, column: str) -> pd.DataFrame:
    """Revenue, units, profit and margin for each value of a column, biggest first."""
    g = sales.groupby(column)[["revenue", "quantity_sold", "gross_profit"]].sum()
    g["margin"] = (g["gross_profit"] / g["revenue"].where(g["revenue"] > 0) * 100).fillna(0)
    total = g["revenue"].sum()
    g["share"] = g["revenue"] / total * 100 if total else 0.0
    return g.sort_values("revenue", ascending=False).reset_index()


def category_trend(sales: pd.DataFrame) -> pd.DataFrame:
    month = sales["date"].dt.to_period("M").dt.to_timestamp()
    return (sales.groupby([month, "category"])["revenue"].sum().reset_index())


def seasonality(sales: pd.DataFrame) -> pd.DataFrame:
    """Demand index per category and month: 1.0 is that category's average month."""
    last = sales["date"].max()
    if last != last + pd.offsets.MonthEnd(0):  # ignore an unfinished final month
        sales = sales[sales["date"] < last.replace(day=1)]
    sales = sales.assign(quantity_sold=cap_outliers(sales))  # typing errors are not seasons
    monthly = (sales.groupby(["category", sales["date"].dt.to_period("M")])["quantity_sold"]
               .sum().reset_index())
    monthly["month"] = monthly["date"].dt.month
    table = monthly.pivot_table(index="category", columns="month", values="quantity_sold")
    return table.div(table.mean(axis=1), axis=0)


def yoy_growth(sales: pd.DataFrame, like_for_like: bool = False) -> pd.DataFrame:
    """Monthly revenue growth against the same month a year earlier, in percent.

    Only complete months count. With ``like_for_like``, only products that sold in both
    months count, so products entering the data do not show up as growth.
    """
    month = sales["date"].dt.to_period("M")
    table = sales.groupby([month, "product_id"])["revenue"].sum().unstack()
    first, last = sales["date"].min(), sales["date"].max()
    if last != last + pd.offsets.MonthEnd(0):
        table = table.drop(index=last.to_period("M"))
    if first.day != 1 and first.to_period("M") in table.index:
        table = table.drop(index=first.to_period("M"))
    table = table.reindex(pd.period_range(table.index.min(), table.index.max(), freq="M"))
    earlier = table.shift(12)
    both = table.notna() & earlier.notna() & (earlier > 0)
    if not like_for_like:
        both = pd.DataFrame(True, index=table.index, columns=table.columns)
    now, before = table.where(both).sum(axis=1), earlier.where(both).sum(axis=1)
    if not like_for_like:  # every month with data counts, as long as a year earlier had data
        has = table.notna().any(axis=1) & earlier.notna().any(axis=1)
        now, before = now.where(has), before.where(has)
    growth = (now / before.where(before > 0) - 1).dropna() * 100
    return pd.DataFrame({"month": growth.index.to_timestamp(), "growth": growth.to_numpy()})


def production_vs_sales(sales: pd.DataFrame, production: pd.DataFrame) -> pd.DataFrame:
    """Units made and units sold per month, for products that are manufactured."""
    made_ids = set(production["product_id"])
    sold = sales[sales["product_id"].isin(made_ids)]
    s = sold.groupby(sold["date"].dt.to_period("M"))["quantity_sold"].sum().rename("Sold")
    p = (production.groupby(production["production_date"].dt.to_period("M"))["units_produced"]
         .sum().rename("Produced"))
    out = pd.concat([p, s], axis=1).fillna(0)
    out.index = out.index.to_timestamp()
    return out.rename_axis("month").reset_index()
