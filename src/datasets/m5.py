"""M5 Walmart pipeline.

Store, category and department totals use every product. Product-level data keeps a sample,
chosen only from sales before the backtest periods, so the choice cannot leak the answer.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

from src.datasets.bundle import Bundle, dates, product_rows, read_csv
from src.datasets.files import DatasetError

IDS = ["item_id", "dept_id", "cat_id", "store_id"]
BACKTEST_DAYS = 360     # four 90-day periods
SELECT_DAYS = 365       # sales used to rank products


def products_wanted() -> int:
    return max(1, int(os.getenv("NEXUS_M5_PRODUCTS", "200")))


def ranking_days(n_days: int) -> tuple[int, int]:
    """The days (first, one past the last) whose sales rank the products: the year before the
    backtest starts, or every day when the file is too short for a backtest."""
    end = n_days - BACKTEST_DAYS
    return (max(0, end - SELECT_DAYS), end) if end > 0 else (0, n_days)


def selection_rule(kept: int, first: pd.Timestamp, last: pd.Timestamp) -> str:
    """How ``choose_products`` picked the products, in words, for a file covering these dates."""
    n_days = (last - first).days + 1
    start, stop = ranking_days(n_days)
    a, b = first + pd.Timedelta(days=start), first + pd.Timedelta(days=stop - 1)
    return (f"The {kept:,} products are the best sellers of each department by units sold from "
            f"{a:%d %b %Y} to {b:%d %b %Y}"
            + (", before the periods used to compare and test the models"
               if n_days > BACKTEST_DAYS else "")
            + ". Departments with more products get more places. "
              "Sales are added up over all stores.")


def choose_products(units: pd.DataFrame, dept: pd.Series, n: int) -> list[str]:
    """Best sellers of every department, judged before the backtest starts.

    ``units``: rows are products, columns are days. Departments get places in proportion
    to their number of products, and at least one.
    """
    rank = units.iloc[:, slice(*ranking_days(units.shape[1]))].sum(axis=1)
    chosen = []
    for _, items in rank.groupby(dept.reindex(rank.index)):
        places = max(1, round(n * len(items) / len(rank)))
        chosen += list(items.sort_values(ascending=False, kind="stable").head(places).index)
    return sorted(chosen)


def load(files: dict[str, Path]) -> Bundle:
    path = files["sales_train_evaluation.csv"]
    try:
        header = list(pd.read_csv(path, nrows=0).columns)
    except Exception as exc:
        raise DatasetError(f"{path.name} is not a readable CSV file.") from exc
    day_columns = [c for c in header if c.startswith("d_") and c[2:].isdigit()]
    if not day_columns:
        raise DatasetError(f"{path.name} has no daily columns (d_1, d_2, ...).")
    wide = read_csv(path, [*IDS, *day_columns])
    calendar = read_csv(files["calendar.csv"], ["date", "wm_yr_wk", "d", "event_name_1",
                                                "event_type_1", "event_name_2", "event_type_2"])
    prices = read_csv(files["sell_prices.csv"], ["store_id", "item_id", "wm_yr_wk", "sell_price"])

    out = Bundle({}, len(wide))
    if wide.duplicated(["item_id", "store_id"]).any():
        raise DatasetError(f"{path.name} lists the same item and store twice.")
    too_long = wide["item_id"].astype(str).str.len().max()
    if too_long > 20:
        raise DatasetError("Item IDs are longer than the 20 characters the database allows.")
    known = calendar.drop_duplicates("d").set_index("d")
    full_calendar = known  # also the days after the last sale, whose events are known
    if not set(day_columns) <= set(known.index):
        raise DatasetError("calendar.csv does not cover every day in the sales file.")
    known = known.loc[day_columns]
    days = pd.DatetimeIndex(dates(known["date"], "%Y-%m-%d"))
    if days.hasnans or not (np.diff(days) == np.timedelta64(1, "D")).all():
        raise DatasetError("The dates in calendar.csv are not consecutive days.")
    values = wide[day_columns].apply(pd.to_numeric, errors="coerce")
    bad = values.isna() | (values < 0)
    out.note("d_*", bad.to_numpy().sum(), "fixed", "Missing or negative daily sales set to 0.")
    units = values.mask(bad, 0).to_numpy(dtype=np.int32)
    del values, bad

    items = sorted(wide["item_id"].unique())
    position = {item: i for i, item in enumerate(items)}
    chain_units = np.zeros((len(items), len(days)), dtype=np.int64)
    chain_money = np.zeros((len(items), len(days)))
    totals: dict[tuple[str, str], list[np.ndarray]] = {}
    unpriced = 0
    weeks = known["wm_yr_wk"].to_numpy()
    for store, rows in wide.groupby("store_id").indices.items():
        u = units[rows]
        table = (prices[prices["store_id"] == store]
                 .pivot_table(index="item_id", columns="wm_yr_wk", values="sell_price"))
        price = table.reindex(index=wide["item_id"].iloc[rows], columns=pd.unique(weeks))
        price = price[weeks].to_numpy(dtype=float)
        unpriced += int(((u > 0) & np.isnan(price)).sum())
        money = u * np.nan_to_num(price)
        at = [position[i] for i in wide["item_id"].iloc[rows]]
        chain_units[at] += u
        chain_money[at] += money
        groups = [("store", np.full(len(rows), store)),
                  ("category", wide["cat_id"].iloc[rows].to_numpy()),
                  ("department", wide["dept_id"].iloc[rows].to_numpy())]
        for level, names in groups:
            for name in pd.unique(names):
                mask = names == name
                total = totals.setdefault((level, name), [np.zeros(len(days)), np.zeros(len(days))])
                total[0] += u[mask].sum(axis=0)
                total[1] += money[mask].sum(axis=0)
    out.note("sell_price", unpriced, "flagged",
             "Days with sales but no price: units count, revenue is taken as 0.")

    first = wide.drop_duplicates("item_id").set_index("item_id")
    by_item = pd.DataFrame(chain_units, index=items)
    chosen = choose_products(by_item, first["dept_id"], products_wanted())
    out.note("item_id", len(items) - len(chosen), "info",
             f"Products left out of the product pages; {len(chosen)} of {len(items)} are kept. "
             "Store, category and department totals include all of them.")
    sales = []
    latest = {}
    for item in chosen:
        u, m = chain_units[position[item]], chain_money[position[item]]
        sold = u > 0
        if not sold.any():
            continue
        price = np.divide(m, u, out=np.zeros(len(u)), where=sold)
        paid = price[price > 0]
        latest[item] = round(float(paid[-28:].mean()), 2) if len(paid) else 0.0
        sales.append(pd.DataFrame({
            "transaction_id": [f"{item}|{d:%Y-%m-%d}" for d in days[sold]], "date": days[sold],
            "product_id": item, "quantity_sold": u[sold], "unit_price": price[sold].round(4),
            "revenue": m[sold].round(2)}))
    if not sales:
        raise DatasetError("The sales file contains no sales.")
    sold = pd.concat(sales, ignore_index=True).assign(
        discount=0.0, region="All stores", sales_channel="Not in dataset", is_outlier=False)
    ids = list(latest)

    events = pd.concat([
        full_calendar[["date", f"event_name_{i}", f"event_type_{i}"]].set_axis(
            ["date", "event", "event_type"], axis=1) for i in (1, 2)]).dropna(subset=["event"])
    out.tables = {
        "products": product_rows(ids, ids, first.loc[ids, "cat_id"].to_numpy(),
                                 [latest[i] for i in ids]),
        "sales": sold,
        "aggregate_sales": pd.concat([pd.DataFrame({
            "level": level, "key": name, "date": days, "units": t[0].astype(np.int64),
            "revenue": t[1].round(2)}) for (level, name), t in totals.items()], ignore_index=True),
        "calendar_events": events.assign(date=dates(events["date"], "%Y-%m-%d"),
                                         event_type=events["event_type"].fillna("Unknown")),
    }
    return out
