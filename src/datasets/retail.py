"""Retail Store Inventory pipeline (a synthetic dataset, by its author's description)."""
from __future__ import annotations

from pathlib import Path

from src.datasets.bundle import Bundle, dates, numbers, product_rows, read_csv, require_rows

# "Demand Forecast" is left out on purpose: it is the day's sales plus a little noise,
# so a model that saw it would be given the answer.
COLUMNS = ["Date", "Store ID", "Product ID", "Category", "Region", "Inventory Level", "Units Sold",
           "Units Ordered", "Price", "Discount", "Weather Condition", "Holiday/Promotion",
           "Competitor Pricing", "Seasonality"]
NUMBERS = ["Inventory Level", "Units Sold", "Units Ordered", "Price", "Discount",
           "Holiday/Promotion", "Competitor Pricing"]
TEXT = ["Category", "Region", "Weather Condition", "Seasonality"]


def load(files: dict[str, Path]) -> Bundle:
    raw = read_csv(files["retail_store_inventory.csv"], COLUMNS, dtype=str)
    out = Bundle({}, len(raw))
    df = numbers(raw, NUMBERS).assign(date=dates(raw["Date"], "%Y-%m-%d"))

    def drop(bad, column, reason):
        nonlocal df
        out.note(column, bad.sum(), "rejected", reason)
        df = df[~bad]

    drop(df["date"].isna(), "Date", "Missing or unreadable date.")
    drop(df[["Store ID", "Product ID", *NUMBERS]].isna().any(axis=1), "(several)",
         "Missing or unreadable value.")
    drop((df[["Inventory Level", "Units Sold", "Units Ordered", "Price"]] < 0).any(axis=1)
         | ~df["Discount"].between(0, 100), "(several)", "Negative value or impossible discount.")
    drop(df.duplicated(["date", "Store ID", "Product ID"]), "(whole row)",
         "The same store, product and day appears twice.")
    require_rows(df, "the retail file")
    df[TEXT] = df[TEXT].fillna("Unknown")

    sold = df[df["Units Sold"] > 0]
    out.note("Units Sold", len(df) - len(sold), "info", "Days without sales; models treat them as zero.")
    require_rows(sold, "the retail file")
    discount = sold["Discount"] / 100
    sales = sold.assign(
        transaction_id=sold["Store ID"] + "|" + sold["Product ID"] + "|"
        + sold["date"].dt.strftime("%Y-%m-%d"),
        product_id=sold["Product ID"], quantity_sold=sold["Units Sold"].astype(int),
        unit_price=sold["Price"], discount=discount,
        revenue=(sold["Units Sold"] * sold["Price"] * (1 - discount)).round(2),
        region=sold["Store ID"], sales_channel="Not in dataset", is_outlier=False)

    # The file gives stock at the start of the day, so closing stock subtracts that day's sales.
    last = df.sort_values("date").drop_duplicates(["Store ID", "Product ID"], keep="last")
    closing = (last["Inventory Level"] - last["Units Sold"]).clip(lower=0).astype(int)
    inventory = last.assign(product_id=last["Product ID"], current_stock=closing, reserved_stock=0,
                            available_stock=closing, warehouse_location=last["Store ID"],
                            last_updated=last["date"])

    prices = df.groupby("Product ID")["Price"].mean().round(2)
    categories = df.groupby("Product ID")["Category"].nunique()
    out.note("Category", (categories > 1).sum(), "flagged",
             "Products whose category changes between rows; all products share one group instead.")
    out.tables = {
        "products": product_rows(prices.index, prices.index, "All products", prices.to_numpy()),
        "sales": sales[["transaction_id", "date", "product_id", "quantity_sold", "unit_price",
                        "revenue", "discount", "region", "sales_channel", "is_outlier"]],
        "inventory": inventory[["product_id", "current_stock", "reserved_stock", "available_stock",
                                "warehouse_location", "last_updated"]],
        "store_days": df.assign(
            product_id=df["Product ID"], store_id=df["Store ID"], category=df["Category"],
            region=df["Region"], inventory_level=df["Inventory Level"].astype(int),
            units_sold=df["Units Sold"].astype(int), units_ordered=df["Units Ordered"].astype(int),
            weather=df["Weather Condition"], promotion=df["Holiday/Promotion"] > 0,
            seasonality=df["Seasonality"], competitor_price=df["Competitor Pricing"])[
            ["product_id", "store_id", "date", "inventory_level", "units_sold", "units_ordered",
             "category", "region", "weather", "promotion", "seasonality", "competitor_price"]],
    }
    return out
