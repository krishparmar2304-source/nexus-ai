"""DataCo Smart Supply Chain pipeline.

Only the columns below are read. The file also holds customer names, e-mails, passwords and
street addresses: they are never loaded.
"""
from __future__ import annotations

from pathlib import Path

from src.datasets.bundle import Bundle, dates, numbers, product_rows, read_csv, require_rows

DATE = "order date (DateOrders)"
REAL, SCHEDULED = "Days for shipping (real)", "Days for shipment (scheduled)"
NUMBERS = ["Order Item Quantity", "Order Item Product Price", "Order Item Discount Rate",
           "Order Item Total", "Benefit per order", REAL, SCHEDULED, "Late_delivery_risk"]
IDS = ["Order Item Id", "Order Id", "Product Card Id"]
TEXT = ["Product Name", "Category Name", "Order Region", "Order Status", "Market",
        "Customer Segment", "Shipping Mode", "Delivery Status"]
COLUMNS = [DATE, *IDS, *NUMBERS, *TEXT]
NOT_SALES = {"CANCELED", "SUSPECTED_FRAUD"}


def load(files: dict[str, Path]) -> Bundle:
    raw = read_csv(files["DataCoSupplyChainDataset.csv"], COLUMNS, dtype=str, encoding="cp1252")
    out = Bundle({}, len(raw))
    df = numbers(raw, NUMBERS)
    # Dates are month/day/year. Reading them day first would silently swap day and month.
    df["date"] = dates(df[DATE].str.split(" ").str[0], "%m/%d/%Y")
    for c in [*IDS, *TEXT]:
        df[c] = df[c].str.strip()

    def drop(bad, column, reason):
        nonlocal df
        out.note(column, bad.sum(), "rejected", reason)
        df = df[~bad]

    drop(df["date"].isna(), DATE, "Missing or unreadable date.")
    drop(df[[*IDS, *NUMBERS]].isna().any(axis=1), "(several)", "Missing or unreadable value.")
    drop((df["Order Item Quantity"] < 1) | (df["Order Item Product Price"] < 0)
         | ~df["Order Item Discount Rate"].between(0, 1), "(several)",
         "Impossible quantity, price or discount.")
    drop(df["Order Item Id"].duplicated(), "Order Item Id", "Order line appears twice.")
    require_rows(df, "the DataCo file")
    df[TEXT] = df[TEXT].fillna("Unknown")

    counted = ~df["Order Status"].isin(NOT_SALES)
    out.note("Order Status", (~counted).sum(), "info",
             "Cancelled or suspected-fraud order lines: stored, but not counted as sales.")
    s = df[counted]
    require_rows(s, "the DataCo file")
    sales = s.assign(
        transaction_id=s["Order Item Id"], product_id=s["Product Card Id"],
        quantity_sold=s["Order Item Quantity"].astype(int),
        unit_price=s["Order Item Product Price"], revenue=s["Order Item Total"],
        discount=s["Order Item Discount Rate"], region=s["Order Region"],
        sales_channel="Not in dataset", is_outlier=False)
    p = df.drop_duplicates("Product Card Id")
    out.tables = {
        "products": product_rows(p["Product Card Id"], p["Product Name"], p["Category Name"],
                                 p["Order Item Product Price"]),
        "sales": sales[["transaction_id", "date", "product_id", "quantity_sold", "unit_price",
                        "revenue", "discount", "region", "sales_channel", "is_outlier"]],
        "order_details": df.assign(
            transaction_id=df["Order Item Id"], order_id=df["Order Id"], status=df["Order Status"],
            counted_as_sale=counted, profit=df["Benefit per order"], market=df["Market"],
            segment=df["Customer Segment"], shipping_mode=df["Shipping Mode"],
            days_scheduled=df[SCHEDULED].astype(int), days_actual=df[REAL].astype(int),
            delivery_status=df["Delivery Status"], late=df["Late_delivery_risk"] > 0)[
            ["transaction_id", "order_id", "date", "status", "counted_as_sale", "profit", "market",
             "segment", "shipping_mode", "days_scheduled", "days_actual", "delivery_status", "late"]],
    }
    return out
