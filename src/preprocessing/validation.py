"""Data validation: look at a raw file and report problems without changing it."""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

# Columns that must be present in each file.
REQUIRED = {
    "products": ["product_id", "product_name", "category", "unit_price", "unit_cost"],
    "sales": ["date", "product_id", "quantity_sold"],
    "inventory": ["product_id", "current_stock"],
    "suppliers": ["supplier_id", "supplier_name", "product_id", "lead_time"],
    "production": ["product_id", "production_date", "units_produced"],
}
# Columns the cleaner can fill in when they are missing.
OPTIONAL = {
    "products": ["production_cost", "reorder_level", "lead_time_days", "sourcing",
                 "min_batch_size"],
    "sales": ["transaction_id", "unit_price", "revenue", "discount", "region", "sales_channel"],
    "inventory": ["reserved_stock", "warehouse_location", "last_updated"],
    "suppliers": ["minimum_order_quantity", "supplier_cost"],
    "production": ["production_id", "production_cost", "production_capacity"],
}
NUMERIC = {"unit_price", "unit_cost", "production_cost", "reorder_level", "lead_time_days",
           "min_batch_size", "quantity_sold", "revenue", "discount", "current_stock",
           "reserved_stock", "lead_time", "minimum_order_quantity", "supplier_cost",
           "units_produced", "production_capacity"}
DATES = {"date", "last_updated", "production_date"}

# Other names people use for the same column.
ALIASES = {
    "sku": "product_id", "product_code": "product_id", "item_id": "product_id",
    "name": "product_name", "price": "unit_price", "selling_price": "unit_price",
    "cost": "unit_cost", "qty": "quantity_sold", "quantity": "quantity_sold",
    "units_sold": "quantity_sold", "order_id": "transaction_id", "invoice_no": "transaction_id",
    "order_date": "date", "sale_date": "date", "channel": "sales_channel",
    "stock": "current_stock", "stock_on_hand": "current_stock", "reserved": "reserved_stock",
    "warehouse": "warehouse_location", "moq": "minimum_order_quantity",
    "capacity": "production_capacity",
}


@dataclass
class Issue:
    level: str      # "error" blocks the import, "warning" does not
    column: str
    rows: int
    message: str


def normalise_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Lower-case the headers, replace spaces, and apply the aliases."""
    names = [str(c).strip().lower().replace(" ", "_").replace("-", "_") for c in df.columns]
    result = []
    for n in names:
        target = ALIASES.get(n, n)
        result.append(n if target in names or target in result else target)
    out = df.copy()
    out.columns = result
    return out.loc[:, ~out.columns.duplicated()]


def to_number(s: pd.Series) -> pd.Series:
    """Text to numbers, accepting '₹1,299.00' and '10%'."""
    text = s.astype("string").str.replace(r"[₹$€£,%\s]", "", regex=True)
    return pd.to_numeric(text, errors="coerce").astype("float64")


def to_date(s: pd.Series) -> pd.Series:
    """Text to dates. ISO (2026-01-31) first, then Indian order (31/01/2026)."""
    text = s.astype("string").str.strip()
    parsed = pd.to_datetime(text, format="ISO8601", errors="coerce")
    missing = parsed.isna() & text.notna()
    if missing.any():
        other = pd.to_datetime(text[missing], format="mixed", dayfirst=True, errors="coerce")
        parsed = parsed.astype("datetime64[ns]")
        parsed.loc[missing] = other.astype("datetime64[ns]")
    return parsed.astype("datetime64[ns]").dt.normalize()


def blank(s: pd.Series) -> pd.Series:
    return s.isna() | (s.astype("string").str.strip().fillna("") == "")


def validate(raw: pd.DataFrame, table: str, known_products: set[str] | None = None) -> list[Issue]:
    """Check columns, missing values, types and ranges. Returns the issues found."""
    if table not in REQUIRED:
        raise ValueError(f"Unknown table: {table}")
    df = normalise_columns(raw)
    issues: list[Issue] = []

    for col in REQUIRED[table]:
        if col not in df:
            issues.append(Issue("error", col, len(df), f"Required column '{col}' is missing."))
    for col in OPTIONAL[table]:
        if col not in df:
            issues.append(Issue("warning", col, len(df),
                                f"Optional column '{col}' is missing; a default will be used."))

    for col in REQUIRED[table] + OPTIONAL[table]:
        if col not in df:
            continue
        empty = blank(df[col])
        if empty.any():
            issues.append(Issue("warning", col, int(empty.sum()), "Missing values."))
        if col in NUMERIC:
            values = to_number(df[col])
            bad = values.isna() & ~empty
            if bad.any():
                issues.append(Issue("warning", col, int(bad.sum()), "Values that are not numbers."))
            negative = values < 0
            if negative.any():
                issues.append(Issue("warning", col, int(negative.sum()), "Negative values."))
        if col in DATES:
            bad = to_date(df[col]).isna() & ~empty
            if bad.any():
                issues.append(Issue("warning", col, int(bad.sum()), "Dates that cannot be read."))

    duplicates = df.duplicated()
    if duplicates.any():
        issues.append(Issue("warning", "(whole row)", int(duplicates.sum()),
                            "Exact duplicate rows."))

    if known_products is not None and table != "products" and "product_id" in df:
        from src.preprocessing.cleaning import standardise_id

        ids = standardise_id(df["product_id"])
        unknown = ~ids.isin(known_products) & ids.notna()
        if unknown.any():
            issues.append(Issue("warning", "product_id", int(unknown.sum()),
                                "Products that are not in the product list."))
    return issues
