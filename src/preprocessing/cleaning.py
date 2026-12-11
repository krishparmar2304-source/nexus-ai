"""Data cleaning. Every decision is recorded and no row disappears silently:
rejected rows are returned together with the reason they were rejected."""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from config.settings import settings
from src.preprocessing.validation import blank, normalise_columns, to_date, to_number

OUTLIER_IQR_MULTIPLE = 8   # deliberately generous: real bulk orders should pass
MIN_ROWS_FOR_OUTLIERS = 30


@dataclass
class CleaningResult:
    table: str
    rows_in: int
    clean: pd.DataFrame
    rejected: pd.DataFrame
    actions: list[dict] = field(default_factory=list)

    @property
    def report(self) -> pd.DataFrame:
        return pd.DataFrame(self.actions, columns=["column", "rows", "action", "decision"])


def standardise_id(s: pd.Series) -> pd.Series:
    """' p1 ' and 'P-001' both become 'P001'; other codes are trimmed and upper-cased."""
    ids = s.astype("string").str.strip().str.upper()
    ids = ids.mask(ids == "")
    number = ids.str.extract(r"^P[-_ ]?(\d{1,3})$")[0]
    return ids.mask(number.notna(), "P" + number.str.zfill(3)).astype(object)


class Cleaner:
    """Holds a table while it is being cleaned and keeps the log."""

    def __init__(self, raw: pd.DataFrame, table: str):
        self.table, self.rows_in = table, len(raw)
        self.df = normalise_columns(raw).reset_index(drop=True)
        self.actions: list[dict] = []
        self._rejected: list[pd.DataFrame] = []

    def log(self, column: str, rows, action: str, decision: str) -> None:
        if int(rows):
            self.actions.append({"column": column, "rows": int(rows), "action": action,
                                 "decision": decision})

    def reject(self, mask: pd.Series, column: str, reason: str) -> None:
        mask = mask.fillna(False).astype(bool)
        if mask.any():
            self._rejected.append(
                self.df[mask].astype(object).assign(rejection_reason=reason))
            self.log(column, mask.sum(), "rejected", reason)
            self.df = self.df[~mask].copy()

    def fill(self, column: str, value, decision: str) -> None:
        if column not in self.df:
            self.df[column] = pd.NA
        missing = blank(self.df[column])
        if missing.any():
            values = value.reindex(self.df.index) if isinstance(value, pd.Series) else value
            self.df[column] = self.df[column].astype(object).mask(missing, values)
            self.log(column, missing.sum(), "fixed", decision)

    def number(self, column: str, default=None) -> None:
        """Convert to numbers; unreadable or missing values get the default."""
        if column not in self.df:
            self.df[column] = float("nan")
        self.df[column] = to_number(self.df[column])
        if default is not None:
            missing = self.df[column].isna()
            values = default.reindex(self.df.index) if isinstance(default, pd.Series) else default
            self.df[column] = self.df[column].fillna(values)
            shown = "a value worked out from other columns" if isinstance(default, pd.Series) else default
            self.log(column, missing.sum(), "fixed", f"Missing or unreadable values set to {shown}.")

    def date(self, column: str) -> None:
        original = self.df[column].astype("string").str.strip()
        self.df[column] = to_date(self.df[column])
        iso = original.str.match(r"^\d{4}-\d{2}-\d{2}").fillna(False)
        self.log(column, (~iso & self.df[column].notna()).sum(), "fixed",
                 "Dates in another format converted to year-month-day (day read first).")

    def product_id(self, known: set[str] | None) -> None:
        original = self.df["product_id"]
        ids = standardise_id(original)
        changed = ids.notna() & (ids != original.astype(object))
        self.df["product_id"] = ids
        self.log("product_id", changed.sum(), "fixed", "Product IDs standardised.")
        self.reject(self.df["product_id"].isna(), "product_id", "Missing product ID.")
        if known is not None:
            self.reject(~self.df["product_id"].isin(known), "product_id",
                        "Product is not in the product list.")

    def drop_exact_duplicates(self) -> None:
        self.reject(self.df.duplicated(), "(whole row)", "Exact duplicate of another row.")

    def finish(self, columns: list[str], integers: list[str]) -> CleaningResult:
        out = self.df.copy()
        for col in integers:
            out[col] = out[col].round().astype("int64")
        rejected = (pd.concat(self._rejected, ignore_index=True) if self._rejected
                    else pd.DataFrame(columns=[*columns, "rejection_reason"]))
        return CleaningResult(self.table, self.rows_in, out[columns].reset_index(drop=True),
                              rejected, self.actions)


# ------------------------------------------------------------------ per table
def clean_products(raw: pd.DataFrame) -> CleaningResult:
    c = Cleaner(raw, "products")
    c.drop_exact_duplicates()
    c.product_id(known=None)
    c.reject(c.df["product_id"].duplicated(), "product_id", "Product ID appears more than once.")
    c.fill("product_name", c.df["product_id"], "Missing name replaced by the product ID.")
    c.fill("category", "Uncategorised", "Missing category set to 'Uncategorised'.")
    for col in ("unit_price", "unit_cost"):
        c.number(col)
        c.reject(c.df[col].isna() | (c.df[col] < 0), col, f"{col} is missing or negative.")
    c.number("production_cost", 0)
    c.number("lead_time_days", settings.default_lead_time)
    c.number("reorder_level", 0)
    c.number("min_batch_size", settings.default_batch_size)
    for col, floor in (("production_cost", 0), ("lead_time_days", 0), ("reorder_level", 0),
                       ("min_batch_size", 1)):
        c.log(col, (c.df[col] < floor).sum(), "fixed", f"Values below {floor} raised to {floor}.")
        c.df[col] = c.df[col].clip(lower=floor)
    c.fill("sourcing", "make", "Missing sourcing set to 'make'.")
    c.df["sourcing"] = c.df["sourcing"].astype(str).str.strip().str.lower()
    unknown = ~c.df["sourcing"].isin(["make", "buy"])
    c.log("sourcing", unknown.sum(), "fixed", "Unknown sourcing set to 'make'.")
    c.df.loc[unknown, "sourcing"] = "make"
    for col in ("product_name", "category"):
        c.df[col] = c.df[col].astype(str).str.strip()
    return c.finish(
        ["product_id", "product_name", "category", "unit_price", "unit_cost", "production_cost",
         "reorder_level", "lead_time_days", "sourcing", "min_batch_size"],
        ["reorder_level", "lead_time_days", "min_batch_size"])


def clean_sales(raw: pd.DataFrame, products: pd.DataFrame,
                today: pd.Timestamp | None = None) -> CleaningResult:
    """Clean sales. ``products`` supplies the valid IDs and the list prices."""
    today = today or pd.Timestamp.today().normalize()
    c = Cleaner(raw, "sales")
    c.drop_exact_duplicates()
    c.product_id(set(products["product_id"]))

    c.date("date")
    c.reject(c.df["date"].isna(), "date", "Missing or unreadable date.")
    c.reject(c.df["date"] > today, "date", "Date is in the future.")

    for col in ("quantity_sold", "unit_price", "revenue", "discount"):
        c.number(col)

    # Discounts may be typed as 10 instead of 0.10.
    percent = (c.df["discount"] > 1) & (c.df["discount"] <= 100)
    c.df["discount"] = c.df["discount"].mask(percent, c.df["discount"] / 100)
    c.log("discount", percent.sum(), "fixed", "Discount given in percent converted to a fraction.")
    bad = c.df["discount"].isna() | (c.df["discount"] < 0) | (c.df["discount"] > 1)
    c.df["discount"] = c.df["discount"].mask(bad, 0.0)
    c.log("discount", bad.sum(), "fixed", "Missing or impossible discount set to 0.")

    c.reject(c.df["quantity_sold"] <= 0, "quantity_sold",
             "Quantity is zero or negative (a return or an entry error).")
    # Recover a missing quantity from revenue / price when both are known.
    net = c.df["unit_price"] * (1 - c.df["discount"])
    recovered = (c.df["revenue"] / net.where(net > 0)).round()
    usable = c.df["quantity_sold"].isna() & (recovered >= 1)
    c.df["quantity_sold"] = c.df["quantity_sold"].mask(usable, recovered)
    c.log("quantity_sold", usable.sum(), "fixed",
          "Missing quantity worked out from revenue and price.")
    c.reject(c.df["quantity_sold"].isna() | (c.df["quantity_sold"].round() < 1), "quantity_sold",
             "Quantity is missing.")

    bad_price = c.df["unit_price"].isna() | (c.df["unit_price"] < 0)
    # A price can be recovered from the revenue; otherwise use today's list price.
    units = c.df["quantity_sold"] * (1 - c.df["discount"])
    implied = (c.df["revenue"] / units.where(units > 0)).round(2)
    implied = implied.where(implied >= 0)
    list_price = c.df["product_id"].map(products.set_index("product_id")["unit_price"])
    c.df["unit_price"] = c.df["unit_price"].mask(bad_price, implied.fillna(list_price))
    c.log("unit_price", (bad_price & implied.notna()).sum(), "fixed",
          "Missing price worked out from revenue and quantity.")
    c.log("unit_price", (bad_price & implied.isna()).sum(), "fixed",
          "Missing price replaced by the product's list price.")

    expected = (c.df["quantity_sold"] * c.df["unit_price"] * (1 - c.df["discount"])).round(2)
    wrong = c.df["revenue"].isna() | ((c.df["revenue"] - expected).abs() > 0.01 * expected + 1)
    c.df["revenue"] = expected
    c.log("revenue", wrong.sum(), "fixed", "Revenue recalculated as quantity x price x (1 - discount).")

    c.fill("region", "Unknown", "Missing region set to 'Unknown'.")
    c.fill("sales_channel", "Unknown", "Missing channel set to 'Unknown'.")
    for col in ("region", "sales_channel"):
        c.df[col] = c.df[col].astype(str).str.strip().str.title()

    if "transaction_id" not in c.df:
        c.df["transaction_id"] = pd.NA
    missing = blank(c.df["transaction_id"])
    made_up = pd.Series([f"AUTO-{d:%Y%m%d}-{p}-{i}" for i, (d, p) in
                         enumerate(zip(c.df["date"], c.df["product_id"]))],
                        index=c.df.index, dtype=object)
    c.df["transaction_id"] = (c.df["transaction_id"].astype(object).mask(missing, made_up)
                              .astype(str).str.strip())
    c.log("transaction_id", missing.sum(), "fixed", "Missing transaction ID generated.")
    c.reject(c.df["transaction_id"].duplicated(), "transaction_id",
             "Transaction ID already used by an earlier row.")

    c.df["is_outlier"] = flag_outliers(c.df)
    c.log("quantity_sold", c.df["is_outlier"].sum(), "flagged",
          "Unusually large quantity. The row is kept, but its size is capped for model training.")
    return c.finish(
        ["transaction_id", "date", "product_id", "quantity_sold", "unit_price", "revenue",
         "discount", "region", "sales_channel", "is_outlier"],
        ["quantity_sold"])


def flag_outliers(df: pd.DataFrame) -> pd.Series:
    """True where a quantity is far above what is normal for that product."""
    g = df.groupby("product_id")["quantity_sold"]
    q1, q3, count = (g.transform("quantile", .25), g.transform("quantile", .75),
                     g.transform("size"))
    limit = q3 + OUTLIER_IQR_MULTIPLE * (q3 - q1).clip(lower=1)
    return (df["quantity_sold"] > limit) & (count >= MIN_ROWS_FOR_OUTLIERS)


def clean_inventory(raw: pd.DataFrame, products: pd.DataFrame) -> CleaningResult:
    c = Cleaner(raw, "inventory")
    c.drop_exact_duplicates()
    c.product_id(set(products["product_id"]))
    c.number("current_stock")
    c.reject(c.df["current_stock"].isna(), "current_stock", "Stock is missing.")
    c.number("reserved_stock", 0)
    for col in ("current_stock", "reserved_stock"):
        c.log(col, (c.df[col] < 0).sum(), "fixed", "Negative stock set to 0.")
        c.df[col] = c.df[col].clip(lower=0)
    c.fill("warehouse_location", "Main", "Missing warehouse set to 'Main'.")
    c.df["warehouse_location"] = c.df["warehouse_location"].astype(str).str.strip()
    c.fill("last_updated", pd.Timestamp.today().strftime("%Y-%m-%d"), "Missing date set to today.")
    c.date("last_updated")
    unreadable = c.df["last_updated"].isna()
    c.df["last_updated"] = c.df["last_updated"].fillna(pd.Timestamp.today().normalize())
    c.log("last_updated", unreadable.sum(), "fixed", "Unreadable date set to today.")
    c.reject(c.df.duplicated(["product_id", "warehouse_location"], keep="last"), "product_id",
             "A later row gives the stock for the same product and warehouse.")
    # Reserved may exceed current: that is a real backlog, so available can be negative.
    c.df["available_stock"] = c.df["current_stock"] - c.df["reserved_stock"]
    return c.finish(
        ["product_id", "current_stock", "reserved_stock", "available_stock",
         "warehouse_location", "last_updated"],
        ["current_stock", "reserved_stock", "available_stock"])


def clean_suppliers(raw: pd.DataFrame, products: pd.DataFrame) -> CleaningResult:
    c = Cleaner(raw, "suppliers")
    c.drop_exact_duplicates()
    c.product_id(set(products["product_id"]))
    c.reject(blank(c.df["supplier_id"]), "supplier_id", "Missing supplier ID.")
    c.df["supplier_id"] = c.df["supplier_id"].astype(str).str.strip()
    c.reject(c.df["supplier_id"].duplicated(), "supplier_id",
             "Supplier ID appears more than once (use one ID per supplier and product).")
    c.fill("supplier_name", c.df["supplier_id"], "Missing name replaced by the supplier ID.")
    c.number("lead_time", settings.default_lead_time)
    c.number("minimum_order_quantity", 1)
    c.number("supplier_cost",
             c.df["product_id"].map(products.set_index("product_id")["unit_cost"]))
    for col, floor in (("lead_time", 0), ("minimum_order_quantity", 1), ("supplier_cost", 0)):
        c.log(col, (c.df[col] < floor).sum(), "fixed", f"Values below {floor} raised to {floor}.")
        c.df[col] = c.df[col].clip(lower=floor)
    return c.finish(
        ["supplier_id", "supplier_name", "product_id", "lead_time", "minimum_order_quantity",
         "supplier_cost"],
        ["lead_time", "minimum_order_quantity"])


def clean_production(raw: pd.DataFrame, products: pd.DataFrame) -> CleaningResult:
    c = Cleaner(raw, "production")
    c.drop_exact_duplicates()
    c.product_id(set(products["product_id"]))
    c.date("production_date")
    c.reject(c.df["production_date"].isna(), "production_date", "Missing or unreadable date.")
    c.number("units_produced")
    c.reject(c.df["units_produced"].isna() | (c.df["units_produced"] < 0), "units_produced",
             "Units produced is missing or negative.")
    c.number("production_cost", (c.df["units_produced"] * c.df["product_id"].map(
        products.set_index("product_id")["production_cost"])))
    c.number("production_capacity", c.df["units_produced"])
    low = c.df["production_capacity"] < c.df["units_produced"]
    c.df["production_capacity"] = c.df["production_capacity"].mask(low, c.df["units_produced"])
    c.log("production_capacity", low.sum(), "fixed",
          "Capacity below the units produced raised to match.")
    made_up = ("PR-" + c.df["product_id"].astype(str) + "-"
               + c.df["production_date"].dt.strftime("%Y%m%d"))
    c.fill("production_id", made_up, "Missing production ID generated.")
    c.df["production_id"] = c.df["production_id"].astype(str).str.strip()
    c.reject(c.df["production_id"].duplicated(), "production_id",
             "Production ID appears more than once.")
    return c.finish(
        ["production_id", "product_id", "production_date", "units_produced", "production_cost",
         "production_capacity"],
        ["units_produced", "production_capacity"])
