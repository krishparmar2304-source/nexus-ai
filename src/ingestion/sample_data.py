"""Generate a realistic, reproducible sample dataset.

The company is fictional: an Indian home-appliance manufacturer and retailer.
Daily demand is simulated from trend x season x weekday x festival x promotion x
random noise, so the models have real patterns to find. About 2 % of the sales
rows are deliberately broken so that the cleaning pipeline has work to do.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.features.calendar import days_to_diwali

START, END, SEED = "2023-12-01", "2026-11-30", 42

# Monthly demand multipliers, January..December
SEASONS = {
    "cooling": [.35, .55, .95, 1.55, 1.95, 1.70, 1.15, .90, .80, .70, .45, .35],
    "heating": [1.90, 1.35, .70, .35, .25, .25, .35, .40, .55, .95, 1.60, 2.05],
    "kitchen": [.95, .95, 1.00, 1.00, 1.05, .95, .90, .95, 1.05, 1.10, 1.10, 1.00],
    "flat": [1.0] * 12,
    "furniture": [1.05, 1.10, 1.10, 1.00, .95, .85, .80, .85, 1.00, 1.15, 1.15, 1.00],
}
# How strongly the Diwali season lifts each category
FESTIVAL = {"Kitchen Appliances": .7, "Cooling": .1, "Heating": .2, "Furniture": .6,
            "Lighting": 1.5, "Personal Care": .4}

# id, name, category, price, unit cost, production cost, lead days, sourcing, base units/day,
# yearly growth, season, stock cover in days, capacity vs. busy-week demand, batch
PRODUCTS = [
    ("P001", "Mixer Grinder 750W", "Kitchen Appliances", 3499, 2150, 1500, 10, "make", 22, .12, "kitchen", 34, 1.30, 25),
    ("P002", "Induction Cooktop", "Kitchen Appliances", 2799, 1800, 1250, 10, "make", 18, .15, "kitchen", 9, 1.15, 25),
    ("P003", "Electric Kettle 1.5L", "Kitchen Appliances", 1199, 690, 450, 7, "make", 30, .08, "kitchen", 40, 1.30, 50),
    ("P004", "Air Fryer 4L", "Kitchen Appliances", 6499, 4300, 0, 25, "buy", 10, .45, "kitchen", 14, 0, 20),
    ("P005", "Pop-up Toaster", "Kitchen Appliances", 1599, 1020, 700, 10, "make", 12, -.05, "kitchen", 130, 1.40, 25),
    ("P006", "Ceiling Fan 1200mm", "Cooling", 2299, 1500, 1050, 12, "make", 34, .06, "cooling", 160, 1.20, 50),
    ("P007", "Air Cooler 40L", "Cooling", 8999, 6200, 4500, 18, "make", 9, .10, "cooling", 210, 1.20, 10),
    ("P008", "Pedestal Fan", "Cooling", 2699, 1790, 1250, 12, "make", 14, .04, "cooling", 70, 1.25, 25),
    ("P009", "Table Fan", "Cooling", 1499, 1010, 0, 15, "buy", 11, -.12, "cooling", 180, 0, 25),
    ("P010", "Room Heater 2000W", "Heating", 2499, 1580, 1100, 14, "make", 20, .10, "heating", 8, .62, 25),
    ("P011", "Oil Filled Radiator", "Heating", 9499, 6600, 0, 30, "buy", 5, .18, "heating", 16, 0, 10),
    ("P012", "Water Heater 15L", "Heating", 7499, 5100, 3600, 15, "make", 11, .09, "heating", 21, .95, 10),
    ("P013", "Immersion Rod", "Heating", 699, 430, 280, 8, "make", 26, -.04, "heating", 30, 1.20, 50),
    ("P014", "Office Chair", "Furniture", 6999, 4500, 3100, 15, "make", 8, .10, "furniture", 38, 1.35, 10),
    ("P015", "Study Table", "Furniture", 8499, 5900, 4100, 18, "make", 5, .05, "furniture", 44, 1.35, 5),
    ("P016", "Bookshelf 5-Tier", "Furniture", 5499, 4650, 3300, 18, "make", 4, -.22, "furniture", 150, 1.50, 5),
    ("P017", "Folding Bed", "Furniture", 11999, 8300, 0, 28, "buy", 3, .07, "furniture", 48, 0, 5),
    ("P018", "LED Bulb 9W (Pack of 4)", "Lighting", 449, 265, 170, 6, "make", 60, .10, "flat", 24, 1.25, 100),
    ("P019", "LED Batten 20W", "Lighting", 399, 235, 150, 6, "make", 36, .14, "flat", 36, 1.25, 100),
    ("P020", "Decorative String Lights", "Lighting", 599, 290, 0, 20, "buy", 15, .16, "flat", 120, 0, 50),
    ("P021", "Hair Dryer 1800W", "Personal Care", 1399, 820, 550, 9, "make", 16, .09, "flat", 33, 1.30, 25),
    ("P022", "Beard Trimmer", "Personal Care", 1799, 1050, 0, 21, "buy", 21, .30, "flat", 17, 0, 50),
    ("P023", "Hair Straightener", "Personal Care", 1999, 1230, 830, 9, "make", 13, -.30, "flat", 75, 1.40, 25),
    ("P024", "Smart Air Purifier", "Personal Care", 12999, 8900, 0, 30, "buy", 5, .30, "flat", 35, 0, 5),
]
NEW_PRODUCT, LAUNCH = "P024", "2026-10-16"  # launched too recently for ML forecasting

REGIONS = {"North": .28, "West": .26, "South": .24, "East": .13, "Central": .09}
CHANNELS = {"Online": .42, "Retail Store": .36, "Distributor": .22}
WEEKDAY = np.array([.90, .88, .92, .96, 1.06, 1.22, 1.12])  # Monday..Sunday


def _season(dates: pd.DatetimeIndex, key: str) -> np.ndarray:
    """Monthly multipliers interpolated so demand does not jump on the 1st."""
    months = np.array(SEASONS[key])
    padded = np.r_[months[-1], months, months[0]]
    position = np.asarray(dates.month + (dates.day - 15) / dates.days_in_month, dtype=float)
    return np.interp(position, np.arange(14), padded)


def _simulate_product(p: tuple, dates: pd.DatetimeIndex, rng) -> pd.DataFrame:
    pid, _, category, price, _, _, _, _, base, growth, season = p[:11]
    n, years = len(dates), np.arange(len(dates)) / 365

    # Promotions: about six 7-day windows a year
    discount = np.zeros(n)
    for start in rng.choice(n, size=int(6 * n / 365), replace=False):
        discount[start : start + 7] = rng.choice([.10, .15, .20, .25])

    noise = np.zeros(n)  # slow random drift in popularity
    for i in range(1, n):
        noise[i] = .97 * noise[i - 1] + rng.normal(0, .02)

    festival = 1 + FESTIVAL[category] * np.exp(-(((days_to_diwali(dates) - 10) / 10) ** 2))
    mean = (base * (1 + growth) ** (years - years[-1] / 2) * _season(dates, season)
            * WEEKDAY[dates.day_of_week] * festival * (1 + 2 * discount) * np.exp(noise))
    units = rng.poisson(rng.gamma(14, mean / 14))

    # List prices rise 4 % every April; today's price is the one in the product table
    april_steps = np.asarray(dates.year) + (np.asarray(dates.month) >= 4)
    list_price = np.round(price / 1.04 ** (april_steps[-1] - april_steps))
    frame = pd.DataFrame({"date": dates, "product_id": pid, "units": units,
                          "list_price": list_price, "promo": discount})
    return frame[frame["date"] >= LAUNCH] if pid == NEW_PRODUCT else frame


def _split_into_transactions(daily: pd.DataFrame, rng) -> pd.DataFrame:
    daily = daily[daily["units"] > 0].reset_index(drop=True)
    parts = np.minimum(daily["units"].to_numpy(), 1 + rng.poisson(1.2, len(daily)))
    rows = daily.loc[np.repeat(daily.index, parts)].copy()
    rows["quantity_sold"] = np.concatenate(
        [1 + rng.multinomial(u - k, np.ones(k) / k) for u, k in zip(daily["units"], parts)])
    n = len(rows)
    rows["region"] = rng.choice(list(REGIONS), n, p=list(REGIONS.values()))
    rows["sales_channel"] = rng.choice(list(CHANNELS), n, p=list(CHANNELS.values()))
    trade = np.where(rows["sales_channel"] == "Distributor", .05, 0.0)
    rows["discount"] = np.round(np.maximum(rows["promo"], trade), 2)
    rows["unit_price"] = rows["list_price"]
    rows["revenue"] = (rows["quantity_sold"] * rows["unit_price"] * (1 - rows["discount"])).round(2)
    rows = rows.sort_values("date", kind="stable").reset_index(drop=True)
    rows["transaction_id"] = [f"T{i:06d}" for i in range(1, n + 1)]
    return rows[["transaction_id", "date", "product_id", "quantity_sold", "unit_price", "revenue",
                 "discount", "region", "sales_channel"]]


def add_defects(sales: pd.DataFrame, rng) -> pd.DataFrame:
    """Break a few rows the way real exports are broken."""
    df = sales.copy()
    df["date"] = df["date"].dt.strftime("%Y-%m-%d")
    df = df.astype(object)
    order, used = rng.permutation(len(df)), 0

    def pick(share: float = 0, count: int = 0):
        nonlocal used
        k = count or int(len(df) * share)
        chosen = order[used : used + k]
        used += k
        return chosen

    col = df.columns.get_loc
    df.iloc[pick(.0010), col("product_id")] = None
    df.iloc[pick(.0008), col("date")] = None
    df.iloc[pick(.0025), col("unit_price")] = None
    df.iloc[pick(.0020), col("region")] = None
    df.iloc[pick(count=8), col("product_id")] = "P999"        # not in the product list
    i = pick(.0010)
    df.iloc[i, col("quantity_sold")] = -df.iloc[i, col("quantity_sold")]
    i = pick(.0040)
    df.iloc[i, col("product_id")] = [f" {v.lower()} " for v in df.iloc[i, col("product_id")]]
    i = pick(.0060)                                            # Indian dd/mm/yyyy dates
    df.iloc[i, col("date")] = [f"{v[8:]}/{v[5:7]}/{v[:4]}" for v in df.iloc[i, col("date")]]
    i = pick(count=12)                                         # typing errors: far too many units
    df.iloc[i, col("quantity_sold")] = df.iloc[i, col("quantity_sold")] * 50
    df.iloc[i, col("revenue")] = df.iloc[i, col("revenue")] * 50
    duplicates = df.iloc[pick(.0030)]
    return pd.concat([df, duplicates], ignore_index=True)


def generate() -> dict[str, pd.DataFrame]:
    """Return the five sample tables."""
    rng = np.random.default_rng(SEED)
    dates = pd.date_range(START, END)
    daily = pd.concat([_simulate_product(p, dates, rng) for p in PRODUCTS], ignore_index=True)

    products, suppliers, inventory, production = [], [], [], []
    for p in PRODUCTS:
        (pid, name, cat, price, cost, prod_cost, lead, sourcing, _, _, _, cover, cap, batch) = p
        d = daily[daily["product_id"] == pid].set_index("date")["units"]
        recent = max(d.tail(30).mean(), 1)
        products.append((pid, name, cat, price, cost, prod_cost, int(recent * lead * 1.2), lead,
                         sourcing, batch))
        suppliers.append((f"S{pid[1:]}", f"{name.split()[0]} Supply Co. {pid[1:]}", pid, lead,
                          batch * 2, round(cost * (.97 if sourcing == "buy" else 1.12), 2)))

        stock = int(recent * cover)
        for warehouse, share in (("Mumbai DC", .6), ("Delhi DC", .4)):
            current = int(stock * share)
            inventory.append((pid, warehouse, current, int(current * rng.uniform(.02, .10)), END))

        if sourcing == "make":
            weekly = d.resample("W-MON", label="left", closed="left").sum()
            capacity = max(batch, int(np.ceil(weekly.quantile(.95) * cap / batch)) * batch)
            for week, sold in weekly.items():
                if week + pd.Timedelta(days=6) > dates[-1]:
                    continue  # the last week is not finished yet
                made = int(min(capacity, max(0, sold * rng.normal(1.0, .08))))
                production.append((f"PR-{pid}-{week:%Y%m%d}", pid, f"{week:%Y-%m-%d}", made,
                                   round(made * prod_cost, 2), capacity))

    return {
        "products": pd.DataFrame(products, columns=[
            "product_id", "product_name", "category", "unit_price", "unit_cost",
            "production_cost", "reorder_level", "lead_time_days", "sourcing", "min_batch_size"]),
        "suppliers": pd.DataFrame(suppliers, columns=[
            "supplier_id", "supplier_name", "product_id", "lead_time",
            "minimum_order_quantity", "supplier_cost"]),
        "inventory": pd.DataFrame(inventory, columns=[
            "product_id", "warehouse_location", "current_stock", "reserved_stock",
            "last_updated"]),
        "sales": add_defects(_split_into_transactions(daily, rng), rng),
        "production": pd.DataFrame(production, columns=[
            "production_id", "product_id", "production_date", "units_produced",
            "production_cost", "production_capacity"]),
    }


def write_sample_files(folder: Path) -> None:
    """Write the sample CSVs and a short template of each for users to copy."""
    templates = folder / "templates"
    templates.mkdir(parents=True, exist_ok=True)
    for name, df in generate().items():
        df.to_csv(folder / f"{name}.csv", index=False)
        df.dropna().head(5).to_csv(templates / f"{name}_template.csv", index=False)
