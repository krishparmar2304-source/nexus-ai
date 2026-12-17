"""Feature engineering for demand forecasting.

How leakage is avoided
----------------------
Every training example has an *origin* (the last day we are allowed to know) and a
*horizon* h (how many days ahead we predict). All demand, price and discount
features are computed from days up to and including the origin. The only things
taken from the target day are calendar facts, which are known in advance.

The model predicts ``demand on the target day / recent demand level``. Working
with a ratio lets one model learn from fast and slow sellers together.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.features.calendar import days_to_festival, extra_features, is_holiday

LEVEL_DAYS = 56   # window that defines a product's "recent level"
MIN_LEVEL = 0.5   # avoids dividing by zero for very slow products


@dataclass
class Panel:
    """Daily history. Rows are dates, columns are product IDs."""

    units: pd.DataFrame      # NaN before a product's first sale, 0 on days without sales
    price: pd.DataFrame
    discount: pd.DataFrame
    category: dict[str, str]

    @property
    def end(self) -> pd.Timestamp:
        return self.units.index[-1]

    @property
    def history_days(self) -> pd.Series:
        return self.units.notna().sum()

    def until(self, date: pd.Timestamp) -> "Panel":
        """The panel as it looked on a past date (nothing later is included)."""
        return Panel(self.units.loc[:date], self.price.loc[:date], self.discount.loc[:date],
                     self.category)

    def keep(self, products: list[str]) -> "Panel":
        return Panel(self.units[products], self.price[products], self.discount[products],
                     self.category)


def cap_outliers(sales: pd.DataFrame) -> pd.Series:
    """Quantities with flagged outliers reduced to the product's largest normal sale."""
    normal_max = sales[~sales["is_outlier"]].groupby("product_id")["quantity_sold"].max()
    cap = sales["product_id"].map(normal_max)
    quantity = sales["quantity_sold"].astype(float)
    return quantity.where(~sales["is_outlier"] | cap.isna(), np.minimum(quantity, cap))


def build_panel(sales: pd.DataFrame, as_of: pd.Timestamp | None = None) -> Panel:
    """Turn transactions into a complete daily history for every product."""
    if as_of is not None:
        sales = sales[sales["date"] <= as_of]
    if sales.empty:
        raise ValueError("There are no sales to build a history from.")
    df = sales.assign(quantity=cap_outliers(sales),
                      date=sales["date"].astype("datetime64[ns]"))
    days = pd.date_range(df["date"].min(), df["date"].max(), name="date")

    def wide(column: str, how: str) -> pd.DataFrame:
        return df.pivot_table(index="date", columns="product_id", values=column,
                              aggfunc=how).reindex(days)

    units = wide("quantity", "sum")
    started = units.notna().cummax()          # True from the first sale onwards
    units = units.fillna(0.0).where(started)  # a day without sales is a real zero
    return Panel(units, wide("unit_price", "mean").ffill(),
                 wide("discount", "mean").fillna(0.0),
                 df.groupby("product_id")["category"].first().to_dict())


class _Series:
    """One product's history with fast trailing averages."""

    def __init__(self, panel: Panel, product: str):
        y = panel.units[product]
        first = int(np.argmax(y.notna().to_numpy()))
        self.y = y.to_numpy()[first:]
        self.dates = y.index[first:]
        self.n = len(self.y)
        self.sums = {
            "y": np.r_[0.0, np.cumsum(self.y)],
            "price": np.r_[0.0, np.cumsum(panel.price[product].to_numpy()[first:])],
            "disc": np.r_[0.0, np.cumsum(panel.discount[product].to_numpy()[first:])],
        }
        # Average of the last 8 same-weekday values, for every day.
        s = pd.Series(self.y)
        self.same_weekday = (s.groupby(np.arange(self.n) % 7)
                             .transform(lambda g: g.rolling(8, min_periods=1).mean()).to_numpy())

    def mean(self, start: np.ndarray, end: np.ndarray, what: str = "y") -> np.ndarray:
        """Average over days start..end (inclusive), clipped to the history."""
        cs = self.sums[what]
        a, b = np.clip(start, 0, self.n - 1), np.clip(end, 0, self.n - 1)
        return (cs[b + 1] - cs[a]) / (b - a + 1)


def _features(s: _Series, t: np.ndarray, h: np.ndarray, calendar: dict, offset: int,
              category: str, categories: list[str]) -> tuple[dict, np.ndarray]:
    """Features for origins t and horizons h (both arrays). Returns (features, level)."""
    level = np.maximum(s.mean(t - LEVEL_DAYS + 1, t), MIN_LEVEL)
    target = t + h
    weekday_source = np.maximum(t - (t - target) % 7, 0)

    # The same period last year, relative to last year's level at this point.
    ly_origin = t - 364
    has_ly = ly_origin >= 27
    ly_level = np.where(has_ly, np.maximum(
        s.mean(ly_origin - LEVEL_DAYS + 1, np.maximum(ly_origin, 0)), MIN_LEVEL), 1.0)
    ly_day = target - 364
    ly_ratio = np.where(has_ly, s.mean(ly_day - 3, np.minimum(ly_day + 3, t)) / ly_level, 1.0)
    yoy = np.where(has_ly, level / ly_level, 1.0)

    cal = {k: v[offset + target] for k, v in calendar.items()}
    f = {
        "horizon": h,
        "level_log": np.log1p(level),
        "ratio_7": s.mean(t - 6, t) / level,
        "ratio_28": s.mean(t - 27, t) / level,
        "momentum": np.clip(s.mean(t - 27, t) / np.maximum(s.mean(t - 55, t - 28), MIN_LEVEL), 0, 4),
        "weekday_ratio": s.same_weekday[weekday_source] / level,
        "last_year_ratio": np.clip(ly_ratio, 0, 6),
        "has_last_year": has_ly.astype(float),
        "yoy_growth": np.clip(yoy, 0, 4),
        "last_year_diwali": np.where(has_ly, calendar["diwali"][np.maximum(offset + ly_day, 0)], 45),
        "price_ratio": s.mean(t - 27, t, "price") / np.maximum(s.mean(t - 179, t, "price"), 0.01),
        "discount_28": s.mean(t - 27, t, "disc"),
        "discount_7": s.mean(t - 6, t, "disc"),
        **cal,
    }
    for c in categories:
        mine = float(c == category)
        f[f"cat_{c}"] = np.full(len(t), mine)
        f[f"cat_{c}_sin"] = mine * cal["year_sin"]
        f[f"cat_{c}_cos"] = mine * cal["year_cos"]
    return f, level


def make_calendar(dates: pd.DatetimeIndex) -> dict[str, np.ndarray]:
    angle = 2 * np.pi * dates.day_of_year.to_numpy() / 365.25
    diwali = days_to_festival(dates)  # Diwali or Christmas, depending on the data source
    return {
        "weekday": dates.day_of_week.to_numpy(dtype=float),
        "weekend": (dates.day_of_week >= 5).astype(float),
        "month": dates.month.to_numpy(dtype=float),
        "year_sin": np.sin(angle), "year_cos": np.cos(angle),
        "diwali": diwali,
        "diwali_rush": ((diwali >= 0) & (diwali <= 21)).astype(float),
        "holiday": is_holiday(dates),
        **extra_features(dates),  # nothing unless a dataset switches them on
    }


def _calendar_for(panel: Panel, extra_days: int) -> dict[str, np.ndarray]:
    start = panel.units.index[0]
    return make_calendar(pd.date_range(start, panel.end + pd.Timedelta(days=extra_days)))


def training_examples(panel: Panel, max_horizon: int, seed: int, origin_step: int = 5,
                      horizons_per_origin: int = 12,
                      min_history: int = 90) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Build (X, y, weight). Every target lies inside the panel."""
    rng = np.random.default_rng(seed)
    categories = sorted(set(panel.category.values()))
    calendar = _calendar_for(panel, max_horizon)
    xs, ys, ws = [], [], []
    for product in panel.units.columns:
        if panel.units[product].isna().all():
            continue
        s = _Series(panel, product)
        origins = np.arange(min_history - 1, s.n - 1, origin_step)
        if not len(origins):
            continue
        t = np.repeat(origins, horizons_per_origin)
        h = rng.integers(1, max_horizon + 1, len(t))
        ok = t + h < s.n
        t, h = t[ok], h[ok]
        if not len(t):
            continue
        f, level = _features(s, t, h, calendar, len(panel.units) - s.n,
                             panel.category[product], categories)
        xs.append(pd.DataFrame(f))
        ys.append(np.clip(s.y[t + h] / level, 0, 8))
        ws.append(np.sqrt(level))
    if not xs:
        raise ValueError("Not enough history to build training examples.")
    return pd.concat(xs, ignore_index=True), np.concatenate(ys), np.concatenate(ws)


def prediction_examples(panel: Panel, horizon: int) -> dict[str, tuple[pd.DataFrame, np.ndarray]]:
    """For each product: features for the next ``horizon`` days, and the recent level."""
    categories = sorted(set(panel.category.values()))
    calendar = _calendar_for(panel, horizon)
    h = np.arange(1, horizon + 1)
    out = {}
    for product in panel.units.columns:
        s = _Series(panel, product)
        f, level = _features(s, np.full(horizon, s.n - 1), h, calendar, len(panel.units) - s.n,
                             panel.category[product], categories)
        out[product] = (pd.DataFrame(f), level)
    return out
