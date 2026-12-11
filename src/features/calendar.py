"""Calendar features: everything here is known in advance, so it can never leak."""
from __future__ import annotations

from functools import lru_cache

import holidays
import numpy as np
import pandas as pd

from config.sources import active


@lru_cache(maxsize=None)
def _holidays(country: str, year: int) -> dict:
    return dict(holidays.country_holidays(country, years=year).items())


@lru_cache(maxsize=None)
def diwali_date(year: int) -> pd.Timestamp | None:
    for day, name in _holidays("IN", year).items():
        if "diwali" in name.lower() or "deepavali" in name.lower():
            return pd.Timestamp(day)
    return None


def days_to_diwali(dates: pd.DatetimeIndex) -> np.ndarray:
    """Days until the nearest Diwali (negative = after it), clipped to +/-45."""
    return _days_to(dates, diwali_date)


def days_to_festival(dates: pd.DatetimeIndex) -> np.ndarray:
    """The same countdown for the active data source's main festival, if it has one."""
    festival = active().festival
    if festival == "Diwali":
        return days_to_diwali(dates)
    if festival == "Christmas":
        return _days_to(dates, lambda year: pd.Timestamp(year, 12, 25))
    return np.full(len(dates), 45.0)


def _days_to(dates: pd.DatetimeIndex, date_in) -> np.ndarray:
    years = range(dates.min().year - 1, dates.max().year + 2)
    festivals = [d for d in map(date_in, years) if d is not None]
    if not festivals:
        return np.full(len(dates), 45.0)
    gaps = np.stack([np.asarray((f - dates).days, dtype=float) for f in festivals])
    nearest = gaps[np.abs(gaps).argmin(axis=0), np.arange(len(dates))]
    return np.clip(nearest, -45, 45)


def is_holiday(dates: pd.DatetimeIndex) -> np.ndarray:
    country = active().country
    if country is None:
        return np.zeros(len(dates))
    days = {d for y in range(dates.min().year, dates.max().year + 1) for d in _holidays(country, y)}
    return np.array([d.date() in days for d in dates], dtype=float)
