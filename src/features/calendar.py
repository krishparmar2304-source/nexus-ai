"""Calendar features: everything here is known in advance, so it can never leak."""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache

import holidays
import numpy as np
import pandas as pd

from config.sources import active

# Extra calendar inputs, switched on by a dataset's training (M5 only so far).
EVENT_TYPES = ("Cultural", "National", "Religious", "Sporting")
SNAP_DAYS = {"CA": {1, 2, 3, 4, 5, 6, 7, 8, 9, 10},        # fixed days of the month,
             "TX": {1, 3, 5, 6, 7, 9, 11, 12, 13, 15},     # checked against M5's calendar
             "WI": {2, 3, 5, 6, 8, 9, 11, 12, 14, 15}}
_extra: ContextVar[dict | None] = ContextVar("nexus_extra_calendar", default=None)


@contextmanager
def extra_calendar(events: pd.DataFrame | None = None, snap_stores: dict[str, int] | None = None,
                   closed: tuple[tuple[int, int], ...] = ()):
    """Add calendar inputs inside a ``with`` block.

    ``events``: rows of (date, event_type). Days beyond the last listed date count as no event.
    ``snap_stores``: stores per state, giving the share of stores on a SNAP day.
    ``closed``: (month, day) pairs when every store is closed, such as (12, 25).
    """
    token = _extra.set({"events": events, "snap": snap_stores, "closed": closed})
    try:
        yield
    finally:
        _extra.reset(token)


def extra_features(dates: pd.DatetimeIndex) -> dict[str, np.ndarray]:
    extra = _extra.get()
    if extra is None:
        return {}
    out = {}
    if extra["events"] is not None:
        ev = extra["events"]
        for kind in EVENT_TYPES:
            days = pd.DatetimeIndex(ev.loc[ev["event_type"] == kind, "date"])
            out[f"event_{kind.lower()}"] = dates.isin(days).astype(float)
    if extra["snap"]:
        total = sum(extra["snap"].values())
        share = sum(n * dates.day.isin(SNAP_DAYS[state]) for state, n in extra["snap"].items())
        out["snap_share"] = np.asarray(share, dtype=float) / total
    if extra["closed"]:
        md = list(zip(dates.month, dates.day))
        out["closed"] = np.array([d in extra["closed"] for d in md], dtype=float)
    return out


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
