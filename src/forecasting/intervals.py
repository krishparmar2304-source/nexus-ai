"""Prediction intervals built from the model's own past mistakes.

Backtest errors are scaled by (prediction + 1)^0.75, because bigger forecasts have
bigger errors. The 10th and 90th percentiles of those errors give an 80 % interval.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from config.settings import settings

POWER = 0.75
MIN_POINTS = 60  # fewer errors than this: use the errors of all keys together
TAILS = ((1 - settings.interval_coverage) / 2, (1 + settings.interval_coverage) / 2)


def _scale(predicted):
    return (np.asarray(predicted, dtype=float) + 1) ** POWER


def fit_intervals(errors: pd.DataFrame) -> dict[str, tuple[float, float]]:
    """``errors`` needs key, actual, predicted. Returns {key: (low, high)}; '*' is pooled."""
    z = (errors["actual"] - errors["predicted"]) / _scale(errors["predicted"])
    out = {"*": tuple(z.quantile(list(TAILS)))}
    for key, values in z.groupby(errors["key"]):
        if len(values) >= MIN_POINTS:
            out[key] = tuple(values.quantile(list(TAILS)))
    return out


def apply_interval(predicted, key: str, intervals: dict) -> tuple[np.ndarray, np.ndarray]:
    low, high = intervals.get(key, intervals["*"])
    p, scale = np.asarray(predicted, dtype=float), _scale(predicted)
    return np.maximum(0, np.minimum(p, p + low * scale)), np.maximum(p, p + high * scale)


def total_error_range(windows: pd.DataFrame) -> tuple[float, float, int]:
    """Range of relative error for period totals, from backtest windows.

    Returns (low, high, n): for example (-0.1, 0.2, 12) means the actual total was
    typically between 10 % below and 20 % above the forecast, based on 12 windows.
    """
    w = windows[windows["predicted"] > 0]
    if w.empty:
        return 0.0, 0.0, 0
    relative = w["actual"] / w["predicted"] - 1
    low, high = relative.quantile(list(TAILS))
    return min(0.0, float(low)), max(0.0, float(high)), len(relative)


def coverage(errors: pd.DataFrame, intervals: dict) -> float:
    """Share of actual values that fell inside the interval."""
    inside = []
    for key, g in errors.groupby("key"):
        low, high = apply_interval(g["predicted"], key, intervals)
        a = g["actual"].to_numpy()
        inside.append((a >= np.floor(low)) & (a <= np.ceil(high)))
    return float(np.concatenate(inside).mean())
