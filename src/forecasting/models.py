"""The forecasting models. All share the same two methods:

    fit(panel)        learn from history
    predict(horizon)  DataFrame: one row per future day, one column per product
"""
from __future__ import annotations

import logging
import warnings
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from config.settings import settings
from config.sources import active
from src.features.engineering import Panel, prediction_examples, training_examples

BASELINES = ("Moving Average", "Seasonal Naive")
TRAINING_CELLS = 120_000  # beyond this many product-days, use fewer training origins


class Forecaster:
    name = "base"

    def fit(self, panel: Panel) -> "Forecaster":
        self.panel = panel
        return self

    def _dates(self, horizon: int) -> pd.DatetimeIndex:
        return pd.date_range(self.panel.end + pd.Timedelta(days=1), periods=horizon, name="date")

    def predict(self, horizon: int) -> pd.DataFrame:
        raise NotImplementedError


class MovingAverage(Forecaster):
    """Baseline: every future day equals the average of the last 28 days."""

    name = "Moving Average"

    def predict(self, horizon: int) -> pd.DataFrame:
        average = self.panel.units.tail(28).mean().fillna(0)
        return pd.DataFrame(np.tile(average.to_numpy(), (horizon, 1)),
                            index=self._dates(horizon), columns=average.index)


class SeasonalNaive(Forecaster):
    """Baseline: recent level x weekday pattern x last year's seasonal pattern."""

    name = "Seasonal Naive"

    def predict(self, horizon: int) -> pd.DataFrame:
        out = {p: level * x["weekday_ratio"].to_numpy() * x["last_year_ratio"].to_numpy()
               for p, (x, level) in prediction_examples(self.panel, horizon).items()}
        return pd.DataFrame(out).set_axis(self._dates(horizon))


class Naive(Forecaster):
    """Baseline: every future day equals the last known day."""

    name = "Naive"

    def predict(self, horizon: int) -> pd.DataFrame:
        last = self.panel.units.iloc[-1].fillna(0)
        return pd.DataFrame(np.tile(last.to_numpy(), (horizon, 1)),
                            index=self._dates(horizon), columns=last.index)


class WeeklyNaive(Forecaster):
    """Baseline: the textbook seasonal naive. Each day repeats the same weekday of last week."""

    name = "Weekly Naive"

    def predict(self, horizon: int) -> pd.DataFrame:
        week = self.panel.units.tail(7).fillna(0)
        return pd.DataFrame(week.to_numpy()[np.arange(horizon) % 7],
                            index=self._dates(horizon), columns=week.columns)


def origin_step(cells: int) -> int:
    """Days between training origins: 5, or more for large datasets (never a multiple of 7,
    which would show the model one weekday only)."""
    step = max(5, round(5 * cells / TRAINING_CELLS))
    return step + 1 if step % 7 == 0 else step


class MLForecaster(Forecaster):
    """Any scikit-learn style regressor trained on all products together."""

    def __init__(self, name: str, make_estimator: Callable, params: dict | None = None):
        self.name, self.make_estimator, self.params = name, make_estimator, params or {}

    def fit(self, panel: Panel) -> "MLForecaster":
        self.panel = panel
        x, y, w = training_examples(panel, settings.max_horizon, settings.random_seed,
                                    origin_step=origin_step(panel.units.size), min_history=settings.min_history_days)
        self.columns = list(x.columns)
        self.estimator = self.make_estimator(**self.params)
        key = ("linearregression__sample_weight" if hasattr(self.estimator, "steps")
               else "sample_weight")
        self.estimator.fit(x.to_numpy(dtype=float), y, **{key: w})
        return self

    def predict(self, horizon: int) -> pd.DataFrame:
        examples = prediction_examples(self.panel, horizon)
        x = np.vstack([e[0][self.columns].to_numpy(dtype=float) for e in examples.values()])
        ratio = np.maximum(self.estimator.predict(x), 0).reshape(len(examples), horizon)
        level = np.stack([e[1] for e in examples.values()])
        return pd.DataFrame((ratio * level).T, index=self._dates(horizon),
                            columns=list(examples))

    def feature_importance(self) -> pd.Series:
        """Permutation importance: how much worse the model gets when a feature is shuffled."""
        x, y, w = training_examples(self.panel, settings.max_horizon, settings.random_seed + 1,
                                    origin_step=5 * origin_step(self.panel.units.size) + 1
                                    if self.panel.units.size > TRAINING_CELLS else 25, min_history=settings.min_history_days)
        result = permutation_importance(
            self.estimator, x[self.columns].to_numpy(dtype=float), y, sample_weight=w,
            scoring="neg_mean_absolute_error", n_repeats=2, max_samples=.5, random_state=SEED)
        return pd.Series(result.importances_mean, index=self.columns).sort_values(ascending=False)


class ProphetForecaster(Forecaster):
    """Prophet: one model per product, with the data source's public holidays."""

    name = "Prophet"

    def fit(self, panel: Panel) -> "ProphetForecaster":
        import cmdstanpy  # noqa: F401  (imported first: importing it resets its log level)
        from prophet import Prophet

        logging.getLogger("cmdstanpy").disabled = True
        logging.getLogger("prophet").setLevel(logging.ERROR)
        warnings.filterwarnings("ignore", message="Requested Holidays are available only")
        self.panel, self.fitted = panel, {}
        for product in panel.units.columns:
            y = panel.units[product].dropna()
            model = Prophet(seasonality_mode="multiplicative", weekly_seasonality=True,
                            yearly_seasonality=len(y) >= 365, daily_seasonality=False,
                            uncertainty_samples=0)
            if active().country:
                model.add_country_holidays(active().country)
            model.fit(pd.DataFrame({"ds": y.index, "y": y.to_numpy()}))
            self.fitted[product] = model
        return self

    def predict(self, horizon: int) -> pd.DataFrame:
        dates = self._dates(horizon)
        future = pd.DataFrame({"ds": dates})
        return pd.DataFrame({p: np.maximum(m.predict(future)["yhat"].to_numpy(), 0)
                             for p, m in self.fitted.items()}, index=dates)


# ------------------------------------------------------------ model catalogue
SEED = settings.random_seed


def _linear(**kw):
    return make_pipeline(StandardScaler(), LinearRegression(**kw))


def _forest(**kw):
    return RandomForestRegressor(n_estimators=150, n_jobs=-1, random_state=SEED, **kw)


def _boosting(**kw):
    return HistGradientBoostingRegressor(random_state=SEED, **kw)


def _xgboost(**kw):
    return XGBRegressor(subsample=.8, colsample_bytree=.8, n_jobs=-1, random_state=SEED, **kw)


# name -> (estimator factory, settings tried during tuning)
ML_MODELS: dict[str, tuple[Callable, list[dict]]] = {
    "Linear Regression": (_linear, [{}]),
    "Random Forest": (_forest, [
        {"min_samples_leaf": leaf, "max_features": mf} for leaf in (10, 30) for mf in (.4, .7)]),
    "Gradient Boosting": (_boosting, [
        {"learning_rate": .05, "max_iter": n, "max_leaf_nodes": 15, "min_samples_leaf": 60}
        for n in (150, 300)]),
    "XGBoost": (_xgboost, [
        {"max_depth": d, "n_estimators": n, "learning_rate": .05, "min_child_weight": 20}
        for d in (3, 5) for n in (150, 300)]),
}


def build(name: str, params: dict | None = None) -> Forecaster:
    """Create a model by name."""
    if name == "Moving Average":
        return MovingAverage()
    if name == "Seasonal Naive":
        return SeasonalNaive()
    if name == "Naive":
        return Naive()
    if name == "Weekly Naive":
        return WeeklyNaive()
    if name == "Prophet":
        return ProphetForecaster()
    return MLForecaster(name, ML_MODELS[name][0], params)


def prophet_available() -> bool:
    try:
        import prophet  # noqa: F401
        return True
    except Exception:
        return False
