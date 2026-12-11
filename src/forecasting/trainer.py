"""Train, compare and select forecasting models.

1. Cut the history at several past dates ("origins"), 90 days apart.
2. At each origin, train every model on the past and predict the next 90 days.
3. The most recent origin is the TEST period. The earlier ones are VALIDATION.
4. The model with the lowest validation error becomes the champion. The test period
   is only used to report accuracy; it plays no part in choosing the model.
5. Retrain the champion on all data and forecast the next 90 days.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Callable

import joblib
import pandas as pd
from sqlalchemy import Engine

from config.settings import MODELS_DIR, settings
from database import repository as repo
from src.evaluation.metrics import compute_metrics, metrics_table, to_level
from src.features.engineering import Panel, build_panel
from src.forecasting.intervals import apply_interval, coverage, fit_intervals
from src.forecasting.models import ML_MODELS, build, prophet_available

MAX_FOLDS = 4           # 1 test period + up to 3 validation periods
MIN_TRAIN_DAYS = 180    # the shortest training history allowed in a backtest

BACKTEST_COLUMNS = ["model_name", "split", "origin", "product_id", "date", "actual", "predicted"]
FORECAST_COLUMNS = ["product_id", "forecast_date", "predicted_demand", "lower_bound",
                    "upper_bound", "model_name"]


class InsufficientDataError(ValueError):
    """There is too little history to forecast anything."""


@dataclass
class TrainingResult:
    champion: str
    metrics: pd.DataFrame
    backtest: pd.DataFrame
    forecasts: pd.DataFrame
    details: dict = field(default_factory=dict)
    model: object = None


def backtest_origins(panel: Panel) -> list[tuple[str, pd.Timestamp]]:
    """[('test', date), ('validation', date), ...], most recent first."""
    out = []
    for k in range(1, MAX_FOLDS + 1):
        origin = panel.end - pd.Timedelta(days=k * settings.max_horizon)
        if (origin - panel.units.index[0]).days + 1 >= MIN_TRAIN_DAYS:
            out.append(("test" if k == 1 else "validation", origin))
    return out


def _eligible(panel: Panel) -> list[str]:
    """Products with enough history for the ML models."""
    days = panel.history_days
    return list(days[days >= settings.min_history_days].index)


def _score(model, panel: Panel, origin: pd.Timestamp) -> pd.DataFrame:
    """Train on data up to the origin and predict the next 90 days."""
    past = panel.until(origin)
    past = past.keep(_eligible(past))
    predicted = model.fit(past).predict(settings.max_horizon)
    actual = panel.units.loc[predicted.index, predicted.columns]
    long = pd.DataFrame({"actual": actual.stack(), "predicted": predicted.stack()})
    long.index.names = ["date", "product_id"]
    return long.reset_index()


def tune(panel: Panel, origin: pd.Timestamp, log: Callable) -> tuple[dict, list[dict]]:
    """Pick each model's settings on one validation period. Returns (best, trials)."""
    best, trials = {}, []
    for name, (_, grid) in ML_MODELS.items():
        if len(grid) == 1:
            best[name] = grid[0]
            continue
        log(f"Tuning {name}")
        results = []
        for params in grid:
            bt = _score(build(name, params), panel, origin)
            wape = compute_metrics(bt["actual"], bt["predicted"])["wape"]
            results.append((wape, params))
            trials.append({"model": name, "params": params, "validation_wape": round(wape, 2)})
        best[name] = min(results, key=lambda r: r[0])[1]
    return best, trials


def _limited_history_forecast(panel: Panel, products: list[str]) -> list[pd.DataFrame]:
    """A plain average for new products, with a wide Poisson-style range."""
    frames = []
    dates = pd.date_range(panel.end + pd.Timedelta(days=1), periods=settings.max_horizon)
    for p in products:
        history = panel.units[p].dropna()
        mean, sd = history.tail(28).mean(), history.tail(28).std()
        spread = 1.28 * max(sd, mean ** .5)
        frames.append(pd.DataFrame({
            "product_id": p, "forecast_date": dates, "predicted_demand": mean,
            "lower_bound": max(0.0, mean - spread), "upper_bound": mean + spread,
            "model_name": "Moving Average (limited history)"}))
    return frames


def train(sales: pd.DataFrame, as_of: pd.Timestamp | None = None, use_prophet: bool = True,
          log: Callable[[str], None] = lambda message: None,
          baselines: tuple[str, ...] = ()) -> TrainingResult:
    """Run the full training procedure on cleaned sales.

    ``baselines`` adds simple models to the comparison (see models.build).
    """
    panel = build_panel(sales, as_of)
    days = panel.history_days
    eligible = _eligible(panel)
    limited = [p for p in days.index
               if settings.min_any_forecast_days <= days[p] < settings.min_history_days]
    skipped = [p for p in days.index if days[p] < settings.min_any_forecast_days]
    if not eligible and not limited:
        raise InsufficientDataError(
            f"At least {settings.min_any_forecast_days} days of sales are needed to forecast.")

    warnings = []
    if limited:
        warnings.append(f"Less than {settings.min_history_days} days of history, so a simple "
                        f"average is used: {', '.join(limited)}.")
    if skipped:
        warnings.append(f"Less than {settings.min_any_forecast_days} days of history, so no "
                        f"forecast is made: {', '.join(skipped)}.")

    origins = [(s, d) for s, d in backtest_origins(panel) if _eligible(panel.until(d))]
    validation = [d for s, d in origins if s == "validation"]
    frames, best, trials = [], {}, []

    if validation:
        # Tune on the oldest validation period, then backtest every model on all periods.
        best, trials = tune(panel, min(validation), log)
        names = ["Moving Average", "Seasonal Naive", *baselines, *ML_MODELS]
        if use_prophet and prophet_available():
            names.append("Prophet")
        for name in names:
            log(f"Backtesting {name}")
            for split, origin in origins:
                bt = _score(build(name, best.get(name)), panel, origin)
                frames.append(bt.assign(model_name=name, split=split, origin=origin))
    else:
        warnings.append("There is too little history to compare models (about 12 months are "
                        "needed), so the moving average is used and accuracy is unknown.")

    backtest = (pd.concat(frames, ignore_index=True)[BACKTEST_COLUMNS] if frames
                else pd.DataFrame(columns=BACKTEST_COLUMNS))
    metrics = metrics_table(backtest, panel.category, (1, *settings.horizons)) if frames else pd.DataFrame()

    champion, intervals, details = "Moving Average", {"*": (-1.0, 1.0)}, {}
    if frames:
        ranking = (metrics.query("split == 'validation' and level == 'product' and window_days == 1")
                   .set_index("model_name")["wape"].sort_values())
        champion = ranking.index[0]
        errors = backtest[backtest["model_name"] == champion]
        intervals = fit_intervals(to_level(errors, "product", panel.category))
        # Honest coverage: learn the interval on validation, check it on test.
        val, test = (to_level(errors[errors["split"] == s], "product", panel.category)
                     for s in ("validation", "test"))
        details["interval_coverage_test"] = round(coverage(test, fit_intervals(val)), 3)
        details["validation_ranking"] = ranking.round(2).to_dict()

    log(f"Training the final {champion} model on all data")
    model, future = None, []
    if eligible:
        model = build(champion, best.get(champion)).fit(panel.keep(eligible))
        predicted = model.predict(settings.max_horizon)
        for p in predicted.columns:
            low, high = apply_interval(predicted[p], p, intervals)
            future.append(pd.DataFrame({
                "product_id": p, "forecast_date": predicted.index,
                "predicted_demand": predicted[p].to_numpy(), "lower_bound": low,
                "upper_bound": high, "model_name": champion}))
        importance = getattr(model, "feature_importance", lambda: None)()
        if importance is not None:
            details["feature_importance"] = {k: round(float(v), 4)
                                             for k, v in importance.head(12).items()}
    future += _limited_history_forecast(panel, limited)

    details |= {"warnings": warnings, "best_params": best, "tuning_trials": trials,
                "champion_params": best.get(champion, {}),
                "periods": [{"split": s, "origin": f"{d:%Y-%m-%d}"} for s, d in origins],
                "data_start": f"{panel.units.index[0]:%Y-%m-%d}",
                "data_end": f"{panel.end:%Y-%m-%d}"}
    return TrainingResult(champion, metrics, backtest,
                          pd.concat(future, ignore_index=True)[FORECAST_COLUMNS], details, model)


def train_and_save(engine: Engine, as_of: pd.Timestamp | None = None, use_prophet: bool = True,
                   log: Callable[[str], None] = lambda message: None,
                   models_dir=MODELS_DIR, baselines: tuple[str, ...] = (),
                   select: Callable[[pd.DataFrame], pd.DataFrame] | None = None) -> TrainingResult:
    """Train on the database's sales and store the results there.

    ``select`` may narrow the sales down to those the models should learn from.
    """
    started = time.time()
    try:
        sales = repo.load_sales(engine)
        if select is not None:
            sales = select(sales)
        if sales.empty:
            raise InsufficientDataError("There are no sales in the database yet.")
        result = train(sales, as_of, use_prophet, log, baselines)
        now = datetime.now()
        run = {
            "version": f"v{now:%Y%m%d.%H%M%S}", "champion": result.champion, "trained_at": now,
            "data_start": pd.Timestamp(result.details["data_start"]).date(),
            "data_end": pd.Timestamp(result.details["data_end"]).date(),
            "n_transactions": int((sales["date"] <= (as_of or sales["date"].max())).sum()),
            "duration_seconds": round(time.time() - started, 1),
            "details": json.dumps(result.details),
        }
        run_id = repo.save_training_run(engine, run, result.metrics, result.backtest,
                                        result.forecasts)
        if models_dir is not None and result.model is not None:
            models_dir.mkdir(parents=True, exist_ok=True)
            joblib.dump({"version": run["version"], "champion": result.champion,
                         "model": result.model}, models_dir / "champion.joblib", compress=3)
        repo.log_event(engine, "INFO", "training",
                       f"Run {run_id}: champion {result.champion}, {run['duration_seconds']} s.")
        return result
    except Exception as exc:
        repo.log_event(engine, "ERROR", "training", f"{type(exc).__name__}: {exc}")
        raise
