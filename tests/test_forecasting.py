"""Features, metrics, models and training."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from database import repository as repo
from src.evaluation.metrics import compute_metrics, to_windows
from src.evaluation.monitoring import drift_report, psi, realised_accuracy
from src.features.calendar import days_to_diwali
from src.features.engineering import build_panel, cap_outliers, prediction_examples
from src.forecasting import trainer
from src.forecasting.intervals import apply_interval
from src.forecasting.models import ML_MODELS, MovingAverage, build
from src.forecasting.service import daily_forecast, horizon_totals
from tests.conftest import make_sales


@pytest.fixture(scope="module")
def trained():
    """One real training run, shared by the tests below."""
    sales = make_sales(540)
    return sales, trainer.train(sales, use_prophet=False)


# ------------------------------------------------------------------- features
def test_days_without_sales_become_zero_but_not_before_launch():
    s = make_sales(60)
    s = s[~((s["product_id"] == "P001") & (s["date"] == "2025-01-20"))]   # a day without sales
    s = s[~((s["product_id"] == "P002") & (s["date"] < "2025-01-31"))]    # launched later
    units = build_panel(s).units
    assert units.loc["2025-01-20", "P001"] == 0
    assert units["P002"].isna().sum() == 30


def test_features_never_look_past_the_origin():
    """Changing the future must not change any feature."""
    sales = make_sales(400)
    origin = sales["date"].min() + pd.Timedelta(days=299)
    changed = sales.copy()
    changed.loc[changed["date"] > origin, ["quantity_sold", "unit_price", "discount"]] = [9999, 1.0, .9]
    a = prediction_examples(build_panel(sales).until(origin), 90)
    b = prediction_examples(build_panel(changed).until(origin), 90)
    for product in a:
        pd.testing.assert_frame_equal(a[product][0], b[product][0])
        np.testing.assert_array_equal(a[product][1], b[product][1])


def test_outliers_are_capped_for_training_only():
    s = make_sales(100, ids=("P001",))
    normal_max = s["quantity_sold"].iloc[1:].max()
    s.loc[0, ["quantity_sold", "is_outlier"]] = [5000, True]
    assert cap_outliers(s).iloc[0] == normal_max
    assert s.loc[0, "quantity_sold"] == 5000


def test_diwali_feature():
    out = days_to_diwali(pd.DatetimeIndex(["2025-10-10", "2025-10-20", "2025-04-01"]))
    assert list(out) == [10, 0, -45]  # April is nearer to the previous Diwali


def test_empty_sales_raise_a_clear_error():
    with pytest.raises(ValueError, match="no sales"):
        build_panel(make_sales(5).iloc[0:0])


# -------------------------------------------------------------------- metrics
def test_metrics_by_hand():
    m = compute_metrics([10, 20], [12, 16])
    assert m["mae"] == 3 and m["wape"] == pytest.approx(20) and m["mape"] == pytest.approx(20)
    assert m["bias"] == pytest.approx(-100 * 2 / 30)
    assert m["rmse"] == pytest.approx(np.sqrt(10))


def test_mape_is_not_reported_when_sales_are_often_zero():
    m = compute_metrics([0, 0, 5], [1, 1, 5])
    assert m["mape"] is None and np.isfinite(m["wape"])


def test_all_zero_sales_do_not_crash():
    assert np.isnan(compute_metrics([0, 0], [1, 1])["wape"])


def test_window_totals_use_complete_windows_only():
    origin = pd.Timestamp("2026-01-01")
    df = pd.DataFrame({"key": "x", "origin": origin,
                       "date": pd.date_range("2026-01-02", periods=10), "actual": 1.0, "predicted": 2.0})
    out = to_windows(df, 7)
    assert len(out) == 1 and out.loc[0, "actual"] == 7


def test_interval_contains_the_prediction_and_is_never_negative():
    low, high = apply_interval([0.0, 5.0, 100.0], "x", {"*": (-9.0, 2.0)})
    assert (low >= 0).all() and (low <= [0, 5, 100]).all() and (high >= [0, 5, 100]).all()


# --------------------------------------------------------------------- models
@pytest.mark.parametrize("name", ["Moving Average", "Seasonal Naive", *ML_MODELS])
def test_every_model_gives_90_valid_days(name):
    params = ML_MODELS[name][1][0] if name in ML_MODELS else None
    out = build(name, params).fit(build_panel(make_sales(250))).predict(90)
    assert out.shape == (90, 3)
    assert out.index[0] == pd.Timestamp("2025-01-01") + pd.Timedelta(days=250)
    assert np.isfinite(out.to_numpy()).all() and (out.to_numpy() >= 0).all()


def test_moving_average_is_the_28_day_mean():
    panel = build_panel(make_sales(100))
    assert MovingAverage().fit(panel).predict(3)["P001"].iloc[0] == pytest.approx(
        panel.units["P001"].tail(28).mean())


# ------------------------------------------------------------------- training
def test_test_period_is_after_all_validation_periods():
    origins = trainer.backtest_origins(build_panel(make_sales(700)))
    assert origins[0][0] == "test"
    assert all(d < origins[0][1] for s, d in origins if s == "validation")


def test_training_beats_the_simple_average_on_a_weekly_pattern(trained):
    _, r = trained
    wape = r.metrics.query("split == 'test' and level == 'product' and window_days == 1"
                           ).set_index("model_name")["wape"]
    assert wape[r.champion] < wape["Moving Average"]


def test_champion_is_chosen_on_validation(trained):
    _, r = trained
    v = r.metrics.query("split == 'validation' and level == 'product' and window_days == 1")
    assert r.champion == v.sort_values("wape")["model_name"].iloc[0]


def test_forecasts_are_complete_and_consistent(trained):
    sales, r = trained
    f = r.forecasts
    assert (f.groupby("product_id").size() == 90).all()
    assert f["forecast_date"].min() == sales["date"].max() + pd.Timedelta(days=1)
    assert ((f["lower_bound"] <= f["predicted_demand"]) & (f["predicted_demand"] <= f["upper_bound"])).all()


def test_levels_add_up(trained):
    _, r = trained
    cat = {"P001": "Cooling", "P002": "Heating", "P003": "Lighting"}
    prices = pd.Series({"P001": 100.0, "P002": 200.0, "P003": 50.0})
    totals = {level: horizon_totals(r.forecasts, r.backtest, r.champion, level, cat, prices)
              .groupby("days")["units"].sum() for level in ("product", "category", "overall")}
    pd.testing.assert_series_equal(totals["product"], totals["overall"])
    pd.testing.assert_series_equal(totals["category"], totals["overall"])
    assert len(daily_forecast(r.forecasts, r.backtest, r.champion, "category", "Cooling", cat)) == 90


def test_new_products_get_an_average_or_no_forecast():
    s = make_sales(300)
    end = s["date"].max()
    s = s[~((s["product_id"] == "P002") & (s["date"] <= end - pd.Timedelta(days=30)))]
    s = s[~((s["product_id"] == "P003") & (s["date"] <= end - pd.Timedelta(days=5)))]
    r = trainer.train(s, use_prophet=False)
    models = r.forecasts.groupby("product_id")["model_name"].first()
    assert "limited history" in models["P002"] and "P003" not in models
    assert any("P002" in w for w in r.details["warnings"])
    assert any("P003" in w for w in r.details["warnings"])


def test_short_history_falls_back_to_an_average_with_a_warning():
    r = trainer.train(make_sales(120), use_prophet=False)
    assert r.champion == "Moving Average" and r.metrics.empty
    assert any("accuracy is unknown" in w for w in r.details["warnings"])


def test_far_too_little_data_is_refused():
    with pytest.raises(trainer.InsufficientDataError):
        trainer.train(make_sales(5), use_prophet=False)


def test_failed_training_is_logged(engine):
    with pytest.raises(trainer.InsufficientDataError):
        trainer.train_and_save(engine, models_dir=None)
    assert repo.load_events(engine).iloc[0]["level"] == "ERROR"


def test_runs_are_stored(engine, products, trained):
    sales, r = trained
    repo.save_table(engine, "products", products)
    columns = [c.name for c in repo.Sale.__table__.columns]
    repo.save_table(engine, "sales", sales[columns])
    short = trainer.train_and_save(engine, as_of=pd.Timestamp("2025-04-30"), use_prophet=False,
                                   models_dir=None)
    assert len(repo.load_runs(engine)) == 1
    assert len(repo.load_forecasts(engine)) == len(short.forecasts)
    # That run was dated in the past, so its forecasts can be checked against reality.
    checked = realised_accuracy(repo.load_forecasts(engine, all_runs=True), repo.load_sales(engine))
    assert checked.loc[0, "days_checked"] == 90


# ----------------------------------------------------------------- monitoring
def test_psi():
    rng = np.random.default_rng(0)
    a = rng.normal(0, 1, 5000)
    assert psi(a, rng.normal(0, 1, 5000)) < .05 < .25 < psi(a, rng.normal(2, 1, 5000))


def test_drift_report_needs_a_year_of_history():
    assert drift_report(make_sales(100)).empty
    assert len(drift_report(make_sales(500))) == 5
