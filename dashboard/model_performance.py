"""Page 7: Model performance and monitoring."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from config.settings import settings
from config.sources import active
from dashboard import common, datasets
from database import repository as repo
from src.datasets import service
from src.eda import charts
from src.evaluation.metrics import to_level
from src.evaluation.monitoring import drift_report, realised_accuracy

NAMES = {"product": "Product", "category": "Category", "overall": "Whole business"}
FEATURES = {
    "last_year_ratio": "Same period last year", "weekday_ratio": "Weekday pattern",
    "ratio_7": "Last 7 days", "ratio_28": "Last 28 days", "momentum": "Recent trend",
    "diwali": "Days to Diwali", "horizon": "Days ahead", "level_log": "Sales volume",
    "yoy_growth": "Yearly growth", "month": "Month", "year_sin": "Time of year (sin)",
    "year_cos": "Time of year (cos)", "weekday": "Weekday", "discount_28": "Recent discounts",
    "discount_7": "Discounts this week", "price_ratio": "Price change",
    "last_year_diwali": "Days to Diwali last year", "diwali_rush": "Diwali rush",
    "weekend": "Weekend", "holiday": "Public holiday",
}


def render() -> None:
    d = common.require()
    common.header("Model performance", d)
    datasets.product_rule()
    run, details = d.runs.iloc[0], d.run_details
    for warning in d.warnings():
        st.warning(warning)

    if d.metrics.empty:
        st.info("The models have not been tested yet, so their accuracy is unknown.")
    else:
        _accuracy(d, run, details)
    _monitoring(d)


def _accuracy(d: common.Data, run, details: dict) -> None:
    daily = d.metrics.query("level == 'product' and window_days == 1").set_index(["split", "model_name"])
    champion = daily.loc[("test", d.champion)]
    baseline = daily.loc[("test", "Moving Average"), "wape"]
    windows = {"Daily": 1} | {f"{days}-day totals": days for days in settings.horizons}
    coverage = details.get("interval_coverage_test")
    common.metric_row([
        ("Best model", d.champion, None,
         f"Version {run['version']}, trained {run['trained_at']:%d %b %Y, %H:%M}"),
        ("Daily error (WAPE)", f"{champion['wape']:.1f}%", None,
         "Total error divided by total demand, per product per day, on the 90-day test period."),
        ("Moving-average baseline", f"{baseline:.1f}%", None, "The same error for the simplest method."),
        ("Days inside the range", f"{coverage:.0%}" if coverage else "–", None,
         f"The target is {settings.interval_coverage:.0%}."),
    ])

    st.subheader("Model comparison")
    st.caption("The best model is chosen on the validation periods. The test period (the latest 90 days) "
               "is only used to measure accuracy, so another model can score slightly better there.")
    a, b = st.columns(2)
    level = a.segmented_control("Level", list(NAMES), default="product", format_func=NAMES.get,
                                key="perf_level") or "product"
    window = b.segmented_control("Measured on", list(windows), default="Daily", key="perf_window") or "Daily"
    m = d.metrics[(d.metrics["level"] == level) & (d.metrics["window_days"] == windows[window])]
    test = m[m["split"] == "test"].set_index("model_name")
    validation = m[m["split"] == "validation"].set_index("model_name")["wape"]
    if test.empty:
        st.info("No results for this combination.")
        return
    table = (test[["wape", "mae", "rmse", "mape", "bias"]].assign(validation=validation)
             .sort_values("wape").reset_index())
    table["model"] = table["model_name"].where(table["model_name"] != d.champion,
                                               "⭐ " + table["model_name"])
    left, right = st.columns([1, 1.3])
    with left:
        common.chart("Error on the test period (WAPE)",
                     charts.bars(table, "model_name", "wape", common.is_dark(), suffix="%"),
                     table[["model_name", "wape"]].round(1), "perf_wape", "Lower is better")
    with right:
        st.dataframe(
            table[["model", "wape", "validation", "mae", "rmse", "mape", "bias"]], hide_index=True,
            width="stretch", column_config={
                "model": "Model",
                **{c: st.column_config.NumberColumn(label, format=fmt, help=tip) for c, label, fmt, tip in (
                    ("wape", "Test WAPE", "%.1f%%", "Total error / total demand"),
                    ("validation", "Validation WAPE", "%.1f%%", "Used to choose the model"),
                    ("mae", "MAE", "%.2f", "Average error in units"),
                    ("rmse", "RMSE", "%.2f", "Like MAE, but large errors count more"),
                    ("mape", "MAPE", "%.1f%%", "Days with zero sales are left out; empty if there are many"),
                    ("bias", "Bias", "%+.1f%%", "Above zero: forecasts are too high overall"))}})
        st.caption("⭐ is the model in use.")
        if "Weekly Naive" in test.index and test.at["Weekly Naive", "mae"] > 0:
            ratio = test.at[d.champion, "mae"] / test.at["Weekly Naive", "mae"]
            st.caption(f"Its average error is {ratio:.2f} times that of the seasonal naive forecast "
                       "(Weekly Naive: repeat last week). Below 1 is better.")

    test_bt = d.backtest[(d.backtest["split"] == "test") & (d.backtest["model_name"] == d.champion)]
    overall = to_level(test_bt, "overall", d.category)[["date", "actual", "predicted"]]
    common.chart(f"{d.champion}: actual and predicted",
                 charts.lines(overall, "date", {"actual": "Actual", "predicted": "Predicted"},
                              common.is_dark()),
                 overall.round({"actual": 0, "predicted": 0}), "perf_actual", "Whole business, units per day, on the unseen test period")

    importance = details.get("feature_importance")
    if importance:
        imp = pd.DataFrame({"feature": list(importance), "importance": list(importance.values())})
        imp = imp[imp["importance"] > 0]
        imp["share"] = imp["importance"] / imp["importance"].sum() * 100
        imp["feature"] = imp["feature"].map(
            lambda f: FEATURES[f].replace("Diwali", active().festival or "festival") if f in FEATURES
            else f.replace("cat_", "").replace("_sin", " season (sin)").replace("_cos", " season (cos)"))
        common.chart("What the model relies on", charts.bars(imp, "feature", "share", common.is_dark(),
                                                             suffix="%"),
                     imp.round(3), "perf_importance",
                     "Share of the accuracy lost when each input is shuffled, among the top inputs")


def _monitoring(d: common.Data) -> None:
    st.subheader("Monitoring")
    left, right = st.columns(2)
    with left, st.container(border=True):
        st.markdown("**Has the data changed?**")
        st.caption("The last 60 days against the same days a year ago. PSI under 0.10 is stable; "
                   "over 0.25 is a large change, so consider retraining.")
        drift = drift_report(d.sales)
        if drift.empty:
            st.info("This needs at least 14 months of sales.")
        else:
            st.dataframe(drift, hide_index=True, width="stretch", column_config={
                "signal": "Signal", "result": "Result",
                "psi": st.column_config.NumberColumn("PSI", format="%.3f")})
    with right, st.container(border=True):
        st.markdown("**Were past forecasts right?**")
        st.caption("Stored forecasts checked against the sales that followed.")
        realised = realised_accuracy(repo.load_forecasts(common.engine(), all_runs=True), d.sales)
        if realised.empty:
            st.info("No stored forecast has reached its date yet. Results appear after you upload "
                    "newer sales.")
        else:
            st.dataframe(realised[["run_id", "days_checked", "wape", "mae", "bias"]].round(1),
                         hide_index=True, width="stretch")

    st.markdown("**Training history**")
    runs = d.runs[["run_id", "version", "champion", "trained_at", "data_start", "data_end",
                   "n_transactions", "duration_seconds"]].copy()
    everything = repo.load_metrics(common.engine(), all_runs=True)
    if len(everything):
        tested = everything.query("split == 'test' and level == 'product' and window_days == 1")
        runs = runs.merge(tested[["run_id", "model_name", "wape"]], how="left",
                          left_on=["run_id", "champion"], right_on=["run_id", "model_name"]
                          ).drop(columns="model_name")
    runs.insert(0, "import", "Current")
    if not active().synthetic:  # runs from before the dataset was last imported
        earlier = service.archived_runs(common.engine())
        if len(earlier):
            earlier = earlier.assign(**{"import": "Earlier, replaced "
                                        + earlier["archived_at"].dt.strftime("%d %b %Y %H:%M")})
            runs = pd.concat([runs, earlier[runs.columns]], ignore_index=True)
            st.caption("Runs of earlier imports are kept for comparison. Their forecasts and "
                       "backtests were replaced by the new import.")
    st.dataframe(runs, hide_index=True, width="stretch", column_config={
        "data_start": st.column_config.DateColumn(), "data_end": st.column_config.DateColumn(),
        "wape": st.column_config.NumberColumn("test WAPE", format="%.1f%%")})

    with st.expander("Event log"):
        st.dataframe(repo.load_events(common.engine()), hide_index=True, width="stretch")
