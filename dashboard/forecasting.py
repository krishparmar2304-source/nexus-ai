"""Page 3: AI sales forecasting."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from config.settings import money, settings
from config.sources import active
from dashboard import common, datasets
from src.evaluation.metrics import compute_metrics, to_level
from src.eda import charts
from src.features.engineering import cap_outliers
from src.forecasting.service import daily_forecast, horizon_totals



def _evidence(d: common.Data, horizons: list[int]) -> list[int]:
    """Say how the model compares with a seasonal naive forecast, and drop 90 days if it is no better."""
    if d.metrics.empty:
        return horizons
    test = d.metrics.query("split == 'test' and level == 'product'").set_index(
        ["model_name", "window_days"])["wape"]
    mine, naive, flat = (test.get(m) for m in (d.champion, "Weekly Naive", "Moving Average"))
    if mine is None or naive is None:
        return horizons
    st.info(f"On the 90 unseen test days, {d.champion} was off by {mine[1]:.1f}% per product per day. "
            f"Repeating last week was off by {naive[1]:.1f}%"
            + ("." if flat is None or d.champion == "Moving Average" else
               f", and a flat 28-day average by {flat[1]:.1f}%.")
            + (" No model beat that simple average when they were compared."
               if d.champion == "Moving Average" else ""))
    if 90 in horizons and 90 in mine and not mine[90] < naive.get(90, float("inf")):
        st.caption("The 90-day forecast is hidden because it is no better than repeating last week.")
        return [h for h in horizons if h != 90]
    return horizons


def render() -> None:
    d = common.require()
    common.header("AI sales forecasting", d)
    datasets.product_rule()
    for warning in d.warnings():
        st.warning(warning)

    source = active()
    horizons, ids_covered = list(settings.horizons), set(d.forecasts["product_id"])
    if not source.synthetic:
        horizons = _evidence(d, horizons)
    a, b, c = st.columns([1.3, 1.6, 1.2])
    level = a.segmented_control("Forecast for", ["Whole business", "Category", "Product"],
                                default="Whole business", key="fc_level") or "Whole business"
    level = {"Whole business": "overall", "Category": "category", "Product": "product"}[level]
    if level == "overall":
        key, label, ids = "All products", "All products", ids_covered or set(d.products["product_id"])
    elif level == "category":
        key = b.selectbox("Category", [c for c in d.categories if source.synthetic or c in
                                       {d.category[p] for p in ids_covered}], key="fc_category")
        label, ids = key, {p for p, cat in d.category.items() if cat == key
                           and (source.synthetic or p in ids_covered)}
    else:
        key = b.selectbox("Product", [p for p in d.products["product_id"]
                                      if source.synthetic or p in ids_covered],
                          format_func=lambda p: d.name[p], key="fc_product")
        label, ids = d.name[key], {key}
    horizon = c.segmented_control("Days ahead", horizons, default=settings.main_horizon,
                                  key="fc_horizon") or settings.main_horizon

    f = daily_forecast(d.forecasts, d.backtest, d.champion, level, key, d.category)
    if f.empty:
        st.warning(f"{label} has too little sales history to forecast "
                   f"(at least {settings.min_any_forecast_days} days are needed).")
        st.stop()

    totals = horizon_totals(d.forecasts, d.backtest, d.champion, level, d.category, d.prices)
    cards = []
    for t in totals[(totals["key"] == key) & totals["days"].isin(horizons)].itertuples():
        text = (f"Likely between {t.units_low:,.0f} and {t.units_high:,.0f} units, judging by "
                f"{t.range_windows} past forecasts of this length."
                if pd.notna(t.units_low) else
                "There are too few past forecasts of this length to give a reliable range.")
        cards.append((f"Next {t.days} days: {money(t.revenue)}", f"{t.units:,.0f} units", None, text))
    common.metric_row(cards)

    dark = common.is_dark()
    scoped = d.sales[d.sales["product_id"].isin(ids)]
    history = (scoped.assign(q=cap_outliers(scoped)).groupby("date")["q"].sum()
               .reindex(pd.date_range(scoped["date"].min(), d.end), fill_value=0)
               .rename_axis("date").rename("units").reset_index())
    shown = history.tail(max(60, horizon * 2))
    common.chart(f"{label}: next {horizon} days", charts.forecast_chart(shown, f.head(horizon), dark),
                 f.head(horizon).round({"predicted": 1, "low": 1, "high": 1}), "forecast_daily",
                 f"The shaded band should contain about {settings.interval_coverage:.0%} of days.")

    if len(d.backtest):
        st.subheader("How good are these forecasts?")
        test = d.backtest[d.backtest["split"] == "test"]
        models = sorted(test["model_name"].unique(), key=lambda m: m != d.champion)
        pick = st.multiselect("Models to compare (up to 3)", models, default=models[:1],
                              max_selections=3, key="fc_models")
        data = to_level(test[test["model_name"].isin(pick)].assign(
            origin=test["model_name"]), level, d.category)  # reuse 'origin' to keep models apart
        data = data[data["key"] == key]
        if data.empty:
            st.info("No test results for this selection: the product is too new.")
        else:
            wide = data.pivot(index="date", columns="origin", values="predicted")
            wide.insert(0, "Actual", data.groupby("date")["actual"].first())
            wide = wide[["Actual", *[m for m in pick if m in wide]]].reset_index()
            errors = ", ".join(
                f"{m}: {compute_metrics(wide['Actual'], wide[m])['wape']:.1f}%" for m in pick)
            common.chart(f"{label}: actual and predicted",
                         charts.lines(wide, "date", {c: c for c in wide.columns[1:]}, dark),
                         wide.round({c: 1 for c in wide.columns[1:]}), "forecast_test",
                         "The last 90 days, which the models had not seen. Daily error (WAPE): " + errors)

    st.subheader("All product forecasts")
    table = horizon_totals(d.forecasts, d.backtest, d.champion, "product", d.category, d.prices)
    table = table[table["days"].isin(horizons)]
    wide = table.pivot(index="key", columns="days", values="units").round(0)
    wide.columns = [f"Next {c} days" for c in wide.columns]
    revenue = table[table["days"] == settings.main_horizon].set_index("key")["revenue"].round(0)
    unit = f" ({settings.currency_symbol})" if settings.currency_symbol else ""
    money_column = f"{settings.main_horizon}-day sales{unit}"
    out = wide.assign(**{money_column: revenue})
    out.insert(0, "Product", out.index.map(d.name))
    out.insert(1, "Category", out.index.map(d.category))
    out["Model"] = out.index.map(d.forecasts.groupby("product_id")["model_name"].first())
    out = out.sort_values(money_column, ascending=False)
    st.dataframe(out, hide_index=True, width="stretch", column_config={
        c: st.column_config.NumberColumn(format="localized") for c in out.columns if "days" in c or "sales" in c})
    common.download(out, "product_forecasts")

    if not source.synthetic:
        datasets.aggregate_forecasts()
