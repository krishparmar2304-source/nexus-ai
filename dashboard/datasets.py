"""Dashboard parts for the imported datasets: the selector, the summary and the import screen."""
from __future__ import annotations

import streamlit as st

from config.sources import SOURCES, Source, activate, active
from config.settings import money, settings
from dashboard import common
from database import repository as repo
from src.datasets import files, m5, service
from src.eda import charts, dataset_views


# ------------------------------------------------------------------- selector
def _changed() -> None:
    """Filters chosen for one dataset make no sense for another, so start afresh."""
    keep = st.session_state.get("data_source")
    for key in list(st.session_state):
        if key != "data_source":
            del st.session_state[key]
    st.session_state["data_source"] = keep


def selector() -> Source:
    """The data-source picker in the sidebar. Returns the source and makes it active."""
    st.session_state.setdefault("data_source", "synthetic")
    key = st.sidebar.selectbox("Data source", list(SOURCES), key="data_source", on_change=_changed,
                               format_func=lambda k: SOURCES[k].label)
    source = activate(key)
    if not source.synthetic:
        _prepare(key)
    return source


@st.cache_resource(show_spinner=False)
def _prepare(key: str) -> None:
    service.prepare(common.engine())


def sidebar_summary(source: Source) -> None:
    """The active dataset's date range, under the selector."""
    sales = common.load().sales
    if sales.empty:
        st.sidebar.caption("Not imported yet")
    else:
        st.sidebar.caption(f"{sales['date'].min():%d %b %Y} – {sales['date'].max():%d %b %Y}  \n"
                           f"{source.kind}")


# -------------------------------------------------------------------- summary
def about(d: common.Data) -> None:
    """What the active dataset is, how much of it there is, and what it cannot tell you."""
    source = active()
    with st.expander(f"About this data: {source.label} · {source.kind}",
                     icon=":material/database:"):
        st.write(source.description)
        info = None if source.synthetic else service.dataset_info(common.engine())
        st.markdown(f"- **Dates shown:** {d.sales['date'].min():%d %b %Y} to {d.end:%d %b %Y}"
                    + (f" (the file runs to {info['last_date']:%d %b %Y})"
                       if info and info["last_date"] > d.end.date() else "")
                    + f"\n- **Sales records shown:** {len(d.sales):,}"
                    + (f" (from {info['rows_read']:,} rows in the source file)" if info else "")
                    + f"\n- **Products:** {d.sales['product_id'].nunique():,}"
                    + f"\n- **Licence:** {source.licence}"
                    + (f"\n- **Source:** {source.url}" if source.url else ""))
        st.markdown("**Limitations**\n" + "\n".join(f"- {text}" for text in source.limitations))


def absent(what: str) -> None:
    st.info(f"{active().label} contains no {what}, so none is shown. "
            "Choose Synthetic Demo Data in the sidebar to see this page in full.")


def product_scope(d: common.Data, sales, start, end) -> None:
    """Say what share of the business the product figures cover, when the dataset has totals
    for every product (M5: the product pages show only the best sellers)."""
    if active().key != "m5":
        return
    share = dataset_views.chain_share(sales, service.read(common.engine(), service.AggregateSale,
                                                          ["date"]), start, end)
    if share is None or share["share"] >= 99.5:  # every product is shown: nothing to say
        return
    st.info(f"Product figures on this page cover the {len(d.products):,} best-selling products "
            f"only: {share['share']:.0f}% of the chain's revenue for these days and categories "
            f"({money(share['shown'])} of {money(share['chain'])}). Store, category and "
            "department totals for every product are on the Sales analytics and AI sales "
            f"forecasting pages. {_selection_rule(active().key) or ''}", icon=":material/info:")


def product_rule() -> None:
    """Say how the products on this page were chosen, when the dataset shows only some (M5)."""
    rule = _selection_rule(active().key)
    if rule:
        st.caption(f"**Products covered:** {rule}")


@st.cache_data(ttl=900, show_spinner=False)
def _selection_rule(source_key: str) -> str | None:
    """None when the dataset shows every product."""
    if source_key != "m5":
        return None
    d = common.load()
    totals = service.read(common.engine(), service.AggregateSale, ["date"])
    if totals.empty or d.sales.empty:
        return None
    first, last = totals["date"].min(), totals["date"].max()
    share = dataset_views.chain_share(d.sales, totals, first, last)
    if share is None or share["share"] >= 99.5:
        return None
    return m5.selection_rule(len(d.products), first, last)


# --------------------------------------------------------------- extra charts
def sales_extras(d: common.Data) -> None:
    """Sales analytics only this dataset can offer."""
    engine, dark, key = common.engine(), common.is_dark(), active().key
    if key == "m5":
        st.subheader("Stores and events")
        totals = service.read(engine, service.AggregateSale, ["date"])
        left, right = st.columns(2)
        with left:
            stores = (totals[totals["level"] == "store"].groupby("key")["units"].sum()
                      .sort_values(ascending=False).reset_index())
            common.chart("Units sold by store", charts.bars(stores, "key", "units", dark), stores,
                         "m5_stores", "All products, all dates")
        with right:
            effect = dataset_views.event_effect(
                totals, service.read(engine, service.CalendarEvent, ["date"]))
            shown = effect.reindex(effect["effect_pct"].abs().sort_values(ascending=False).index)
            common.chart("Sales on event days", charts.bars(shown, "event", "effect_pct", dark,
                                                            suffix="%"), effect, "m5_events",
                         "Change from the same weekday in nearby weeks; the 10 largest. "
                         "An average over few occurrences, not proof of cause.")
    elif key == "retail":
        st.subheader("Weather, promotions and seasons")
        st.caption("Average units per store, product and day. In this dataset the differences are "
                   "too small to matter.")
        days = service.read(engine, service.StoreDay, ["date"])
        days["promotion"] = days["promotion"].astype(bool).map({True: "Promotion", False: "None"})
        for column, (field, title) in zip(st.columns(3), (
                ("weather", "weather"), ("promotion", "promotion"), ("seasonality", "season"))):
            with column:
                t = dataset_views.average_sales_by(days, field)
                common.chart(f"Sales by {title}", charts.bars(t, field, "average_units", dark), t,
                             f"retail_{field}")
    elif key == "dataco":
        st.subheader("Delivery performance")
        orders = service.read(engine, service.OrderDetail, ["date"])
        orders = orders[orders["date"] <= d.end]
        t = dataset_views.delivery_by_mode(orders)
        left, right = st.columns(2)
        with left:
            common.chart("Late deliveries by shipping mode",
                         charts.bars(t, "shipping_mode", "late_pct", dark, suffix="%"),
                         t.round(1), "dataco_late", "Share of order lines; all dates shown")
        with right:
            status = orders["status"].value_counts().rename_axis("status").rename("lines").reset_index()
            common.chart("Order lines by status", charts.bars(status, "status", "lines", dark),
                         status, "dataco_status", "Cancelled and suspected-fraud lines are not sales")


def aggregate_forecasts() -> None:
    """M5: store, category and department forecasts made from every product."""
    engine = common.engine()
    p = service.read(engine, service.AggregatePrediction, ["date"])
    if p.empty:
        return
    st.subheader("Store and category forecasts")
    st.caption("Made from every product in the dataset, not only the sample above.")
    a, b = st.columns(2)
    level = a.segmented_control("Level", list(service.AGGREGATES), default="store",
                                format_func=service.AGGREGATES.get, key="agg_level") or "store"
    p = p[p["level"] == level]
    if p.empty:
        st.info("No forecasts at this level.")
        return
    name = b.selectbox(service.AGGREGATES[level], sorted(p["key"].unique()), key="agg_key")
    mine = p[p["key"] == name]
    test, future = (mine[mine["kind"] == k].sort_values("date") for k in ("test", "future"))
    dark = common.is_dark()
    totals = service.read(engine, service.AggregateSale, ["date"])
    history = totals[(totals["level"] == level) & (totals["key"] == name)][["date", "units"]]
    common.chart(f"{name}: next {settings.main_horizon} days", charts.forecast_chart(
        history.sort_values("date").tail(60), future.head(settings.main_horizon), dark),
        future[["date", "predicted", "low", "high"]].round({"predicted": 0, "low": 0, "high": 0}),
        "agg_forecast")
    if len(test):
        common.chart(f"{name}: actual and predicted", charts.lines(
            test, "date", {"actual": "Actual", "predicted": "Predicted"}, dark),
            test[["date", "actual", "predicted"]].round({"actual": 0, "predicted": 0}), "agg_test",
            "The last 90 days, which the model had not seen")
    m = service.read(engine, service.AggregateMetric)
    m = m[(m["level"] == level) & (m["split"] == "test")]
    if len(m):
        table = m.pivot(index="model_name", columns="window_days", values="wape").round(1)
        best = m[m["champion"].astype(bool)]["model_name"].iloc[0]
        table.columns = ["Daily" if c == 1 else f"{c}-day totals" for c in table.columns]
        st.caption(f"Error (WAPE, %) on those 90 days. Model in use: **{best}**.")
        st.dataframe(table.rename_axis("Model").reset_index(), hide_index=True, width="stretch")


# --------------------------------------------------------------- import screen
def manage() -> None:
    """The Data management page for an imported dataset."""
    source, engine = active(), common.engine()
    info = service.dataset_info(engine)
    flash = st.session_state.pop("dataset_message", None)
    if flash:
        st.success(flash)

    here = files.available(source.key)
    steps = [("Files", "Ready" if here else "Not found"),
             ("Imported", f"{info['imported_at']:%d %b %Y}" if info else "No"),
             ("Models", "Trained" if len(repo.load_runs(engine)) else "Not trained")]
    common.metric_row(steps)

    get, load, train, log = st.tabs(["Get the files", "Import", "Train models", "Data quality log"])
    with get:
        st.link_button("Open the dataset on Kaggle", source.url, icon=":material/open_in_new:")
        st.caption(f"Licence: {source.licence}")
        if st.button("Download from Kaggle", icon=":material/download:", key="ds_download"):
            try:
                with st.spinner("Downloading…"):
                    files.download(source.key)
            except files.DatasetError as exc:
                st.error(str(exc))
            else:
                st.session_state["dataset_message"] = "Downloaded. Import it next."
                st.rerun()
        st.markdown("**Or get it yourself**\n\n" + files.manual_steps(source))
        sent = st.file_uploader("Zip or CSV file", type=["zip", "csv"], max_upload_size=300,
                                key=f"ds_file_{source.key}")
        if sent is not None and st.button("Keep this file", key="ds_keep"):
            try:
                saved = files.save_upload(source.key, sent.name, sent.getvalue())
            except files.DatasetError as exc:
                st.error(str(exc))
            else:
                st.success(f"Saved {saved.name}. Import it next.")
    with load:
        st.write(f"Read the files and rebuild the {source.label} database. "
                 "The other datasets are not touched.")
        if info:
            st.caption("This replaces the current import and its forecasts, so train again afterwards.")
        if not here:
            st.info("Get the files first.")
        if st.button("Import", type="primary", disabled=not here, key="ds_import"):
            with st.status("Importing…", expanded=True) as status:
                try:
                    service.import_source(source.key, engine, st.write)
                except Exception as exc:
                    repo.log_event(engine, "ERROR", "datasets", f"{type(exc).__name__}: {exc}")
                    status.update(label="Import failed; nothing was changed.", state="error")
                    st.error(str(exc))
                else:
                    common.refresh()
                    st.session_state["dataset_message"] = "Imported. Train the models next."
                    st.rerun()
    with train:
        st.write("Compare all models on this dataset's own history and forecast with the best one. "
                 "This can take a few minutes.")
        if st.button("Train models", type="primary", disabled=info is None, key="ds_train",
                     icon=":material/model_training:") and common.retrain(use_prophet=False):
            st.session_state["dataset_message"] = "Training finished."
            st.rerun()
    with log:
        quality = repo.load_quality_log(engine)
        if quality.empty:
            st.info("Nothing has been imported yet.")
        else:
            st.dataframe(quality.drop(columns="id"), hide_index=True, width="stretch")
