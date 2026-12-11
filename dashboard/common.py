"""Shared dashboard helpers: cached data, filters, chart cards and downloads."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass

import pandas as pd
import streamlit as st

from config.settings import settings
from config.sources import active
from database import repository as repo
from database.connection import get_engine
from src.datasets import service as datasets_service
from src.eda.dataset_views import delivery_by_mode, delivery_recommendations
from src.forecasting.service import net_prices
from src.forecasting.trainer import train_and_save
from src.inventory.optimizer import plan_inventory
from src.production.planner import plan_production
from src.production.simulation import Assumptions, simulate
from src.recommendations.engine import COLUMNS, generate


# ------------------------------------------------------------------------ data
@dataclass
class Data:
    sales: pd.DataFrame
    products: pd.DataFrame
    inventory: pd.DataFrame
    suppliers: pd.DataFrame
    production: pd.DataFrame
    forecasts: pd.DataFrame
    backtest: pd.DataFrame
    metrics: pd.DataFrame
    runs: pd.DataFrame
    prices: pd.Series
    category: dict[str, str]      # product id -> category
    name: dict[str, str]          # product id -> product name

    @property
    def end(self) -> pd.Timestamp:
        return self.sales["date"].max()

    @property
    def champion(self) -> str:
        return self.runs.iloc[0]["champion"]

    @property
    def run_details(self) -> dict:
        return json.loads(self.runs.iloc[0]["details"])

    def warnings(self) -> list[str]:
        """Training warnings, with product names in place of IDs."""
        out = []
        for text in self.run_details.get("warnings", []):
            for pid, name in self.name.items():
                text = re.sub(rf"\b{re.escape(pid)}\b", lambda _, n=name: n, text)
            out.append(text)
        return out

    @property
    def categories(self) -> list[str]:
        return sorted(self.products["category"].unique())


def engine():
    """The database of the active data source."""
    return get_engine(active().key)


def load() -> Data:
    """All data of the active source. Treat it as read-only."""
    return _load(active().key)


@st.cache_resource(ttl=900, max_entries=4, show_spinner="Loading data…")
def _load(source_key: str) -> Data:
    """Cached per data source and shared by every visitor."""
    e, source = engine(), active()
    sales, products = repo.load_sales(e), repo.load_products(e)
    if source.model_end:
        sales = sales[sales["date"] <= source.model_end].reset_index(drop=True)
    if source.has_profit and not source.has_cost:  # profit is recorded per order line
        orders = datasets_service.read(e, datasets_service.OrderDetail)
        profit = sales["transaction_id"].map(orders.set_index("transaction_id")["profit"])
        sales = sales.assign(gross_profit=profit.astype(float), cost=sales["revenue"] - profit)
    return Data(
        sales, products, repo.load_inventory(e), repo.load_suppliers(e), repo.load_production(e),
        repo.load_forecasts(e), repo.load_backtest(e), repo.load_metrics(e), repo.load_runs(e),
        net_prices(sales) if len(sales) else pd.Series(dtype=float),
        dict(zip(products["product_id"], products["category"])),
        dict(zip(products["product_id"], products["product_name"])))


def plans(horizon: int = 30, service_level: float = settings.service_level):
    """(inventory plan, production plan, recommendations)"""
    return _plans(active().key, horizon, service_level, lead_time_assumption())


@st.cache_data(ttl=900, show_spinner="Calculating plans…")
def _plans(source_key: str, horizon: int, service_level: float, lead_time: int):
    d, source = load(), active()
    products = d.products if source.has_cost else d.products.assign(lead_time_days=lead_time)
    inv = plan_inventory(products, d.inventory, d.suppliers, d.forecasts, d.sales, service_level)
    if not source.has_stock:  # "no stock record" for every product would only be noise
        inv = inv.iloc[0:0]
    prod = plan_production(products, inv, d.production, d.forecasts, horizon)
    # Products the model does not cover (discontinued ones, say) get no advice.
    covered = products if source.synthetic else products[
        products["product_id"].isin(d.forecasts["product_id"])]
    recs = generate(d.sales, covered, d.forecasts, inv, prod, d.prices)
    if source.key == "dataco":
        orders = datasets_service.read(engine(), datasets_service.OrderDetail, ["date"])
        extra = delivery_recommendations(delivery_by_mode(orders[orders["date"] <= d.end]))
        recs = pd.concat([recs, pd.DataFrame(extra, columns=COLUMNS)], ignore_index=True) if extra else recs
    return inv, prod, recs


@st.cache_data(ttl=900, show_spinner="Simulating…")
def _simulation(source_key: str, assumed: Assumptions, horizon: int) -> pd.DataFrame:
    d = load()
    return simulate(d.products, d.forecasts, d.sales, d.inventory, d.suppliers, d.production,
                    assumed, horizon, settings.service_level)


def simulation(assumed: Assumptions, horizon: int) -> pd.DataFrame:
    return _simulation(active().key, assumed, horizon)


def lead_time_assumption() -> int:
    """Lead time for datasets that do not give one. Set on the Inventory or Production page."""
    return int(st.session_state.get("lead_time", Assumptions.lead_time))


def lead_time_input(where) -> int:
    st.session_state.setdefault("lead_time", Assumptions.lead_time)
    return where.number_input("Lead time (days, assumed)", 1, 90, key="lead_time",
                              persist_state="session",
                              help="This dataset gives no lead times.")


def refresh() -> None:
    """Forget cached data after something changed in the database."""
    st.cache_data.clear()
    _load.clear()


def retrain(use_prophet: bool) -> bool:
    """Train with progress shown on screen. Returns True on success."""
    with st.status("Training models…", expanded=True) as status:
        try:
            if active().synthetic:
                result = train_and_save(engine(), use_prophet=use_prophet, log=st.write)
            else:
                result = datasets_service.train_source(active().key, engine(), use_prophet, st.write)
        except Exception as exc:
            status.update(label=f"Training failed: {exc}", state="error")
            return False
        status.update(label=f"Training finished. Best model: {result.champion}", state="complete")
    refresh()
    return True


def require(forecast: bool = True) -> Data:
    """Load data; train the first model if needed; stop with a message if there is no data."""
    d = load()
    if d.sales.empty and not active().synthetic:
        st.info(f"{active().label} has not been imported yet. Open the Data management page to "
                "download and import it.")
        st.stop()
    if d.sales.empty:
        st.info("There are no sales yet. Add products, then sales, on the Data management page.")
        st.stop()
    if forecast and d.runs.empty:
        st.info("No forecasts yet. The first training run takes about a minute.")
        if not retrain(use_prophet=False):
            st.stop()
        st.rerun()
    return d


# ---------------------------------------------------------------- page elements
def is_dark() -> bool:
    return st.context.theme.type == "dark"


def header(title: str, d: Data) -> None:
    st.title(title)
    note = f"Data up to {d.end:%d %b %Y}"
    if len(d.runs):
        run = d.runs.iloc[0]
        note += f" · Forecast model: {run['champion']}, trained {run['trained_at']:%d %b %Y, %H:%M}"
        if d.end > run["data_end"] and active().model_end is None:
            st.warning("Newer sales have arrived since the last training. Retrain on the Data "
                       "management page to update the forecasts.")
    st.caption(f"{active().label} · {note}")
    from dashboard.datasets import about  # imported here because that module needs this one

    about(d)


def chart(title: str, fig, data: pd.DataFrame, key: str, note: str = "") -> None:
    """A titled chart with its numbers available as a table and a CSV download."""
    with st.container(border=True):
        st.markdown(f"**{title}**")
        if note:
            st.caption(note)
        st.plotly_chart(fig, theme=None, width="stretch", key=f"chart_{key}",
                        config={"displayModeBar": False})
        with st.expander("View data"):
            st.dataframe(data, hide_index=True, width="stretch")
            download(data, key)


def download(df: pd.DataFrame, name: str, label: str = "Download CSV") -> None:
    st.download_button(label, df.to_csv(index=False).encode("utf-8-sig"), f"nexus_{name}.csv",
                       "text/csv", key=f"download_{name}", icon=":material/download:")


def metric_row(items: list[tuple]) -> None:
    """A row of KPI cards. Each item is (label, value) or (label, value, delta) or (..., help)."""
    with st.container(horizontal=True):  # wraps onto a second line on narrow screens
        for item in items:
            label, value, delta, tip = (*item, None, None)[:4]
            st.metric(label, value, delta, help=tip, border=True, width="stretch")


PRESETS = {"Last 30 days": 30, "Last 90 days": 90, "Last 12 months": 365, "All time": None,
           "Custom dates": -1}


def filters(d: Data, key: str, default: str = "Last 12 months"):
    """One filter row. Returns (filtered sales, sales without the date filter, start, end, ids)."""
    first, last = d.sales["date"].min(), d.end
    a, b, c = st.columns([1.2, 1.6, 2])
    preset = a.selectbox("Period", list(PRESETS), index=list(PRESETS).index(default),
                         key=f"{key}_period")
    chosen = b.multiselect("Category", d.categories, placeholder="All categories",
                           key=f"{key}_category")
    pool = d.products[d.products["category"].isin(chosen)] if chosen else d.products
    ids = c.multiselect("Product", list(pool["product_id"]), format_func=lambda p: d.name[p],
                        placeholder="All products", key=f"{key}_product")
    ids = ids or list(pool["product_id"])

    days, start, end = PRESETS[preset], first, last
    if days == -1:
        picked = st.date_input("Dates", (max(first, last - pd.Timedelta(days=89)).date(), last.date()),
                               first.date(), last.date(), key=f"{key}_dates")
        if len(picked) != 2:
            st.info("Choose an end date.")
            st.stop()
        start, end = map(pd.Timestamp, picked)
    elif days:
        start = max(first, last - pd.Timedelta(days=days - 1))

    scoped = d.sales[d.sales["product_id"].isin(ids)]
    current = scoped[(scoped["date"] >= start) & (scoped["date"] <= end)]
    if current.empty:
        st.info("No sales match these filters.")
        st.stop()
    return current, scoped, start, end, ids


SEVERITY = {
    "Critical": ("red", ":material/error:"), "High": ("orange", ":material/warning:"),
    "Medium": ("yellow", ":material/info:"), "Low": ("gray", ":material/low_priority:"),
}


def recommendation_card(r, key: str) -> None:
    colour, icon = SEVERITY[r.severity]
    with st.container(border=True, key=key):
        with st.container(horizontal=True, vertical_alignment="center"):
            st.badge(r.severity, icon=icon, color=colour)
            st.badge(r.type, color="blue")
            st.caption(f"{r.category} · Source: {r.basis}")
        st.markdown(f"**{r.product_name}**: {r.problem}")
        st.markdown(f"**Do this:** {r.action}")
        st.markdown(f"**Why:** {r.reason}")
        st.caption(" · ".join(f"{k}: **{v}**" for k, v in r.metrics.items()))
