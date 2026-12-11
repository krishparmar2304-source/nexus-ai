"""NEXUS AI: start with ``streamlit run app.py``."""
from __future__ import annotations

import streamlit as st

from config.settings import ROOT, settings
from dashboard import (
    common, data_management, datasets, forecasting, inventory, model_performance, overview, production,
    recommendations, sales,
)
from database import repository as repo
from database.connection import check_connection, get_engine
from database.init_db import initialise

st.set_page_config(page_title="NEXUS AI", page_icon=":material/hub:", layout="wide")


def guarded(render):
    """Run a page; on an error, log it and show a readable message."""

    def page():
        try:
            render()
        except Exception as exc:
            message = f"{type(exc).__name__}: {exc}"
            try:
                repo.log_event(common.engine(), "ERROR", f"dashboard/{render.__module__}", message)
            except Exception:
                pass  # the database itself may be the problem
            st.error(f"This page could not be shown. {message}")
            st.caption("The error was saved to the event log on the Model performance page.")

    return page


@st.cache_resource(show_spinner=False)
def prepare_database() -> None:
    """Runs once per server start: create tables and load sample data if empty."""
    initialise(get_engine("synthetic"), seed=settings.auto_seed)


ok, message = check_connection(get_engine("synthetic"))
if not ok:
    st.error(message)
    st.info("Check DATABASE_URL in your .env file, or remove it to use the local SQLite database.")
    st.stop()

with st.spinner("Preparing the database…"):
    prepare_database()

PAGES = [
    (overview, "Executive overview", ":material/dashboard:", "overview"),
    (sales, "Sales analytics", ":material/bar_chart:", "sales"),
    (forecasting, "AI sales forecasting", ":material/trending_up:", "forecasting"),
    (inventory, "Inventory intelligence", ":material/inventory_2:", "inventory"),
    (production, "Production planning", ":material/factory:", "production"),
    (recommendations, "AI recommendations", ":material/lightbulb:", "recommendations"),
    (model_performance, "Model performance", ":material/speed:", "model-performance"),
    (data_management, "Data management", ":material/database:", "data-management"),
]
navigation = st.navigation([
    st.Page(guarded(module.render), title=title, icon=icon, url_path=path, default=i == 0)
    for i, (module, title, icon, path) in enumerate(PAGES)
])

st.logo(str(ROOT / "assets" / "logo.svg"), size="large")

source = datasets.selector()
datasets.sidebar_summary(source)

navigation.run()
