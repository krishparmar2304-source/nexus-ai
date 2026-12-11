"""Every dashboard page must open without errors."""
from __future__ import annotations

import pytest
from streamlit.testing.v1 import AppTest

from dashboard import common
from database import repository as repo
from src.forecasting.trainer import train_and_save
from src.ingestion.sample_data import generate
from src.preprocessing.pipeline import LOAD_ORDER, clean_table, save_result

PAGES = ["overview", "sales", "forecasting", "inventory", "production", "recommendations",
         "model_performance", "data_management"]


def open_page(name: str) -> AppTest:
    script = f"from dashboard import {name}\n{name}.render()"
    return AppTest.from_string(script, default_timeout=60).run()


@pytest.fixture
def app(engine, monkeypatch):
    """Point the dashboard at the temporary test database."""
    monkeypatch.setattr(common, "engine", lambda: engine)
    common.refresh()
    yield engine
    common.refresh()


@pytest.fixture
def loaded(app):
    """Sample data with a quick forecast (only the last 110 days of sales, so no backtest)."""
    data = generate()
    s = data["sales"]
    data["sales"] = s[s["date"].astype(str).between("2026-08-15", "2027")]  # ISO dates only
    for table in LOAD_ORDER:
        save_result(clean_table(data[table], table, app), app, "replace", write_files=False)
    train_and_save(app, use_prophet=False, models_dir=None)
    return app


def test_pages_open_with_data(loaded):
    for page in PAGES:
        at = open_page(page)
        assert not at.exception, f"{page}: {at.exception}"
        assert at.title, page


def test_pages_explain_an_empty_database(app):
    for page in PAGES:
        at = open_page(page)
        assert not at.exception, f"{page}: {at.exception}"
        if page != "data_management":
            assert "no sales yet" in at.info[0].value


def test_pages_survive_missing_stock_and_production(loaded):
    with loaded.begin() as conn:
        conn.execute(repo.Inventory.__table__.delete())
        conn.execute(repo.Production.__table__.delete())
        conn.execute(repo.Supplier.__table__.delete())
    common.refresh()
    for page in PAGES:
        at = open_page(page)
        assert not at.exception, f"{page}: {at.exception}"
