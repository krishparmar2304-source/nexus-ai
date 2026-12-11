"""Shared test data. Every test uses its own temporary database, never the real one."""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import pytest

from database import repository as repo
from database.connection import make_engine


@pytest.fixture
def engine(tmp_path):
    # TEST_DATABASE_URL runs the tests on PostgreSQL. Its tables are DELETED before each
    # test, so the database name must end in "_test".
    url = os.getenv("TEST_DATABASE_URL") or f"sqlite:///{(tmp_path / 'test.db').as_posix()}"
    e = make_engine(url)
    if os.getenv("TEST_DATABASE_URL"):
        assert e.url.database.endswith("_test"), "Refusing to wipe a database not named *_test"
        repo.Base.metadata.drop_all(e)
    repo.create_tables(e)
    yield e
    e.dispose()


@pytest.fixture
def products():
    return pd.DataFrame({
        "product_id": ["P001", "P002", "P003"], "product_name": ["Fan", "Heater", "Lamp"],
        "category": ["Cooling", "Heating", "Lighting"], "unit_price": [100.0, 200.0, 50.0],
        "unit_cost": [60.0, 120.0, 45.0], "production_cost": [40.0, 80.0, 0.0],
        "reorder_level": [10, 10, 10], "lead_time_days": [10, 10, 10],
        "sourcing": ["make", "make", "buy"], "min_batch_size": [10, 25, 1]})


def make_sales(days: int = 500, start: str = "2025-01-01", ids=("P001", "P002", "P003"),
               seed: int = 0) -> pd.DataFrame:
    """Clean, joined sales (the shape repo.load_sales returns) with a weekly pattern."""
    rng = np.random.default_rng(seed)
    info = {"P001": ("Fan", "Cooling", 100.0, 60.0, 20), "P002": ("Heater", "Heating", 200.0, 120.0, 12),
            "P003": ("Lamp", "Lighting", 50.0, 45.0, 30)}
    dates = pd.date_range(start, periods=days)
    frames = []
    for pid in ids:
        name, cat, price, cost, base = info[pid]
        q = rng.poisson(base * (1 + .4 * (dates.day_of_week >= 5))) + 1
        frames.append(pd.DataFrame({
            "transaction_id": [f"{pid}-{i}" for i in range(days)], "date": dates, "product_id": pid,
            "product_name": name, "category": cat, "quantity_sold": q, "unit_price": price,
            "revenue": q * price, "discount": 0.0, "region": "North", "sales_channel": "Online",
            "is_outlier": False, "cost": q * cost}))
    df = pd.concat(frames, ignore_index=True)
    return df.assign(gross_profit=df["revenue"] - df["cost"])


def make_forecasts(daily: dict[str, float], days: int = 90, start: str = "2026-06-01",
                   spread: float = 5.0) -> pd.DataFrame:
    return pd.concat([pd.DataFrame({
        "product_id": pid, "forecast_date": pd.date_range(start, periods=days),
        "predicted_demand": float(units), "lower_bound": max(0.0, units - spread),
        "upper_bound": units + spread, "model_name": "Test model"}) for pid, units in daily.items()],
        ignore_index=True)


def make_inventory(available: dict[str, int]) -> pd.DataFrame:
    return pd.DataFrame([{"product_id": p, "current_stock": max(a, 0), "reserved_stock": max(-a, 0),
                          "available_stock": a, "warehouse_location": "Main"}
                         for p, a in available.items()])


@pytest.fixture
def suppliers():
    return pd.DataFrame({
        "supplier_id": ["S1", "S2", "S3"], "supplier_name": ["A", "B", "C"],
        "product_id": ["P001", "P002", "P003"], "lead_time": [7, 7, 20],
        "minimum_order_quantity": [50, 50, 500], "supplier_cost": [55.0, 110.0, 40.0]})


def make_production(pid: str = "P001", weekly_units: int = 70, capacity: int = 100,
                    weeks: int = 10) -> pd.DataFrame:
    dates = pd.date_range("2026-03-02", periods=weeks, freq="7D")
    return pd.DataFrame({
        "production_id": [f"{pid}-{i}" for i in range(weeks)], "product_id": pid,
        "production_date": dates, "units_produced": weekly_units,
        "production_cost": 1.0, "production_capacity": capacity})
