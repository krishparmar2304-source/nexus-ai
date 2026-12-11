"""SQLAlchemy ORM models: the single source of truth for the database schema.

``database/schema.sql`` is generated from this file by ``scripts/export_schema.py``.
"""
from __future__ import annotations

import datetime as dt

from sqlalchemy import CheckConstraint, ForeignKey, Index, String, Text, UniqueConstraint
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    pass


def product_fk():
    """An indexed foreign key to products."""
    return mapped_column(
        String(20), ForeignKey("products.product_id", ondelete="CASCADE"), index=True
    )


# ---------------------------------------------------------------- business data
class Product(Base):
    __tablename__ = "products"
    __table_args__ = (
        CheckConstraint("unit_price >= 0", name="ck_product_price"),
        CheckConstraint("unit_cost >= 0", name="ck_product_cost"),
        CheckConstraint("sourcing IN ('make', 'buy')", name="ck_product_sourcing"),
    )
    product_id: Mapped[str] = mapped_column(String(20), primary_key=True)
    product_name: Mapped[str] = mapped_column(String(120))
    category: Mapped[str] = mapped_column(String(60), index=True)
    unit_price: Mapped[float]
    unit_cost: Mapped[float | None]   # full cost of one unit (used for gross profit)
    production_cost: Mapped[float | None]  # the manufacturing part of unit_cost
    reorder_level: Mapped[int]        # level set by hand; NEXUS computes its own too
    lead_time_days: Mapped[int]
    sourcing: Mapped[str] = mapped_column(String(10), default="make")  # make | buy
    min_batch_size: Mapped[int] = mapped_column(default=10)


class Sale(Base):
    __tablename__ = "sales"
    __table_args__ = (
        CheckConstraint("quantity_sold > 0", name="ck_sale_quantity"),
        CheckConstraint("discount >= 0 AND discount <= 1", name="ck_sale_discount"),
        Index("ix_sales_product_date", "product_id", "date"),
        Index("ix_sales_date", "date"),
    )
    transaction_id: Mapped[str] = mapped_column(String(40), primary_key=True)
    date: Mapped[dt.date]
    product_id: Mapped[str] = mapped_column(
        String(20), ForeignKey("products.product_id", ondelete="CASCADE")
    )
    quantity_sold: Mapped[int]
    unit_price: Mapped[float]
    revenue: Mapped[float]
    discount: Mapped[float] = mapped_column(default=0.0)  # fraction: 0.10 = 10 %
    region: Mapped[str] = mapped_column(String(40))
    sales_channel: Mapped[str] = mapped_column(String(40))
    is_outlier: Mapped[bool] = mapped_column(default=False)


class Inventory(Base):
    __tablename__ = "inventory"
    __table_args__ = (UniqueConstraint("product_id", "warehouse_location", name="uq_inventory"),)
    inventory_id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    product_id: Mapped[str] = product_fk()
    current_stock: Mapped[int]
    reserved_stock: Mapped[int] = mapped_column(default=0)
    available_stock: Mapped[int]
    warehouse_location: Mapped[str] = mapped_column(String(60))
    last_updated: Mapped[dt.date]


class Supplier(Base):
    __tablename__ = "suppliers"
    supplier_id: Mapped[str] = mapped_column(String(20), primary_key=True)
    supplier_name: Mapped[str] = mapped_column(String(120))
    product_id: Mapped[str] = product_fk()
    lead_time: Mapped[int]
    minimum_order_quantity: Mapped[int]
    supplier_cost: Mapped[float]


class Production(Base):
    __tablename__ = "production"
    __table_args__ = (Index("ix_production_product_date", "product_id", "production_date"),)
    production_id: Mapped[str] = mapped_column(String(40), primary_key=True)
    product_id: Mapped[str] = mapped_column(
        String(20), ForeignKey("products.product_id", ondelete="CASCADE")
    )
    production_date: Mapped[dt.date]
    units_produced: Mapped[int]
    production_cost: Mapped[float]
    production_capacity: Mapped[int]  # the most units that run could have made


# --------------------------------------------------------- ML results and logs
class ModelRun(Base):
    __tablename__ = "model_runs"
    run_id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    version: Mapped[str] = mapped_column(String(40), unique=True)
    champion: Mapped[str] = mapped_column(String(60))
    trained_at: Mapped[dt.datetime]
    data_start: Mapped[dt.date]
    data_end: Mapped[dt.date]
    n_transactions: Mapped[int]
    duration_seconds: Mapped[float]
    details: Mapped[str] = mapped_column(Text)  # JSON: parameters, warnings, coverage


class Forecast(Base):
    __tablename__ = "forecasts"
    __table_args__ = (Index("ix_forecasts_run_product", "run_id", "product_id", "forecast_date"),)
    forecast_id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    run_id: Mapped[int] = mapped_column(ForeignKey("model_runs.run_id", ondelete="CASCADE"))
    product_id: Mapped[str] = product_fk()
    forecast_date: Mapped[dt.date]
    predicted_demand: Mapped[float]
    lower_bound: Mapped[float]
    upper_bound: Mapped[float]
    model_name: Mapped[str] = mapped_column(String(60))
    forecast_created_at: Mapped[dt.datetime]


class ModelMetric(Base):
    __tablename__ = "model_metrics"
    metric_id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    run_id: Mapped[int] = mapped_column(
        ForeignKey("model_runs.run_id", ondelete="CASCADE"), index=True
    )
    model_name: Mapped[str] = mapped_column(String(60))
    split: Mapped[str] = mapped_column(String(20))   # validation | test
    level: Mapped[str] = mapped_column(String(30))   # product | category | overall
    window_days: Mapped[int]                         # 1 = daily, 7/30/90 = totals
    mae: Mapped[float]
    rmse: Mapped[float]
    wape: Mapped[float]
    mape: Mapped[float | None]
    bias: Mapped[float]
    n_points: Mapped[int]


class BacktestPrediction(Base):
    """Out-of-sample predictions of the latest run, kept for charts and intervals."""

    __tablename__ = "backtest_predictions"
    __table_args__ = (Index("ix_backtest_run_model", "run_id", "model_name"),)
    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    run_id: Mapped[int] = mapped_column(ForeignKey("model_runs.run_id", ondelete="CASCADE"))
    split: Mapped[str] = mapped_column(String(20))
    origin: Mapped[dt.date]                          # last day the model could see
    model_name: Mapped[str] = mapped_column(String(60))
    product_id: Mapped[str] = product_fk()
    date: Mapped[dt.date]
    actual: Mapped[float]
    predicted: Mapped[float]


class DataQualityLog(Base):
    __tablename__ = "data_quality_log"
    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    logged_at: Mapped[dt.datetime]
    table_name: Mapped[str] = mapped_column(String(40))
    source: Mapped[str] = mapped_column(String(200))
    column_name: Mapped[str] = mapped_column(String(60))
    rows_affected: Mapped[int]
    action: Mapped[str] = mapped_column(String(20))  # rejected | fixed | flagged | info
    decision: Mapped[str] = mapped_column(Text)


class SystemEvent(Base):
    __tablename__ = "system_events"
    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    occurred_at: Mapped[dt.datetime]
    level: Mapped[str] = mapped_column(String(10))   # INFO | ERROR
    component: Mapped[str] = mapped_column(String(60))
    message: Mapped[str] = mapped_column(Text)
