"""Extra tables used only by the imported datasets.

They have their own metadata so that the synthetic demo database is never changed.
"""
from __future__ import annotations

import datetime as dt

from sqlalchemy import String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class DatasetBase(DeclarativeBase):
    pass


class DatasetInfo(DatasetBase):
    """One row: where the imported data came from."""

    __tablename__ = "dataset_info"
    source_key: Mapped[str] = mapped_column(String(20), primary_key=True)
    imported_at: Mapped[dt.datetime]
    rows_read: Mapped[int]
    first_date: Mapped[dt.date]
    last_date: Mapped[dt.date]
    details: Mapped[str] = mapped_column(Text)  # JSON: file checksums and counts


class AggregateSale(DatasetBase):
    """M5: daily totals per store, category and department, from every product."""

    __tablename__ = "aggregate_sales"
    level: Mapped[str] = mapped_column(String(20), primary_key=True)
    key: Mapped[str] = mapped_column(String(40), primary_key=True)
    date: Mapped[dt.date] = mapped_column(primary_key=True)
    units: Mapped[int]
    revenue: Mapped[float]


class AggregatePrediction(DatasetBase):
    __tablename__ = "aggregate_predictions"
    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    level: Mapped[str] = mapped_column(String(20), index=True)
    key: Mapped[str] = mapped_column(String(40))
    date: Mapped[dt.date]
    kind: Mapped[str] = mapped_column(String(10))  # test | future
    model_name: Mapped[str] = mapped_column(String(60))
    actual: Mapped[float | None]
    predicted: Mapped[float]
    low: Mapped[float | None]
    high: Mapped[float | None]


class RunArchive(DatasetBase):
    """Training runs of an earlier import, kept when the dataset is imported again."""

    __tablename__ = "run_archive"
    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    archived_at: Mapped[dt.datetime]
    run_id: Mapped[int]                  # its number before the import
    version: Mapped[str] = mapped_column(String(40))
    champion: Mapped[str] = mapped_column(String(60))
    trained_at: Mapped[dt.datetime]
    data_start: Mapped[dt.date]
    data_end: Mapped[dt.date]
    n_transactions: Mapped[int]
    duration_seconds: Mapped[float]
    details: Mapped[str] = mapped_column(Text)            # the run's own JSON details
    metrics: Mapped[str] = mapped_column(Text)            # JSON: its product-level scores
    aggregate_metrics: Mapped[str] = mapped_column(Text)  # JSON: total-level scores (latest run)


class AggregateMetric(DatasetBase):
    __tablename__ = "aggregate_metrics"
    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    level: Mapped[str] = mapped_column(String(20))
    model_name: Mapped[str] = mapped_column(String(60))
    champion: Mapped[bool]
    split: Mapped[str] = mapped_column(String(20))
    window_days: Mapped[int]
    wape: Mapped[float]
    mae: Mapped[float]
    rmse: Mapped[float]


class CalendarEvent(DatasetBase):
    """M5: named events."""

    __tablename__ = "calendar_events"
    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    date: Mapped[dt.date]
    event: Mapped[str] = mapped_column(String(60))
    event_type: Mapped[str] = mapped_column(String(40))


class StoreDay(DatasetBase):
    """Retail: the source columns that have no place in the core tables."""

    __tablename__ = "store_days"
    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    product_id: Mapped[str] = mapped_column(String(20))
    store_id: Mapped[str] = mapped_column(String(20))
    date: Mapped[dt.date]
    inventory_level: Mapped[int]
    units_sold: Mapped[int]
    units_ordered: Mapped[int]
    category: Mapped[str] = mapped_column(String(60))
    region: Mapped[str] = mapped_column(String(40))
    weather: Mapped[str] = mapped_column(String(40))
    promotion: Mapped[bool]
    seasonality: Mapped[str] = mapped_column(String(40))
    competitor_price: Mapped[float]


class OrderDetail(DatasetBase):
    """DataCo: delivery and profit for every order line, cancelled ones included."""

    __tablename__ = "order_details"
    transaction_id: Mapped[str] = mapped_column(String(40), primary_key=True)
    order_id: Mapped[str] = mapped_column(String(40), index=True)
    date: Mapped[dt.date]
    status: Mapped[str] = mapped_column(String(40))
    counted_as_sale: Mapped[bool]
    profit: Mapped[float]
    market: Mapped[str] = mapped_column(String(40))
    segment: Mapped[str] = mapped_column(String(40))
    shipping_mode: Mapped[str] = mapped_column(String(40))
    days_scheduled: Mapped[int]
    days_actual: Mapped[int]
    delivery_status: Mapped[str] = mapped_column(String(40))
    late: Mapped[bool]
