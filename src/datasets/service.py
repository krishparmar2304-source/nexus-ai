"""Import a dataset into its own database, and train models on it."""
from __future__ import annotations

import io
import json
from datetime import datetime
from typing import Callable

import pandas as pd
from sqlalchemy import Engine, delete, inspect, insert, select

from config.settings import MODELS_DIR
from config.sources import SOURCES, Source, use
from database import repository as repo
from database.connection import get_engine
from database.dataset_models import (
    AggregateMetric, AggregatePrediction, AggregateSale, CalendarEvent, DatasetBase, DatasetInfo,
    OrderDetail, RunArchive, StoreDay,
)
from database.models import Base, ModelMetric, ModelRun
from src.datasets import dataco, m5, retail
from src.datasets.files import DatasetError, checksum, locate
from src.evaluation.metrics import to_level
from src.features.calendar import extra_calendar
from src.forecasting.intervals import apply_interval, fit_intervals
from src.forecasting.trainer import InsufficientDataError, TrainingResult, train, train_and_save

PIPELINES = {"m5": m5.load, "retail": retail.load, "dataco": dataco.load}
EXTRA = {"aggregate_sales": AggregateSale, "calendar_events": CalendarEvent,
         "store_days": StoreDay, "order_details": OrderDetail}
BASELINES = ("Naive", "Weekly Naive")
AGGREGATES = {"store": "Store", "category": "Category", "department": "Department"}
CHUNK = 20_000
PROPHET_LIMIT = 30      # Prophet fits each product separately, which is slow for many
M5_CLOSED = ((12, 25),)  # every M5 store is closed on Christmas Day (measured)

Log = Callable[[str], None]


def prepare(engine: Engine) -> None:
    """Create the tables of a dataset database."""
    repo.create_tables(engine)
    DatasetBase.metadata.create_all(engine)


def _dataset(key: str) -> Source:
    if key not in PIPELINES:
        raise DatasetError(f"'{key}' is not an importable dataset.")
    return SOURCES[key]


def import_source(key: str, engine: Engine | None = None, log: Log = lambda m: None) -> dict:
    """Read the dataset's files and replace its database contents.

    Everything is saved in one transaction: if anything fails, the old contents remain.
    """
    source = _dataset(key)
    engine = engine or get_engine(key)
    log("Looking for the files")
    files = locate(key)
    log("Reading and cleaning")
    bundle = PIPELINES[key](files)
    sales = bundle.tables["sales"]
    info = {"source_key": key, "imported_at": datetime.now(), "rows_read": bundle.rows_read,
            "first_date": sales["date"].min().date(), "last_date": sales["date"].max().date(),
            "details": json.dumps({
                "files": {name: checksum(path) for name, path in files.items()},
                "tables": {name: len(df) for name, df in bundle.tables.items()}})}
    log("Saving to the database")
    prepare(engine)
    with engine.begin() as conn:
        archived = _archive_runs(conn)
        for base in (DatasetBase, Base):
            for table in reversed(base.metadata.sorted_tables):
                if table is not RunArchive.__table__:  # earlier scores are history: keep them
                    conn.execute(delete(table))
        for name, df in bundle.tables.items():
            model = repo.TABLES.get(name) or EXTRA[name]
            for i in range(0, len(df), CHUNK):
                repo._insert(conn, model, df.iloc[i : i + CHUNK])
        conn.execute(insert(DatasetInfo), [info])
    repo.log_quality(engine, "sales", source.label, [
        {"column": "(all)", "rows": bundle.rows_read, "action": "info",
         "decision": f"{bundle.rows_read:,} source rows read; {len(sales):,} sales rows saved."},
        *bundle.log])
    repo.log_event(engine, "INFO", "datasets", f"Imported {source.label}."
                   + (f" {archived} earlier training run(s) kept in the history." if archived else ""))
    return info


def _archive_runs(conn) -> int:
    """Copy the training runs about to be replaced, with their scores, into run_archive."""
    runs = pd.read_sql(select(ModelRun), conn)
    if runs.empty:
        return 0
    metrics = pd.read_sql(select(ModelMetric).where(ModelMetric.level == "product"), conn)
    totals = pd.read_sql(select(AggregateMetric), conn)
    latest, now = runs["run_id"].max(), datetime.now()
    rows = []
    for run in runs.to_dict("records"):
        mine = metrics[metrics["run_id"] == run["run_id"]].drop(columns=["metric_id", "run_id"])
        mine_totals = totals.drop(columns="id") if run["run_id"] == latest else totals.iloc[:0]
        rows.append({**run, "archived_at": now,
                     "trained_at": pd.Timestamp(run["trained_at"]).to_pydatetime(),
                     "data_start": pd.Timestamp(run["data_start"]).date(),
                     "data_end": pd.Timestamp(run["data_end"]).date(),
                     "metrics": mine.to_json(orient="records"),
                     "aggregate_metrics": mine_totals.to_json(orient="records")})
    conn.execute(insert(RunArchive), rows)
    return len(rows)


def archived_runs(engine: Engine) -> pd.DataFrame:
    """Runs of earlier imports, newest first, with the champion's daily test WAPE."""
    archive = read(engine, RunArchive, ["archived_at", "trained_at", "data_start", "data_end"])
    if archive.empty:
        return archive.assign(wape=pd.Series(dtype=float))

    def test_wape(row) -> float | None:
        m = pd.read_json(io.StringIO(row["metrics"]), orient="records")
        if m.empty:
            return None
        m = m[(m["model_name"] == row["champion"]) & (m["split"] == "test")
              & (m["window_days"] == 1)]
        return float(m["wape"].iloc[0]) if len(m) else None

    return (archive.assign(wape=archive.apply(test_wape, axis=1))
            .sort_values(["archived_at", "run_id"], ascending=False, ignore_index=True))


def _has(engine: Engine, model) -> bool:
    return inspect(engine).has_table(model.__tablename__)


def read(engine: Engine, model, date_columns: list[str] | None = None) -> pd.DataFrame:
    """All rows of a dataset table; empty when the dataset has not been imported."""
    if not _has(engine, model):
        return pd.DataFrame(columns=[c.name for c in model.__table__.columns])
    return repo._read(engine, select(model), date_columns)


def dataset_info(engine: Engine) -> dict | None:
    info = read(engine, DatasetInfo)
    if info.empty:
        return None
    row = info.iloc[0].to_dict()
    return row | {"details": json.loads(row["details"])}


# -------------------------------------------------------------------- training
def modelling_sales(source: Source, sales: pd.DataFrame) -> pd.DataFrame:
    """The sales the models may learn from."""
    if source.model_end is None or sales.empty:
        return sales
    end = pd.Timestamp(source.model_end)
    sales = sales[sales["date"] <= end]
    seen = sales.groupby("product_id")["date"].agg(["min", "max"])
    lasting = seen[(seen["min"] <= end - pd.Timedelta(days=365))
                   & (seen["max"] >= end - pd.Timedelta(days=14))].index
    return sales[sales["product_id"].isin(lasting)]


def train_source(key: str, engine: Engine | None = None, use_prophet: bool = False,
                 log: Log = lambda m: None, models_dir=MODELS_DIR) -> TrainingResult:
    """Train, evaluate and forecast one dataset. Scores are never shared between datasets."""
    source = _dataset(key)
    engine = engine or get_engine(key)
    with use(key), extra_calendar(**calendar_inputs(key, engine)):
        result = train_and_save(
            engine, use_prophet=use_prophet, log=log, baselines=BASELINES,
            models_dir=models_dir / key if models_dir else None,
            select=lambda sales: modelling_sales(source, sales))
        _train_aggregates(engine, use_prophet, log)
    return result


def calendar_inputs(key: str, engine: Engine) -> dict:
    """Extra model inputs for datasets with a calendar of their own (M5: events, SNAP days and
    Christmas closures). Kept because they lowered the M5 validation error; see
    docs/DATASET_DOCUMENTATION.md."""
    if key != "m5":
        return {}
    stores = read(engine, AggregateSale)
    stores = pd.Series(sorted(set(stores.loc[stores["level"] == "store", "key"])), dtype=str)
    return {"events": read(engine, CalendarEvent, ["date"])[["date", "event_type"]],
            "snap_stores": stores.str[:2].value_counts().to_dict() or None,
            "closed": M5_CLOSED}


def _train_aggregates(engine: Engine, use_prophet: bool, log: Log) -> None:
    totals = read(engine, AggregateSale, ["date"])
    if totals.empty:
        return
    predictions, metrics = [], []
    for level, rows in totals[totals["units"] > 0].groupby("level"):
        log(f"Training {level} forecasts")
        frame = pd.DataFrame({
            "date": rows["date"], "product_id": rows["key"], "category": level,
            "quantity_sold": rows["units"], "unit_price": rows["revenue"] / rows["units"],
            "revenue": rows["revenue"], "discount": 0.0, "is_outlier": False})
        try:
            r = train(frame, use_prophet=use_prophet, baselines=BASELINES)
        except InsufficientDataError:
            continue
        future = r.forecasts.rename(columns={
            "product_id": "key", "forecast_date": "date", "predicted_demand": "predicted",
            "lower_bound": "low", "upper_bound": "high"}).assign(level=level, kind="future", actual=None)
        predictions.append(future)
        if len(r.backtest):
            mine = r.backtest[r.backtest["model_name"] == r.champion]
            test = to_level(mine[mine["split"] == "test"], "product", {})
            intervals = fit_intervals(to_level(mine[mine["split"] == "validation"], "product", {}))
            for name, g in test.groupby("key"):
                low, high = apply_interval(g["predicted"], name, intervals)
                predictions.append(g[["key", "date", "actual", "predicted"]].assign(
                    low=low, high=high, level=level, kind="test", model_name=r.champion))
            m = r.metrics[r.metrics["level"] == "product"]
            metrics.append(m.assign(level=level, champion=m["model_name"] == r.champion))
    columns = ["level", "key", "date", "kind", "model_name", "actual", "predicted", "low", "high"]
    with engine.begin() as conn:
        conn.execute(delete(AggregatePrediction))
        conn.execute(delete(AggregateMetric))
        for p in predictions:
            repo._insert(conn, AggregatePrediction, p[columns])
        for m in metrics:
            repo._insert(conn, AggregateMetric, m[
                ["level", "model_name", "champion", "split", "window_days", "wape", "mae", "rmse"]])
