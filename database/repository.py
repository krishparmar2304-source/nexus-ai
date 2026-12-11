"""All reads and writes between pandas and the database."""
from __future__ import annotations

from datetime import datetime

import pandas as pd
from sqlalchemy import Engine, delete, func, insert, select, update
from sqlalchemy.orm import Session

from database.models import (
    BacktestPrediction, Base, DataQualityLog, Forecast, Inventory, ModelMetric, ModelRun,
    Product, Production, Sale, Supplier, SystemEvent,
)

TABLES = {
    "products": Product,
    "suppliers": Supplier,
    "inventory": Inventory,
    "sales": Sale,
    "production": Production,
}
# The columns that identify "the same record" when a file is uploaded again.
KEYS = {
    "products": ["product_id"],
    "suppliers": ["supplier_id"],
    "inventory": ["product_id", "warehouse_location"],
    "sales": ["transaction_id"],
    "production": ["production_id"],
}
CHUNK = 5000


def create_tables(engine: Engine) -> None:
    Base.metadata.create_all(engine)


def to_records(df: pd.DataFrame) -> list[dict]:
    """DataFrame -> list of plain Python dicts that every DB driver accepts."""
    out = df.copy()
    for col in out.columns:
        if pd.api.types.is_datetime64_any_dtype(out[col]):
            out[col] = pd.Series(list(out[col].dt.date), index=out.index, dtype=object)
        else:
            out[col] = out[col].astype(object)
    out = out.where(out.notna(), None)
    return out.to_dict("records")


def _insert(conn, model, df: pd.DataFrame) -> None:
    records = to_records(df)
    for i in range(0, len(records), CHUNK):
        conn.execute(insert(model), records[i : i + CHUNK])


# ------------------------------------------------------------------- writing
def save_table(engine: Engine, table: str, df: pd.DataFrame, mode: str = "append") -> dict:
    """Save cleaned rows.

    append  - insert new records and update the ones that already exist
              (existing sales transactions are skipped, never double-counted).
    replace - delete what is in the table first. Replacing *products* also removes
              everything that belongs to the old products (sales, stock, ...).
    """
    if mode not in {"append", "replace"}:
        raise ValueError(f"Unknown mode: {mode}")
    model, keys = TABLES[table], KEYS[table]
    result = {"inserted": 0, "updated": 0, "skipped": 0}

    with engine.begin() as conn:
        if mode == "replace":
            conn.execute(delete(model))
            _insert(conn, model, df)
            result["inserted"] = len(df)
            return result

        cols = [getattr(model, k) for k in keys]
        existing = {tuple(r) for r in conn.execute(select(*cols))}
        is_old = pd.Series([tuple(r) in existing for r in df[keys].to_numpy()], index=df.index,
                           dtype=bool)
        new, old = df[~is_old], df[is_old]
        _insert(conn, model, new)
        result["inserted"] = len(new)
        if table == "sales":
            result["skipped"] = len(old)
        else:
            for rec in to_records(old):
                where = [getattr(model, k) == rec[k] for k in keys]
                conn.execute(update(model).where(*where).values(**rec))
            result["updated"] = len(old)
    return result


def log_quality(engine: Engine, table: str, source: str, actions: list[dict]) -> None:
    if not actions:
        return
    now = datetime.now()
    rows = [
        {"logged_at": now, "table_name": table, "source": source[:200], "column_name": a["column"],
         "rows_affected": int(a["rows"]), "action": a["action"], "decision": a["decision"]}
        for a in actions
    ]
    with engine.begin() as conn:
        conn.execute(insert(DataQualityLog), rows)


def log_event(engine: Engine, level: str, component: str, message: str) -> None:
    with engine.begin() as conn:
        conn.execute(insert(SystemEvent).values(
            occurred_at=datetime.now(), level=level, component=component, message=message[:2000]))


def save_training_run(engine: Engine, run: dict, metrics: pd.DataFrame, backtest: pd.DataFrame,
                      forecasts: pd.DataFrame) -> int:
    """Store one training run. Old forecasts stay; only the bulky backtest is replaced."""
    with engine.begin() as conn:
        run_id = conn.execute(insert(ModelRun).values(**run)).inserted_primary_key[0]
        if len(metrics):
            _insert(conn, ModelMetric, metrics.assign(run_id=run_id))
        conn.execute(delete(BacktestPrediction))
        if len(backtest):
            _insert(conn, BacktestPrediction, backtest.assign(run_id=run_id))
        if len(forecasts):
            rows = to_records(forecasts.assign(run_id=run_id))
            for r in rows:
                r["forecast_created_at"] = run["trained_at"]
            conn.execute(insert(Forecast), rows)
    return run_id


# ------------------------------------------------------------------- reading
def _read(engine: Engine, query, dates: list[str] | None = None) -> pd.DataFrame:
    with engine.connect() as conn:
        df = pd.read_sql(query, conn)
    for col in dates or []:
        df[col] = pd.to_datetime(df[col])
    return df


def load_products(engine: Engine) -> pd.DataFrame:
    df = _read(engine, select(Product).order_by(Product.product_id))
    # Imported datasets have no costs: keep them as missing numbers, not as text.
    return df.astype({"unit_cost": float, "production_cost": float})


def load_sales(engine: Engine) -> pd.DataFrame:
    """Sales joined with product names and costs, plus gross profit."""
    query = (
        select(
            Sale.transaction_id, Sale.date, Sale.product_id, Product.product_name,
            Product.category, Sale.quantity_sold, Sale.unit_price, Sale.revenue, Sale.discount,
            Sale.region, Sale.sales_channel, Sale.is_outlier,
            (Sale.quantity_sold * Product.unit_cost).label("cost"),
        )
        .join(Product, Product.product_id == Sale.product_id)
        .order_by(Sale.date)
    )
    df = _read(engine, query, ["date"])
    df["cost"] = df["cost"].astype(float)  # missing when a dataset has no costs
    df["gross_profit"] = df["revenue"] - df["cost"]
    return df


def load_inventory(engine: Engine) -> pd.DataFrame:
    return _read(engine, select(Inventory), ["last_updated"])


def load_suppliers(engine: Engine) -> pd.DataFrame:
    return _read(engine, select(Supplier))


def load_production(engine: Engine) -> pd.DataFrame:
    return _read(engine, select(Production).order_by(Production.production_date),
                 ["production_date"])


def load_runs(engine: Engine) -> pd.DataFrame:
    return _read(engine, select(ModelRun).order_by(ModelRun.run_id.desc()),
                 ["trained_at", "data_start", "data_end"])


def _latest_run_id(engine: Engine) -> int | None:
    with engine.connect() as conn:
        return conn.execute(select(func.max(ModelRun.run_id))).scalar()


def load_forecasts(engine: Engine, all_runs: bool = False) -> pd.DataFrame:
    query = select(Forecast).order_by(Forecast.product_id, Forecast.forecast_date)
    if not all_runs:
        query = query.where(Forecast.run_id == _latest_run_id(engine))
    return _read(engine, query, ["forecast_date", "forecast_created_at"])


def load_metrics(engine: Engine, all_runs: bool = False) -> pd.DataFrame:
    query = select(ModelMetric)
    if not all_runs:
        query = query.where(ModelMetric.run_id == _latest_run_id(engine))
    return _read(engine, query)


def load_backtest(engine: Engine) -> pd.DataFrame:
    query = select(BacktestPrediction).where(BacktestPrediction.run_id == _latest_run_id(engine))
    return _read(engine, query, ["origin", "date"])


def load_quality_log(engine: Engine, limit: int = 500) -> pd.DataFrame:
    return _read(engine, select(DataQualityLog).order_by(DataQualityLog.id.desc()).limit(limit))


def load_events(engine: Engine, limit: int = 200) -> pd.DataFrame:
    return _read(engine, select(SystemEvent).order_by(SystemEvent.id.desc()).limit(limit))


def table_counts(engine: Engine) -> dict[str, int]:
    with Session(engine) as s:
        return {name: s.scalar(select(func.count()).select_from(m)) for name, m in TABLES.items()}


def product_ids(engine: Engine) -> set[str]:
    with Session(engine) as s:
        return set(s.scalars(select(Product.product_id)))
