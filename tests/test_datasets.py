"""The imported datasets: downloading, cleaning, isolation, training and the dashboard."""
from __future__ import annotations

import io
import os
import threading
import urllib.error
import urllib.request
import zipfile

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from config.settings import ROOT, money, settings
from config.sources import SOURCES, activate, active, use
from dashboard import common
from database import connection
from database import repository as repo
from database.connection import make_engine, source_url
from src.datasets import files, m5, service
from src.datasets.dataco import load as load_dataco
from src.datasets.files import DatasetError
from src.datasets.retail import load as load_retail
from src.eda import analysis, dataset_views
from src.features.calendar import days_to_festival, extra_calendar, extra_features, is_holiday
from src.forecasting.models import build, origin_step
from src.features.engineering import build_panel
from src.production.simulation import Assumptions, opening_stock, simulate
from tests.conftest import make_forecasts, make_sales

REAL_RAW = files.RAW_DIR
M5_UNITS = 66_927_173   # units in the whole real file (measured; docs/DATASET_DOCUMENTATION.md)
PAGES = ["overview", "sales", "forecasting", "inventory", "production", "recommendations",
         "model_performance", "data_management"]


# ------------------------------------------------------------------ test files
def retail_frame(days: int = 130, start: str = "2023-01-01") -> pd.DataFrame:
    rng = np.random.default_rng(1)
    rows = [{"Date": f"{d:%Y-%m-%d}", "Store ID": s, "Product ID": p, "Category": "Toys",
             "Region": "North", "Inventory Level": 200, "Units Sold": int(rng.poisson(40)) + 1,
             "Units Ordered": 50, "Demand Forecast": 41.0, "Price": 10.0, "Discount": 10,
             "Weather Condition": "Sunny", "Holiday/Promotion": 0, "Competitor Pricing": 9.0,
             "Seasonality": "Winter"}
            for d in pd.date_range(start, periods=days) for s in ("S001", "S002")
            for p in ("P0001", "P0002")]
    return pd.DataFrame(rows)


def dataco_frame(start: str = "2016-05-01", days: int = 520) -> pd.DataFrame:
    rows, n = [], 0
    for i, d in enumerate(pd.date_range(start, periods=days)):
        for product, quantity in (("365", 3), ("403", 2)):
            n += 1
            rows.append({
                "order date (DateOrders)": f"{d.month}/{d.day}/{d.year} 10:30",
                "Order Item Id": str(n), "Order Id": str(1000 + i), "Product Card Id": product,
                "Product Name": f"Product {product}", "Category Name": "Cleats",
                "Order Item Quantity": quantity, "Order Item Product Price": 50.0,
                "Order Item Discount Rate": 0.1, "Order Item Total": quantity * 45.0,
                "Benefit per order": 12.0, "Days for shipping (real)": 5,
                "Days for shipment (scheduled)": 2, "Late_delivery_risk": 1,
                "Order Region": "Caribbean", "Order Status": "COMPLETE", "Market": "LATAM",
                "Customer Segment": "Consumer", "Shipping Mode": "First Class",
                "Delivery Status": "Late delivery", "Customer Email": "someone@example.com",
                "Customer Password": "secret", "Customer Fname": "Niño",
                "Customer Street": "1 Main St"})
    return pd.DataFrame(rows)


def m5_frames(days: int = 130, items: int = 4):
    rng = np.random.default_rng(2)
    dates = pd.date_range("2015-11-01", periods=days)
    d = [f"d_{i + 1}" for i in range(days)]
    rows = []
    for s in ("CA_1", "TX_1"):
        for i in range(items):
            dept = f"FOODS_{i % 2 + 1}"
            rows.append({"id": "x", "item_id": f"{dept}_{i:03d}", "dept_id": dept, "cat_id": "FOODS",
                         "store_id": s, "state_id": s[:2],
                         **dict(zip(d, rng.poisson(5 + i, days)))})
    week = np.arange(days) // 7
    calendar = pd.DataFrame({
        "date": dates.strftime("%Y-%m-%d"), "wm_yr_wk": 11101 + week, "d": d,
        "event_name_1": ["Christmas" if (x.month, x.day) == (12, 25) else None for x in dates],
        "event_type_1": ["National" if (x.month, x.day) == (12, 25) else None for x in dates],
        "event_name_2": None, "event_type_2": None})
    sales = pd.DataFrame(rows)
    prices = pd.DataFrame([{"store_id": s, "item_id": i, "wm_yr_wk": w, "sell_price": 2.0}
                           for s in ("CA_1", "TX_1") for i in sales["item_id"].unique()
                           for w in sorted(set(calendar["wm_yr_wk"]))])
    return sales, calendar, prices


def write_files(key: str, folder) -> None:
    target = folder / key
    target.mkdir(parents=True, exist_ok=True)
    if key == "retail":
        retail_frame().to_csv(target / "retail_store_inventory.csv", index=False)
    elif key == "dataco":
        dataco_frame().to_csv(target / "DataCoSupplyChainDataset.csv", index=False, encoding="cp1252")
    else:
        for name, df in zip(("sales_train_evaluation", "calendar", "sell_prices"), m5_frames()):
            df.to_csv(target / f"{name}.csv", index=False)


@pytest.fixture
def raw(tmp_path, monkeypatch):
    """An empty data/raw folder, so tests never touch the real one."""
    path = tmp_path / "raw"
    path.mkdir()
    monkeypatch.setattr(files, "RAW_DIR", path)
    return path


@pytest.fixture
def no_kaggle(monkeypatch, tmp_path):
    for name in ("KAGGLE_API_TOKEN", "KAGGLE_USERNAME", "KAGGLE_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("KAGGLE_CONFIG_DIR", str(tmp_path / "none"))


@pytest.fixture
def engines(tmp_path, monkeypatch):
    """A separate temporary database for every source, used by the whole app."""
    made = {k: make_engine(f"sqlite:///{(tmp_path / f'{k}.db').as_posix()}") for k in SOURCES}
    for e in made.values():
        repo.create_tables(e)
    monkeypatch.setattr(connection, "get_engine", lambda source="synthetic": made[source])
    monkeypatch.setattr(common, "get_engine", lambda source="synthetic": made[source])
    common.refresh()
    yield made
    common.refresh()
    for e in made.values():
        e.dispose()


def csv(tmp_path, df: pd.DataFrame, name: str = "f.csv"):
    path = tmp_path / name
    df.to_csv(path, index=False, encoding="cp1252")
    return path


# ---------------------------------------------------------------------- sources
def test_default_source_is_the_demo_data():
    assert active().key == "synthetic"
    assert settings.horizons == (7, 30, 90) and settings.currency_symbol == "₹"


def test_use_switches_settings_and_restores_them():
    with use("m5"):
        assert settings.horizons == (7, 28, 90) and money(1_500_000) == "$1.50 M"
    with use("retail"):
        assert money(2500) == "2.50 K"
    assert active().synthetic


def test_unknown_source_is_refused():
    with pytest.raises(KeyError):
        activate("nope")
    with pytest.raises(DatasetError):
        service.import_source("synthetic")


def test_one_thread_cannot_change_the_source_of_another():
    seen = []

    def other():
        activate("dataco")
        seen.append(active().key)

    t = threading.Thread(target=other)
    t.start()
    t.join()
    assert seen == ["dataco"] and active().key == "synthetic"


def test_calendar_follows_the_source():
    day = pd.DatetimeIndex(["2015-07-04", "2015-12-25"])
    with use("m5"):
        assert is_holiday(day).all() and list(days_to_festival(day)) == [45, 0]
    with use("retail"):
        assert not is_holiday(day).any() and (days_to_festival(day) == 45).all()


# ---------------------------------------------------------------------- pipelines
def test_retail_cleaning(tmp_path):
    df = retail_frame(days=3).astype(object)
    df.loc[0, "Date"] = "not a date"
    df.loc[1, "Units Sold"] = -5
    df.loc[2, "Price"] = "abc"
    df.loc[3, "Units Sold"] = 0
    df = pd.concat([df, df.iloc[[5]]])
    b = load_retail({"retail_store_inventory.csv": csv(tmp_path, df)})
    assert b.rows_read == 13 and len(b.tables["store_days"]) == 9 and len(b.tables["sales"]) == 8
    assert {"Missing or unreadable date.", "The same store, product and day appears twice."} <= {
        entry["decision"] for entry in b.log}
    s = b.tables["sales"].iloc[0]
    assert s["revenue"] == pytest.approx(s["quantity_sold"] * 10 * 0.9)


def test_retail_stock_is_opening_stock_less_the_days_sales(tmp_path):
    df = retail_frame(days=2)
    b = load_retail({"retail_store_inventory.csv": csv(tmp_path, df)})
    stock = b.tables["inventory"].set_index(["product_id", "warehouse_location"])
    last = df[(df["Date"] == "2023-01-02") & (df["Store ID"] == "S001")
              & (df["Product ID"] == "P0001")].iloc[0]
    assert stock.at[("P0001", "S001"), "current_stock"] == 200 - last["Units Sold"]


def test_no_dataset_invents_costs_or_production(tmp_path):
    b = load_retail({"retail_store_inventory.csv": csv(tmp_path, retail_frame(days=2))})
    assert b.tables["products"]["unit_cost"].isna().all()
    assert "production" not in b.tables and "suppliers" not in b.tables


def test_retail_ignores_the_leaky_forecast_column(tmp_path):
    df = retail_frame(days=2).drop(columns="Demand Forecast")
    b = load_retail({"retail_store_inventory.csv": csv(tmp_path, df)})
    assert not any("forecast" in c for t in b.tables.values() for c in t.columns)


def test_dataco_dates_are_month_first(tmp_path):
    df = dataco_frame(start="2016-02-01", days=1)     # written as 2/1/2016
    b = load_dataco({"DataCoSupplyChainDataset.csv": csv(tmp_path, df)})
    assert b.tables["sales"]["date"].iloc[0] == pd.Timestamp("2016-02-01")


def test_dataco_keeps_every_item_of_an_order(tmp_path):
    b = load_dataco({"DataCoSupplyChainDataset.csv": csv(tmp_path, dataco_frame(days=10))})
    assert len(b.tables["sales"]) == 20
    assert b.tables["order_details"]["order_id"].nunique() == 10


def test_dataco_cancelled_orders_are_stored_but_not_sold(tmp_path):
    df = dataco_frame(days=5)
    df.loc[0, "Order Status"], df.loc[1, "Order Status"] = "CANCELED", "SUSPECTED_FRAUD"
    b = load_dataco({"DataCoSupplyChainDataset.csv": csv(tmp_path, df)})
    assert len(b.tables["sales"]) == 8 and len(b.tables["order_details"]) == 10


def test_dataco_never_loads_personal_data(tmp_path):
    b = load_dataco({"DataCoSupplyChainDataset.csv": csv(tmp_path, dataco_frame(days=3))})
    for table in b.tables.values():
        assert not any(w in c.lower() for c in table.columns
                       for w in ("email", "password", "fname", "lname", "street"))
        assert "someone@example.com" not in table.to_csv()


def m5_files(tmp_path, frames):
    return {n: csv(tmp_path, f, n) for n, f in
            zip(("sales_train_evaluation.csv", "calendar.csv", "sell_prices.csv"), frames)}


def test_m5_totals_cover_every_product(tmp_path, monkeypatch):
    monkeypatch.setenv("NEXUS_M5_PRODUCTS", "2")
    frames = m5_frames()
    b = m5.load(m5_files(tmp_path, frames))
    days = [c for c in frames[0] if c.startswith("d_")]
    totals = b.tables["aggregate_sales"]
    for level in ("store", "category", "department"):
        assert totals[totals["level"] == level]["units"].sum() == frames[0][days].to_numpy().sum()
    assert len(b.tables["products"]) == 2
    assert set(b.tables["calendar_events"]["event"]) == {"Christmas"}


def test_extra_calendar_inputs_are_off_unless_switched_on():
    days = pd.date_range("2015-12-01", "2015-12-31")
    assert extra_features(days) == {}
    with extra_calendar():                       # what every dataset but M5 gets
        assert extra_features(days) == {}
    assert extra_features(days) == {}


def test_extra_calendar_inputs_by_hand():
    days = pd.DatetimeIndex(["2016-02-07", "2016-03-01", "2016-03-02", "2015-12-25"])
    events = pd.DataFrame({"date": pd.to_datetime(["2016-02-07"]), "event_type": ["Sporting"]})
    with extra_calendar(events, {"CA": 4, "TX": 3, "WI": 3}, ((12, 25),)):
        f = extra_features(days)
    assert list(f["event_sporting"]) == [1, 0, 0, 0] and not f["event_national"].any()
    # 7 Feb and 1 March: CA (4 stores) and TX (3); 2 March: CA and WI (3); 25 Dec: none
    assert list(f["snap_share"]) == pytest.approx([.7, .7, .7, 0])
    assert list(f["closed"]) == [0, 0, 0, 1]


def test_m5_keeps_events_after_the_last_sale(tmp_path):
    sales, calendar, prices = m5_frames(days=130)
    extra = pd.DataFrame({"date": pd.date_range("2016-03-10", periods=28).strftime("%Y-%m-%d"),
                          "wm_yr_wk": 99999, "d": [f"d_{131 + i}" for i in range(28)],
                          "event_name_1": None, "event_type_1": None,
                          "event_name_2": None, "event_type_2": None})
    extra.loc[3, ["event_name_1", "event_type_1"]] = ["Easter", "Cultural"]
    b = m5.load(m5_files(tmp_path, (sales, pd.concat([calendar, extra]), prices)))
    ev = b.tables["calendar_events"]
    assert ev["date"].max() == pd.Timestamp("2016-03-13") > b.tables["sales"]["date"].max()


def test_m5_sales_match_the_file(tmp_path):
    frames = m5_frames()
    b = m5.load(m5_files(tmp_path, frames))
    sales, item = b.tables["sales"], "FOODS_1_000"
    expected = frames[0][frames[0]["item_id"] == item]["d_1"].sum()
    got = sales[(sales["product_id"] == item) & (sales["date"] == "2015-11-01")]
    assert got["quantity_sold"].sum() == expected
    assert got["revenue"].sum() == pytest.approx(expected * 2.0)
    assert (sales["quantity_sold"] > 0).all()


def test_m5_product_choice_ignores_the_test_period():
    units = pd.DataFrame(1, index=["A", "B"], columns=range(800))
    units.loc["A", :439] = 5         # A sells best before the backtest periods ...
    units.loc["B", 440:] = 1000      # ... and B only during them
    assert m5.choose_products(units, pd.Series({"A": "x", "B": "x"}), 1) == ["A"]


@pytest.mark.parametrize("change, message", [
    (lambda s, c, p: (s.drop(columns="item_id"), c, p), "item_id"),
    (lambda s, c, p: (s, c.iloc[:50], p), "does not cover"),
    (lambda s, c, p: (pd.concat([s, s.iloc[[0]]]), c, p), "twice"),
    (lambda s, c, p: (s.drop(columns=[x for x in s if x.startswith("d_")]), c, p), "daily columns"),
])
def test_m5_wrong_files_are_explained(tmp_path, change, message):
    with pytest.raises(DatasetError, match=message):
        m5.load(m5_files(tmp_path, change(*m5_frames())))


@pytest.mark.parametrize("content", ["", "a,b\n1,2\n", "Date,Store ID\n", "\x00\x01garbage"])
def test_invalid_csv_files_are_refused(tmp_path, content):
    path = tmp_path / "retail_store_inventory.csv"
    path.write_text(content)
    with pytest.raises(DatasetError):
        load_retail({path.name: path})


def test_file_with_no_usable_rows_is_refused(tmp_path):
    df = retail_frame(days=1).assign(Date="nonsense")
    with pytest.raises(DatasetError, match="No usable rows"):
        load_retail({"retail_store_inventory.csv": csv(tmp_path, df)})


# ------------------------------------------------------------- files and downloads
@pytest.mark.parametrize("key", service.PIPELINES)
def test_missing_files_are_reported(raw, key):
    assert not files.available(key)
    with pytest.raises(DatasetError, match="Missing"):
        files.locate(key)
    assert "Import it" in files.manual_steps(SOURCES[key])


def test_zip_is_extracted_safely(raw):
    (raw / "retail").mkdir()
    with zipfile.ZipFile(raw / "retail" / "download.zip", "w") as z:
        z.writestr("../../retail_store_inventory.csv", "ok")
        z.writestr("evil.py", "bad")
    found = files.locate("retail")
    assert found["retail_store_inventory.csv"] == raw / "retail" / "retail_store_inventory.csv"
    assert not (raw.parent / "retail_store_inventory.csv").exists()
    assert not list(raw.rglob("evil.py"))


def test_damaged_zip_is_reported(raw):
    (raw / "retail").mkdir()
    (raw / "retail" / "download.zip").write_bytes(b"not a zip")
    with pytest.raises(DatasetError, match="damaged"):
        files.locate("retail")


def test_uploads(raw):
    with pytest.raises(DatasetError, match="Expected"):
        files.save_upload("retail", "other.csv", b"x")
    with pytest.raises(DatasetError, match="valid zip"):
        files.save_upload("retail", "x.zip", b"x")
    for sent in ("..\\..\\RETAIL_store_inventory.csv", "../../retail_store_inventory.csv",
                 "C:\\Users\\me\\retail_store_inventory.csv", "retail_store_inventory.csv"):
        path = files.save_upload("retail", sent, b"x")  # Windows and POSIX paths alike
        assert path == raw / "retail" / "retail_store_inventory.csv"
    assert sorted(p.name for p in (raw / "retail").iterdir()) == ["retail_store_inventory.csv"]


def test_m5_download_needs_a_token(raw, no_kaggle):
    with pytest.raises(DatasetError, match="token"):
        files.download("m5")


def _zip_bytes() -> bytes:
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        z.writestr("retail_store_inventory.csv", "new")
    return out.getvalue()


def test_download_saves_the_zip(raw, no_kaggle):
    asked = []
    files.download("retail", opener=lambda r: asked.append(r) or io.BytesIO(_zip_bytes()))
    assert files.locate("retail")["retail_store_inventory.csv"].read_text() == "new"
    assert asked[0].get_header("Authorization") is None


@pytest.mark.parametrize("failure", [
    urllib.error.HTTPError("u", 403, "no", {}, None), urllib.error.URLError("offline"),
    TimeoutError()])
def test_failed_download_keeps_the_old_files(raw, no_kaggle, failure):
    write_files("retail", raw)
    before = files.locate("retail")["retail_store_inventory.csv"].read_bytes()

    def fail(request):
        raise failure

    with pytest.raises(DatasetError):
        files.download("retail", opener=fail)
    assert files.locate("retail")["retail_store_inventory.csv"].read_bytes() == before
    assert not list(raw.rglob("*.part"))


def test_a_web_page_instead_of_a_zip_is_refused(raw, no_kaggle):
    with pytest.raises(DatasetError, match="did not send a zip"):
        files.download("retail", opener=lambda r: io.BytesIO(b"<html>sign in</html>"))


def test_credentials_are_not_sent_to_other_hosts():
    request = urllib.request.Request("https://www.kaggle.com/x", headers={"Authorization": "Bearer t"})
    redirect = files._SafeRedirect().redirect_request
    assert redirect(request, None, 302, "", {}, "https://storage.example.com/y").get_header(
        "Authorization") is None
    assert redirect(request, None, 302, "", {}, "https://www.kaggle.com/y").get_header(
        "Authorization") == "Bearer t"


# ---------------------------------------------------------------------- isolation
def test_every_source_has_its_own_database():
    urls = {k: source_url(k, "sqlite:///C:/x/nexus.db") for k in SOURCES}
    assert urls["synthetic"] == "sqlite:///C:/x/nexus.db"
    assert urls["m5"].endswith("nexus_m5.db") and len(set(urls.values())) == len(SOURCES)
    assert source_url("m5", "postgresql+psycopg://u:p@h/db") == "postgresql+psycopg://u:p@h/db"


def test_importing_one_dataset_changes_no_other(raw, engines):
    make = pd.DataFrame({"product_id": ["P001"], "product_name": "Fan", "category": "Cooling",
                         "unit_price": 1.0, "unit_cost": 1.0, "production_cost": 1.0,
                         "reorder_level": 1, "lead_time_days": 1, "sourcing": "make",
                         "min_batch_size": 1})
    repo.save_table(engines["synthetic"], "products", make)
    for key in service.PIPELINES:
        write_files(key, raw)
        service.import_source(key, engines[key])
    assert repo.product_ids(engines["synthetic"]) == {"P001"}
    assert repo.product_ids(engines["retail"]) == {"P0001", "P0002"}
    assert repo.product_ids(engines["dataco"]) == {"365", "403"}
    assert all(i.startswith("FOODS") for i in repo.product_ids(engines["m5"]))
    assert not service._has(engines["synthetic"], service.OrderDetail)


def test_importing_twice_does_not_double_the_data(raw, engine):
    write_files("retail", raw)
    service.import_source("retail", engine)
    first = repo.table_counts(engine)
    service.import_source("retail", engine)
    assert repo.table_counts(engine) == first


def test_failed_import_keeps_the_old_data(raw, engine, monkeypatch):
    write_files("retail", raw)
    service.import_source("retail", engine)
    before = repo.table_counts(engine)
    monkeypatch.setitem(service.EXTRA, "store_days", None)   # fails halfway through saving
    with pytest.raises(Exception):
        service.import_source("retail", engine)
    assert repo.table_counts(engine) == before and service.dataset_info(engine)


def test_import_records_where_the_data_came_from(raw, engine):
    write_files("retail", raw)
    service.import_source("retail", engine)
    info = service.dataset_info(engine)
    assert info["rows_read"] == 520 and len(info["details"]["files"]["retail_store_inventory.csv"]) == 64


# ----------------------------------------------------------------------- training
def test_simple_baselines():
    panel = build_panel(make_sales(60))
    naive, weekly = build("Naive").fit(panel).predict(10), build("Weekly Naive").fit(panel).predict(10)
    units = panel.units["P001"].to_numpy()
    assert (naive["P001"] == units[-1]).all()
    assert list(weekly["P001"]) == [*units[-7:], *units[-7:-4]]


def test_large_datasets_use_fewer_origins_but_every_weekday():
    assert origin_step(24 * 1096) == 5
    assert all(origin_step(n) % 7 for n in range(0, 3_000_000, 10_000))


def test_discontinued_products_are_not_modelled():
    old, kept = make_sales(400, start="2016-06-01", ids=("P001",)), make_sales(
        600, start="2016-06-01", ids=("P002",))
    out = service.modelling_sales(SOURCES["dataco"], pd.concat([old, kept]))
    assert set(out["product_id"]) == {"P002"} and out["date"].max() == pd.Timestamp("2017-09-30")


def test_only_m5_training_uses_the_extra_calendar(raw, engines, monkeypatch):
    for key in ("retail", "m5"):
        write_files(key, raw)
        service.import_source(key, engines[key])
    assert service.calendar_inputs("retail", engines["retail"]) == {}
    inputs = service.calendar_inputs("m5", engines["m5"])
    assert inputs["snap_stores"] == {"CA": 1, "TX": 1} and inputs["closed"] == ((12, 25),)
    seen = {}
    day = pd.date_range("2016-01-01", periods=3)
    monkeypatch.setattr(service, "train_and_save", lambda engine, **kw: seen.setdefault(
        active().key, set(extra_features(day))))
    monkeypatch.setattr(service, "_train_aggregates", lambda *a: None)
    for key in ("m5", "retail"):
        service.train_source(key, engines[key], models_dir=None)
    assert {"snap_share", "closed", "event_national"} <= seen["m5"] and seen["retail"] == set()
    assert extra_features(pd.date_range("2016-01-01", periods=3)) == {}  # switched off again


def test_reimport_keeps_earlier_training_runs(raw, engines):
    write_files("m5", raw)
    e = engines["m5"]
    service.import_source("m5", e)
    first = service.train_source("m5", e, models_dir=None)
    run_id = int(repo.load_runs(e).iloc[0]["run_id"])
    version = repo.load_runs(e).iloc[0]["version"]
    scores = pd.DataFrame([  # the test files are too short to backtest, so store scores directly
        {"run_id": run_id, "model_name": first.champion, "split": s, "level": "product",
         "window_days": w, "mae": 1.0, "rmse": 1.0, "wape": wape, "mape": None, "bias": 0.0,
         "n_points": 10} for s, w, wape in [("test", 1, 27.7), ("test", 28, 17.4),
                                            ("validation", 1, 30.1)]])
    totals = pd.DataFrame([{"level": "store", "model_name": "XGBoost", "champion": True,
                            "split": "test", "window_days": 28, "wape": 2.8, "mae": 1.0,
                            "rmse": 1.0}])
    with e.begin() as conn:
        repo._insert(conn, repo.ModelMetric, scores)
        repo._insert(conn, service.AggregateMetric, totals)

    service.import_source("m5", e)                      # replaces data, forecasts and runs
    assert repo.load_runs(e).empty and repo.load_forecasts(e, all_runs=True).empty
    kept = service.archived_runs(e)
    assert len(kept) == 1 and kept.loc[0, "version"] == version
    assert kept.loc[0, "champion"] == first.champion and kept.loc[0, "wape"] == pytest.approx(27.7)
    row = service.read(e, service.RunArchive).iloc[0]
    assert len(pd.read_json(io.StringIO(row["metrics"]))) == 3
    assert pd.read_json(io.StringIO(row["aggregate_metrics"]))["wape"].tolist() == [2.8]

    service.import_source("m5", e)                      # nothing new to keep
    assert len(service.archived_runs(e)) == 1
    service.train_source("m5", e, models_dir=None)
    common.refresh()
    at = page("model_performance", "m5")
    assert not at.exception
    history = next(f.value for f in at.dataframe if "import" in f.value.columns)
    assert list(history["import"].str.split(",").str[0]) == ["Current", "Earlier"]


def test_training_is_stored_only_in_its_own_database(raw, engines, tmp_path):
    for key in ("retail", "m5"):
        write_files(key, raw)
        service.import_source(key, engines[key])
    service.train_source("retail", engines["retail"], models_dir=tmp_path / "models")
    assert len(repo.load_runs(engines["retail"])) == 1 and repo.load_runs(engines["m5"]).empty
    assert (tmp_path / "models" / "retail" / "champion.joblib").exists()
    assert active().synthetic
    service.train_source("m5", engines["m5"], models_dir=None)
    p = service.read(engines["m5"], service.AggregatePrediction)
    assert set(p["level"]) == {"store", "category", "department"}


def test_backtest_uses_the_sources_horizons_and_baselines(raw, engine, monkeypatch):
    raw_file = raw / "retail"
    raw_file.mkdir()
    df = retail_frame(days=400)
    df[(df["Store ID"] == "S001") & (df["Product ID"] == "P0001")].to_csv(
        raw_file / "retail_store_inventory.csv", index=False)
    service.import_source("retail", engine)
    r = service.train_source("retail", engine, models_dir=None)
    assert {"Naive", "Weekly Naive"} <= set(r.metrics["model_name"])
    assert set(r.metrics["window_days"]) == {1, 7, 28, 90}
    assert r.details["periods"][0]["split"] == "test"
    assert (r.backtest["date"] > r.backtest["origin"]).all()


@pytest.mark.parametrize("key", ["retail", "dataco", "m5"])
def test_training_on_the_real_files(key, engine, monkeypatch):
    monkeypatch.setattr(files, "RAW_DIR", REAL_RAW)
    monkeypatch.setenv("NEXUS_M5_PRODUCTS", "20")  # all 200 would take far longer
    if not files.available(key):
        pytest.skip("The real dataset has not been downloaded.")
    if key == "m5" and not os.getenv("NEXUS_SLOW_TESTS"):
        pytest.skip("Takes several minutes. Set NEXUS_SLOW_TESTS=1 to run it.")
    service.import_source(key, engine)
    r = service.train_source(key, engine, models_dir=None)
    test = r.metrics.query("split == 'test' and level == 'product' and window_days == 1").set_index(
        "model_name")["wape"]
    assert 0 < test[r.champion] < test["Weekly Naive"]
    assert len(r.forecasts) and (r.forecasts["predicted_demand"] >= 0).all()
    if key == "m5":
        _check_real_m5(engine)


def _check_real_m5(engine):
    """The totals cover every product, whatever the size of the product sample."""
    totals = service.read(engine, service.AggregateSale, ["date"])
    assert totals.groupby("level")["key"].nunique().to_dict() == {
        "store": 10, "category": 3, "department": 7}
    assert (totals.groupby("level")["units"].sum() == M5_UNITS).all()
    assert (totals["date"].min(), totals["date"].max()) == (
        pd.Timestamp("2011-01-29"), pd.Timestamp("2016-05-22"))
    kept = repo.load_products(engine)["product_id"]
    assert kept.str.rsplit("_", n=1).str[0].nunique() == 7  # every department has a product
    m = service.read(engine, service.AggregateMetric)
    m = m[(m["split"] == "test") & (m["window_days"] == 1)]
    chosen = m[m["champion"].astype(bool)].set_index("level")["wape"]
    weekly = m[m["model_name"] == "Weekly Naive"].set_index("level")["wape"]
    assert set(chosen.index) == {"store", "category", "department"}
    assert (chosen < weekly.reindex(chosen.index)).all()
    p = service.read(engine, service.AggregatePrediction)
    assert (p[p["kind"] == "future"].groupby(["level", "key"]).size() == 90).all()


# --------------------------------------------------------------------- simulation
def test_simulation_follows_its_assumptions(products, suppliers):
    sales, forecasts = make_sales(200), make_forecasts({"P001": 30, "P002": 20, "P003": 40})
    empty = pd.DataFrame(columns=["product_id", "production_date", "units_produced",
                                  "production_capacity"])
    stock = opening_stock(forecasts, 14)
    assert stock.set_index("product_id").at["P001", "current_stock"] == 420

    def run(**kw):
        return simulate(products, forecasts, sales, stock.iloc[0:0], suppliers.iloc[0:0], empty,
                        Assumptions(**kw), 28, .95)

    low, high = run(capacity_pct=50), run(capacity_pct=300)
    assert len(low) == 3                                  # 'buy' products are simulated too
    assert low["capacity"].sum() * 6 == pytest.approx(high["capacity"].sum())
    assert low["unmet_demand"].sum() > high["unmet_demand"].sum()
    assert (run(batch_size=70)["recommended"] % 70 == 0).all()
    assert run(opening_days=365)["required"].sum() == 0


# ------------------------------------------------------------------------ analysis
def test_delivery_table_and_advice():
    orders = pd.DataFrame({"shipping_mode": ["A", "A", "B", "B"], "late": [True, True, False, True],
                           "delivery_status": ["Late delivery"] * 3 + ["Shipping canceled"],
                           "days_scheduled": 2, "days_actual": 4})
    t = dataset_views.delivery_by_mode(orders)
    assert list(t["late_pct"]) == [100, 0]
    assert [r["product_name"] for r in dataset_views.delivery_recommendations(t)] == ["A"]


def test_event_effect_compares_with_normal_days():
    days = pd.date_range("2015-01-01", periods=100)
    totals = pd.DataFrame({"level": "store", "key": "S", "date": days, "units": 100})
    totals.loc[50, "units"] = 150
    out = dataset_views.event_effect(totals, pd.DataFrame({"date": [days[50]], "event": ["X"]}))
    assert out.iloc[0]["effect_pct"] == pytest.approx(50)


def test_growth_ignores_a_part_first_month():
    # Data starts on 29 January: that month is not compared with the next January.
    days = pd.date_range("2015-01-29", "2016-02-29")
    sales = pd.DataFrame({"date": days, "product_id": "A", "revenue": 10.0})
    growth = analysis.yoy_growth(sales).set_index("month")["growth"]
    assert pd.Timestamp("2016-01-01") not in growth.index
    assert growth[pd.Timestamp("2016-02-01")] == pytest.approx(100 * (29 / 28 - 1))


def test_chain_share_compares_the_same_days_and_categories():
    days = pd.date_range("2016-01-01", periods=10)
    totals = pd.concat([
        pd.DataFrame({"level": "category", "key": "FOODS", "date": days, "revenue": 100.0}),
        pd.DataFrame({"level": "category", "key": "HOBBIES", "date": days, "revenue": 50.0}),
        pd.DataFrame({"level": "store", "key": "CA_1", "date": days, "revenue": 150.0})])
    sales = pd.DataFrame({"date": days[:5], "category": "FOODS", "revenue": 20.0})
    share = dataset_views.chain_share(sales, totals, days[0], days[4])
    assert share == {"shown": 100.0, "chain": 500.0, "share": 20.0}  # FOODS only, 5 days
    assert dataset_views.chain_share(sales, totals[totals["level"] == "store"], days[0], days[4]) is None
    assert dataset_views.chain_share(sales.iloc[:0], totals, days[0], days[4]) is None


def test_like_for_like_growth_leaves_out_new_products():
    days = pd.date_range("2015-01-01", "2016-01-31")
    old = pd.DataFrame({"date": days, "product_id": "A", "revenue": 10.0})
    new = pd.DataFrame({"date": days[days >= "2016-01-01"], "product_id": "B", "revenue": 10.0})
    sales = pd.concat([old, new])
    total = analysis.yoy_growth(sales).set_index("month")["growth"]
    same = analysis.yoy_growth(sales, like_for_like=True).set_index("month")["growth"]
    assert total[pd.Timestamp("2016-01-01")] == pytest.approx(100)  # B doubles the total
    assert same[pd.Timestamp("2016-01-01")] == pytest.approx(0)     # A alone did not grow


def test_selection_rule_names_the_days_that_ranked_the_products():
    first, last = pd.Timestamp("2011-01-29"), pd.Timestamp("2016-05-22")    # the real file
    rule = m5.selection_rule(200, first, last)
    assert "The 200 products" in rule and "from 29 May 2014 to 28 May 2015, before" in rule
    # Only sales inside those days may change the choice.
    days = pd.date_range(first, last)
    units = pd.DataFrame(0, index=["A", "B"], columns=range(len(days)))
    dept = pd.Series("D", index=units.index)
    units.loc["A", days.get_loc(pd.Timestamp("2014-05-28"))] = 100
    units.loc["A", days.get_loc(pd.Timestamp("2015-05-29"))] = 100
    units.loc["B", days.get_loc(pd.Timestamp("2014-05-29"))] = 1
    units.loc["B", days.get_loc(pd.Timestamp("2015-05-28"))] = 1
    assert m5.choose_products(units, dept, 1) == ["B"]
    # A file too short for a backtest ranks on every day, and does not claim otherwise.
    short = m5.selection_rule(2, pd.Timestamp("2016-01-01"), pd.Timestamp("2016-04-09"))
    assert "from 01 Jan 2016 to 09 Apr 2016. " in short and "before" not in short


def test_no_selection_rule_when_every_product_is_shown(raw, engines):
    write_files("m5", raw)
    service.import_source("m5", engines["m5"])      # keeps all 4 test products
    common.refresh()
    assert not any("Products covered" in c.value for c in page("sales", "m5").caption)


# ----------------------------------------------------------------------- dashboard
def page(name: str, key: str) -> AppTest:
    return AppTest.from_string(
        f"from config.sources import activate\nactivate('{key}')\n"
        f"from dashboard import {name}\n{name}.render()", default_timeout=120).run()


@pytest.mark.parametrize("key", service.PIPELINES)
def test_every_page_opens_for_every_dataset(key, raw, engines, monkeypatch):
    monkeypatch.setenv("NEXUS_M5_PRODUCTS", "2")  # M5 keeps 2 of its 4 test products
    write_files(key, raw)
    service.import_source(key, engines[key])
    service.train_source(key, engines[key], models_dir=None)
    common.refresh()
    for name in PAGES:
        at = page(name, key)
        assert not at.exception, f"{key}/{name}: {at.exception}"
        assert at.title
    text = " ".join(i.value for i in page("inventory", key).info)
    assert ("contains no stock" in text) == (key != "retail")
    assert any("Simulation" in w.value for w in page("production", key).warning)
    overview = page("overview", key)
    scope = [i.value for i in overview.info if "best-selling" in i.value]
    assert len(scope) == (key == "m5")
    if scope:
        assert "cover the 2 best-selling products only" in scope[0] and "% of the chain" in scope[0]
        assert "best sellers of each department" in scope[0]
    for name in ("sales", "forecasting", "production", "recommendations", "model_performance"):
        rules = [c.value for c in page(name, key).caption if "Products covered" in c.value]
        assert len(rules) == (key == "m5"), f"{key}/{name}"
        assert all("The 2 products are the best sellers of each department" in r for r in rules)
    labels = {m.label for m in overview.metric}
    assert ("Profit" in labels) == (key == "dataco") and "Gross profit" not in labels


@pytest.mark.parametrize("key", service.PIPELINES)
def test_pages_explain_a_dataset_that_is_not_imported(key, raw, engines):
    service.prepare(engines[key])
    for name in PAGES[:-1]:
        at = page(name, key)
        assert not at.exception and "not been imported" in at.info[0].value
    assert not page("data_management", key).exception


def test_switching_in_the_sidebar(raw, engines, monkeypatch):
    write_files("retail", raw)
    service.import_source("retail", engines["retail"])
    service.train_source("retail", engines["retail"], models_dir=None)
    monkeypatch.setattr("database.init_db.initialise", lambda *a, **k: False)
    common.refresh()
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120).run()
    assert not at.exception and "no sales yet" in at.info[0].value
    at.sidebar.selectbox(key="data_source").select("retail").run()
    assert not at.exception and at.title[0].value == "Executive overview"
    assert "Retail Inventory Dataset" in at.caption[0].value or any(
        "Retail Inventory Dataset" in c.value for c in at.caption)
    at.sidebar.selectbox(key="data_source").select("m5").run()
    assert "not been imported" in at.info[0].value
    at.sidebar.selectbox(key="data_source").select("synthetic").run()
    assert not at.exception and "no sales yet" in at.info[0].value
    assert repo.load_sales(engines["synthetic"]).empty


def test_demo_database_reset_is_not_offered_for_other_datasets(raw, engines):
    write_files("retail", raw)
    service.import_source("retail", engines["retail"])
    keys = {b.key for b in page("data_management", "retail").button}
    assert "reset_button" not in keys and "ds_import" in keys
