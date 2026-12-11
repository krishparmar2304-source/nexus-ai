"""Database, ingestion, validation and cleaning."""
from __future__ import annotations

import pandas as pd
import pytest
from sqlalchemy.exc import IntegrityError

from config.settings import money
from database import repository as repo
from database.connection import check_connection, make_engine
from src.ingestion.loader import FileLoadError, read_file
from src.ingestion.sample_data import generate
from src.preprocessing import cleaning
from src.preprocessing.pipeline import ValidationError, clean_table, save_result
from src.preprocessing.validation import to_date, validate

TODAY = pd.Timestamp("2026-06-30")


def raw_sales(**changes) -> pd.DataFrame:
    row = {"transaction_id": "T1", "date": "2026-01-15", "product_id": "P001", "quantity_sold": "5",
           "unit_price": "100", "revenue": "500", "discount": "0", "region": "North",
           "sales_channel": "Online"}
    return pd.DataFrame([row | changes])


# ------------------------------------------------------------------- database
def test_connection_works(engine):
    assert check_connection(engine)[0]


def test_bad_connection_is_reported_without_the_password():
    bad = make_engine("postgresql+psycopg://user:secretpw@127.0.0.1:1/none?connect_timeout=1")
    ok, message = check_connection(bad)
    assert not ok and "secretpw" not in message


def test_foreign_keys_are_enforced(engine, products):
    sales = cleaning.clean_sales(raw_sales(), products, TODAY).clean
    with pytest.raises(IntegrityError):  # the product table is still empty
        repo.save_table(engine, "sales", sales)


def test_uploading_the_same_sales_twice_does_not_double_count(engine, products):
    repo.save_table(engine, "products", products)
    sales = cleaning.clean_sales(raw_sales(), products, TODAY).clean
    assert repo.save_table(engine, "sales", sales)["inserted"] == 1
    assert repo.save_table(engine, "sales", sales) == {"inserted": 0, "updated": 0, "skipped": 1}
    assert len(repo.load_sales(engine)) == 1


def test_append_updates_existing_products(engine, products):
    repo.save_table(engine, "products", products)
    products.loc[0, "unit_price"] = 999.0
    assert repo.save_table(engine, "products", products)["updated"] == 3
    assert repo.load_products(engine).loc[0, "unit_price"] == 999.0


def test_replacing_products_removes_their_sales(engine, products):
    repo.save_table(engine, "products", products)
    repo.save_table(engine, "sales", cleaning.clean_sales(raw_sales(), products, TODAY).clean)
    repo.save_table(engine, "products", products, mode="replace")
    assert repo.table_counts(engine) == {"products": 3, "suppliers": 0, "inventory": 0, "sales": 0,
                                         "production": 0}


# ------------------------------------------------------------------ ingestion
def test_excel_and_csv_read_the_same(tmp_path):
    raw = raw_sales()
    raw.to_csv(tmp_path / "a.csv", index=False)
    raw.to_excel(tmp_path / "a.xlsx", index=False)
    assert read_file(tmp_path / "a.csv").equals(read_file(tmp_path / "a.xlsx"))


@pytest.mark.parametrize("data,name", [(b"a,b\n", "x.csv"), (b"", "x.csv"), (b"hi", "x.pdf"),
                                       (b"not excel", "x.xlsx")])
def test_unusable_files_give_a_clear_error(data, name):
    with pytest.raises(FileLoadError):
        read_file(data, name)


# ----------------------------------------------------------------- validation
def test_missing_required_column_is_an_error():
    issues = validate(raw_sales().drop(columns="quantity_sold"), "sales")
    assert [i.column for i in issues if i.level == "error"] == ["quantity_sold"]


def test_aliases_are_accepted():
    df = raw_sales().rename(columns={"quantity_sold": "Qty", "product_id": "SKU"})
    assert not [i for i in validate(df, "sales") if i.level == "error"]


def test_unknown_products_are_reported():
    assert any("not in the product list" in i.message
               for i in validate(raw_sales(product_id="ZZZ"), "sales", {"P001"}))


def test_iso_and_indian_dates_are_both_understood():
    out = to_date(pd.Series(["2026-02-01", "01/02/2026", "31/01/2026", "rubbish", None]))
    assert list(out.dt.strftime("%Y-%m-%d").fillna("-")) == [
        "2026-02-01", "2026-02-01", "2026-01-31", "-", "-"]


# ------------------------------------------------------------------- cleaning
@pytest.mark.parametrize("changes,reason", [
    ({"product_id": None}, "Missing product ID"),
    ({"product_id": "P999"}, "not in the product list"),
    ({"date": None}, "date"),
    ({"date": "2030-01-01"}, "future"),
    ({"quantity_sold": "-3"}, "negative"),
    ({"quantity_sold": "0"}, "zero"),
    ({"quantity_sold": None, "revenue": None}, "Quantity is missing"),
])
def test_bad_rows_are_rejected_with_a_reason(products, changes, reason):
    r = cleaning.clean_sales(raw_sales(**changes), products, TODAY)
    assert r.clean.empty and len(r.rejected) == 1
    assert reason in r.rejected.iloc[0]["rejection_reason"]


def test_fixable_values_are_fixed(products):
    r = cleaning.clean_sales(raw_sales(product_id=" p1 ", unit_price=None, revenue=None,
                                       discount="10", region=None), products, TODAY)
    row = r.clean.iloc[0]
    assert (row["product_id"], row["unit_price"], row["discount"], row["region"]) == (
        "P001", 100.0, 0.1, "Unknown")
    assert row["revenue"] == pytest.approx(450)
    assert {"product_id", "unit_price", "discount", "region"} <= set(r.report["column"])


def test_missing_quantity_is_recovered_from_revenue(products):
    r = cleaning.clean_sales(raw_sales(quantity_sold=None), products, TODAY)
    assert r.clean.iloc[0]["quantity_sold"] == 5


def test_no_row_is_lost_silently(products):
    raw = pd.concat([raw_sales(), raw_sales(), raw_sales(transaction_id="T2", product_id=None),
                     raw_sales(transaction_id="T3")], ignore_index=True)
    r = cleaning.clean_sales(raw, products, TODAY)
    assert len(r.clean) + len(r.rejected) == r.rows_in == 4
    assert len(r.clean) == 2


def test_outliers_are_flagged_but_kept(products):
    raw = pd.concat([raw_sales(transaction_id=f"T{i}", quantity_sold="5") for i in range(50)]
                    + [raw_sales(transaction_id="BIG", quantity_sold="5000")], ignore_index=True)
    r = cleaning.clean_sales(raw, products, TODAY)
    assert len(r.clean) == 51
    assert list(r.clean.loc[r.clean["is_outlier"], "transaction_id"]) == ["BIG"]


def test_sales_with_only_the_required_columns(products):
    raw = raw_sales()[["date", "product_id", "quantity_sold"]]
    row = cleaning.clean_sales(raw, products, TODAY).clean.iloc[0]
    assert row["revenue"] == 500 and row["transaction_id"].startswith("AUTO-")


def test_negative_inventory_is_corrected_and_reported(products):
    raw = pd.DataFrame({"product_id": ["P001"], "current_stock": ["-5"], "reserved_stock": ["3"]})
    r = cleaning.clean_inventory(raw, products)
    assert r.clean.iloc[0]["current_stock"] == 0
    assert r.clean.iloc[0]["available_stock"] == -3  # reserved orders are a real backlog
    assert "Negative stock set to 0." in set(r.report["decision"])


def test_supplier_defaults(products):
    raw = pd.DataFrame({"supplier_id": ["S1"], "supplier_name": ["A"], "product_id": ["P001"],
                        "lead_time": [None]})
    row = cleaning.clean_suppliers(raw, products).clean.iloc[0]
    assert (row["lead_time"], row["minimum_order_quantity"], row["supplier_cost"]) == (14, 1, 60)


def test_production_with_only_the_required_columns(products):
    raw = pd.DataFrame({"product_id": ["P001"], "production_date": ["2026-01-05"],
                        "units_produced": ["10"]})
    row = cleaning.clean_production(raw, products).clean.iloc[0]
    assert (row["production_cost"], row["production_capacity"]) == (400, 10)


# ------------------------------------------------------------------- pipeline
def test_sample_data_loads_into_the_database(engine):
    """The whole pipeline, except that only part of the sales is used for speed."""
    data = generate()
    data["sales"] = data["sales"].head(3000)
    for table in ("products", "suppliers", "inventory", "sales", "production"):
        result = clean_table(data[table], table, engine)
        save_result(result, engine, "replace", write_files=False)
        assert len(result.clean) + len(result.rejected) == result.rows_in
    assert all(repo.table_counts(engine).values())
    assert len(repo.load_quality_log(engine))


def test_products_must_be_loaded_first(engine):
    with pytest.raises(ValidationError, match="product list first"):
        clean_table(raw_sales(), "sales", engine)


def test_a_file_with_no_valid_rows_never_wipes_the_table(engine, products):
    repo.save_table(engine, "products", products)
    repo.save_table(engine, "sales", cleaning.clean_sales(raw_sales(), products, TODAY).clean)
    with pytest.raises(ValidationError):
        save_result(clean_table(raw_sales(product_id="P999"), "sales", engine), engine, "replace",
                    write_files=False)
    assert repo.table_counts(engine)["sales"] == 1


def test_money_format():
    assert money(12_345_678) == "₹1.23 Cr" and money(250_000) == "₹2.50 L" and money(-900) == "-₹900"
    assert money(float("nan")) == "–"
