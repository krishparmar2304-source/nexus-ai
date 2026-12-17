"""Inventory, production and recommendations."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.inventory.optimizer import (
    classify, days_of_stock, plan_inventory, reorder_quantity, safety_stock, stockout_probability,
)
from src.production.planner import plan_production, recommended_production, required_production
from src.recommendations.engine import COLUMNS, SEVERITIES, generate
from tests.conftest import make_forecasts, make_inventory, make_production, make_sales

PRICES = pd.Series({"P001": 100.0, "P002": 200.0, "P003": 50.0})


def inventory_plan(products, suppliers, stock, daily, sales=None):
    sales = make_sales(60) if sales is None else sales
    return plan_inventory(products, make_inventory(stock), suppliers, make_forecasts(daily),
                          sales, .95).set_index("product_id")


# ------------------------------------------------------------------ inventory
def test_safety_stock_by_hand():
    assert safety_stock(10, 4, .95) == pytest.approx(1.645 * 10 * 2, abs=.01)
    assert safety_stock(10, 0, .95) == 0


@pytest.mark.parametrize("available,target,minimum,batch,expected", [
    (100, 50, 1, 1, 0),        # enough stock
    (0, 50, 1, 1, 50),         # plain
    (40, 50, 500, 1, 500),     # minimum order
    (0, 51, 1, 25, 75),        # full batches
    (-20, 50, 1, 1, 70),       # a backlog adds to the order
])
def test_reorder_quantity(available, target, minimum, batch, expected):
    assert reorder_quantity(available, target, minimum, batch) == expected


@pytest.mark.parametrize("available,expected", [(50, 5), (55, 5.5), (0, 0), (-10, 0), (1800, 180)])
def test_days_of_stock(available, expected):
    assert days_of_stock(available, np.full(90, 10.0)) == pytest.approx(expected)


def test_no_demand_means_stock_lasts():
    assert days_of_stock(50, np.zeros(90)) == 999


def test_stockout_probability_is_half_when_stock_equals_demand():
    assert stockout_probability(100, 100, 10, 4) == pytest.approx(.5)
    assert stockout_probability(50, 100, 0, 4) == 1


@pytest.mark.parametrize("available,days,lead,rop,expected", [
    (0, 0, 10, 50, "Out of stock"), (-5, 0, 10, 50, "Out of stock"),
    (40, 5, 10, 50, "Stockout risk"), (45, 12, 10, 50, "Reorder"),
    (500, 40, 10, 50, "Healthy"), (5000, 120, 10, 50, "Overstock"),
])
def test_classify(available, days, lead, rop, expected):
    assert classify(available, days, lead, rop) == expected


def test_lead_time_comes_from_the_supplier_for_bought_products(products, suppliers):
    plan = inventory_plan(products, suppliers, {"P001": 500, "P003": 500}, {"P001": 10, "P003": 10})
    assert plan.at["P003", "lead_time"] == 20 and plan.at["P003", "lead_time_source"] == "supplier"
    assert plan.at["P001", "lead_time"] == 10 and plan.at["P001", "lead_time_source"] == "product"


def test_reorder_point_formula(products, suppliers):
    plan = inventory_plan(products, suppliers, {"P001": 500}, {"P001": 10})
    r = plan.loc["P001"]
    assert r["lead_time_demand"] == pytest.approx(100)
    assert r["reorder_point"] == pytest.approx(r["lead_time_demand"] + r["safety_stock"])


def test_order_respects_the_minimum_order_quantity(products, suppliers):
    plan = inventory_plan(products, suppliers, {"P003": 20}, {"P003": 2})
    assert plan.at["P003", "reorder_quantity"] == 500


def test_healthy_products_are_not_reordered(products, suppliers):
    plan = inventory_plan(products, suppliers, {"P001": 500}, {"P001": 10})
    assert plan.at["P001", "status"] == "Healthy" and plan.at["P001", "reorder_quantity"] == 0


def test_warehouses_are_added_together(products, suppliers):
    inv = pd.concat([make_inventory({"P001": 100}), make_inventory({"P001": 150})])
    plan = plan_inventory(products, inv, suppliers, make_forecasts({"P001": 10}), make_sales(60))
    assert plan.set_index("product_id").at["P001", "available_stock"] == 250


def test_products_without_forecast_or_stock_are_still_listed(products, suppliers):
    plan = inventory_plan(products, suppliers, {"P001": 100, "P002": 10}, {"P001": 10})
    assert plan.at["P002", "status"] == "No forecast"
    assert plan.at["P003", "status"] == "No stock record"
    assert plan.at["P002", "reorder_quantity"] == 0


def test_works_without_suppliers_or_sales(products, suppliers):
    plan = plan_inventory(products, make_inventory({"P003": 1}), suppliers.iloc[0:0],
                          make_forecasts({"P003": 5}), make_sales(5).iloc[0:0])
    assert plan.set_index("product_id").at["P003", "reorder_quantity"] > 0


# ----------------------------------------------------------------- production
def test_required_production_formula():
    assert required_production(100, 30, 50) == 80
    assert required_production(100, 30, 500) == 0
    assert required_production(100, 30, -20) == 150


@pytest.mark.parametrize("required,capacity,batch,expected", [
    (81, 1000, 25, 100), (81, 90, 25, 75), (0, 100, 25, 0), (81, None, 25, 100), (10, 0, 5, 0),
])
def test_recommended_production(required, capacity, batch, expected):
    assert recommended_production(required, capacity, batch) == expected


def production_plan(products, suppliers, stock, daily, production, horizon=30):
    inv = inventory_plan(products, suppliers, stock, daily).reset_index()
    return inv, plan_production(products, inv, production, make_forecasts(daily), horizon)


def test_capacity_limit_creates_unmet_demand(products, suppliers):
    _, plan = production_plan(products, suppliers, {"P001": 0}, {"P001": 50},
                              make_production("P001", capacity=100))
    r = plan.iloc[0]
    assert r["recommended"] <= r["capacity"] < r["required"]
    assert r["unmet_demand"] == pytest.approx(r["demand"] - r["recommended"])
    assert r["priority"] == "Urgent"


def test_bought_products_are_not_planned(products, suppliers):
    _, plan = production_plan(products, suppliers, {"P003": 0}, {"P003": 50}, make_production("P001"))
    assert plan.empty


def test_plenty_of_stock_means_hold(products, suppliers):
    _, plan = production_plan(products, suppliers, {"P001": 5000}, {"P001": 10}, make_production("P001"))
    assert plan.iloc[0]["priority"] == "Hold" and plan.iloc[0]["recommended"] == 0


def test_unknown_capacity_is_not_treated_as_zero(products, suppliers):
    _, plan = production_plan(products, suppliers, {"P001": 0}, {"P001": 10},
                              make_production("P001").iloc[0:0])
    assert np.isnan(plan.iloc[0]["capacity"]) and plan.iloc[0]["recommended"] > 0


# ------------------------------------------------------------ recommendations
def recommend(products, suppliers, stock, daily, production=None, sales=None):
    production = make_production("P001") if production is None else production
    inv, plan = production_plan(products, suppliers, stock, daily, production)
    sales = make_sales(500) if sales is None else sales
    return generate(sales, products, make_forecasts(daily), inv, plan, PRICES)


def kinds(recs, product):
    return set(recs.loc[recs["product_id"] == product, "type"])


def test_stockout_is_critical(products, suppliers):
    recs = recommend(products, suppliers, {"P003": 10}, {"P003": 30})
    r = recs[recs["type"] == "Stockout risk"].iloc[0]
    assert r["severity"] == "Critical" and r["product_id"] == "P003"
    assert r["metrics"]["Available stock"] == "10"


def test_every_recommendation_is_complete(products, suppliers):
    recs = recommend(products, suppliers, {"P001": 10, "P002": 90000, "P003": 10},
                     {"P001": 60, "P002": 10, "P003": 30})
    assert len(recs) and list(recs.columns) == COLUMNS
    for r in recs.itertuples():
        assert all([r.product_name, r.problem, r.action, r.reason, r.metrics])
        assert r.severity in SEVERITIES
        assert r.basis in {"ML forecast", "Business rule", "ML forecast + rule"}
    ranks = [SEVERITIES.index(s) for s in recs["severity"]]
    assert ranks == sorted(ranks)


def test_rising_and_falling_demand(products, suppliers):
    recs = recommend(products, suppliers, {"P001": 5000, "P002": 5000}, {"P001": 60, "P002": 3})
    assert "Demand rising" in kinds(recs, "P001") and "Demand falling" in kinds(recs, "P002")


def _dipped_sales():
    """P001 sells about 24 a day, but almost nothing in the last 30 days (a likely stockout)."""
    sales = make_sales(500)
    end = sales["date"].max()
    recent = (sales["product_id"] == "P001") & (sales["date"] > end - pd.Timedelta(days=30))
    sales.loc[recent, "quantity_sold"] = 4
    return sales[~recent | (sales["date"].dt.day % 3 == 0)].reset_index(drop=True)


def test_recovery_after_a_dip_is_not_rising_demand(products, suppliers):
    sales = _dipped_sales()
    normal = sales[sales["product_id"] == "P001"]["quantity_sold"].iloc[-150:-30].mean()
    recs = recommend(products, suppliers, {"P001": 5000}, {"P001": normal}, sales=sales)
    assert "Demand rising" not in kinds(recs, "P001")
    dip = recs[(recs["product_id"] == "P001") & (recs["type"] == "Sales dip")].iloc[0]
    assert dip["severity"] == "Medium" and "out of stock" in dip["action"]
    assert "more days than usual" in dip["problem"]


def test_rise_beyond_the_normal_level_still_counts(products, suppliers):
    sales = _dipped_sales()
    recs = recommend(products, suppliers, {"P001": 5000}, {"P001": 60}, sales=sales)
    assert {"Sales dip", "Demand rising"} <= kinds(recs, "P001")
    rise = recs[(recs["product_id"] == "P001") & (recs["type"] == "Demand rising")].iloc[0]
    assert int(rise["metrics"]["Change"].strip("+%")) < 200  # measured from the normal level


def test_capacity_shortfall_and_overstock(products, suppliers):
    recs = recommend(products, suppliers, {"P001": 0, "P002": 90000}, {"P001": 60, "P002": 10})
    assert "Capacity shortfall" in kinds(recs, "P001") and "Overstock" in kinds(recs, "P002")


def test_low_margin(products, suppliers):
    recs = recommend(products, suppliers, {"P003": 2000}, {"P003": 30})
    assert "Low margin" in kinds(recs, "P003")          # price 50, cost 45
    assert "Low margin" not in kinds(recs, "P001")


def test_decline_needs_to_be_worse_than_last_year(products, suppliers):
    s = make_sales(730, start="2024-01-01", ids=("P001", "P002"))
    falling = (s["product_id"] == "P001") & (s["date"] >= "2025-10-01")
    factor = s["date"].dt.month.map({10: .7, 11: .5, 12: .3})
    s.loc[falling, "quantity_sold"] = (s.loc[falling, "quantity_sold"] * factor[falling]).round() + 1
    recs = recommend(products, suppliers, {"P001": 500, "P002": 500}, {"P001": 6, "P002": 14}, sales=s)
    assert "Declining sales" in kinds(recs, "P001") and "Declining sales" not in kinds(recs, "P002")


def test_new_product_gets_a_warning(products, suppliers):
    s = make_sales(400)
    s = s[~((s["product_id"] == "P003") & (s["date"] < s["date"].max() - pd.Timedelta(days=20)))]
    recs = recommend(products, suppliers, {"P003": 500}, {"P003": 30}, sales=s)
    assert "Limited history" in kinds(recs, "P003")


def test_no_data_gives_no_recommendations(products, suppliers):
    empty = make_sales(5).iloc[0:0]
    inv = inventory_plan(products, suppliers, {"P001": 500}, {"P001": 10}).reset_index()
    out = generate(empty, products, make_forecasts({"P001": 10}).iloc[0:0], inv.iloc[0:0],
                   pd.DataFrame(), PRICES)
    assert out.empty
