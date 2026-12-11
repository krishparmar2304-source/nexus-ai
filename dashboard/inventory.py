"""Page 4: Inventory intelligence."""
from __future__ import annotations

import streamlit as st

from config.settings import money, settings
from config.sources import active
from dashboard import common, datasets
from src.eda import charts

ICONS = {"Out of stock": "🔴", "Stockout risk": "🔴", "Reorder": "🟠", "Overstock": "🔵",
         "Healthy": "🟢", "No forecast": "⚪", "No stock record": "⚪"}
NUMBER = st.column_config.NumberColumn


def render() -> None:
    d = common.require()
    common.header("Inventory intelligence", d)
    source = active()
    if not source.has_stock:
        datasets.absent("stock levels")
        return
    if not source.has_cost:
        st.warning("This dataset is synthetic, and each day's stock is unrelated to the day before. "
                   "Use this page to see the method, not to judge a real business.")
        common.lead_time_input(st)
        st.caption("**Given by the dataset:** start-of-day stock and units sold. **Derived:** closing "
                   "stock, forecast demand, safety stock, reorder point, reorder quantity and risk. "
                   "**Assumed:** lead time and a minimum order of 1 unit.")

    a, b, c = st.columns([1.6, 1.6, 1.4])
    categories = a.multiselect("Category", d.categories, placeholder="All categories", key="inv_cat")
    statuses = b.multiselect("Status", list(ICONS), placeholder="All statuses", key="inv_status")
    level = c.select_slider("Service level", [.80, .85, .90, .95, .98, .99],
                            value=min([.80, .85, .90, .95, .98, .99],
                                      key=lambda v: abs(v - settings.service_level)),
                            format_func=lambda v: f"{v:.0%}", key="inv_level",
                            help="The chance of not running out while waiting for new stock. "
                                 "Higher means more safety stock.")
    inv, _, _ = common.plans(service_level=level)
    if categories:
        inv = inv[inv["category"].isin(categories)]
    if statuses:
        inv = inv[inv["status"].isin(statuses)]
    if inv.empty:
        st.info("No products match these filters.")
        return

    risky = inv["status"].isin(["Out of stock", "Stockout risk"])
    value = inv["inventory_value"].sum()
    year_cost = (inv["turnover"] * inv["inventory_value"]).sum()
    cards = [
        ("Inventory value", money(value)),
        ("At risk of stockout", f"{int(risky.sum())}"),
        ("Products to reorder", f"{int((inv['reorder_quantity'] > 0).sum())}", None,
         f"Total value {money(inv['order_value'].sum())}"),
        ("Overstocked products", f"{int((inv['status'] == 'Overstock').sum())}", None,
         f"{money(inv['excess_value'].sum())} tied up in excess stock"),
        ("Inventory turnover", f"{year_cost / value:.1f}x" if value else "–", None,
         "Cost of goods sold in the last 12 months divided by today's stock value."),
    ]
    if not source.has_cost:  # money figures need a cost per product
        cards = [card[:2] for card in cards[1:4]]
    common.metric_row(cards)

    common.chart("Days of stock left", charts.stock_chart(inv, common.is_dark()),
                 inv[["product_name", "status", "available_stock", "reorder_point", "days_left"]].round(0),
                 "stock_days", "Below the black mark (white in dark mode) it is time to reorder.")

    st.subheader("Recommended replenishment")
    order = inv[inv["reorder_quantity"] > 0].sort_values("days_left")
    if order.empty:
        st.success("No product needs replenishing now.")
    else:
        out = order[["product_name", "status", "available_stock", "days_left", "lead_time",
                     "stockout_probability", "reorder_quantity", "order_value", "replenish_by",
                     "supplier_name"]].copy()
        out["status"] = out["status"].map(lambda s: f"{ICONS[s]} {s}")
        out["supplier_name"] = out["supplier_name"].where(out["replenish_by"] == "Purchase", "Own factory")
        out["stockout_probability"] *= 100
        if not source.has_cost:
            out = out.drop(columns=["order_value", "replenish_by", "supplier_name"])
        st.dataframe(out, hide_index=True, width="stretch", column_config={
            "product_name": "Product", "status": "Status",
            "available_stock": NUMBER("Available", format="localized"),
            "days_left": NUMBER("Days left", format="%.0f"), "lead_time": "Lead time (days)",
            "stockout_probability": NUMBER("Stockout chance", format="%.0f%%"),
            "reorder_quantity": NUMBER("Reorder quantity", format="localized"),
            "order_value": NUMBER(f"Value ({settings.currency_symbol})", format="localized"),
            "replenish_by": "How", "supplier_name": "Source"})
        common.download(out, "replenishment")

    st.subheader("All stock")
    out = inv[["product_name", "category", "status", "current_stock", "reserved_stock",
               "available_stock", "demand_30d", "safety_stock", "reorder_point", "days_left",
               "turnover", "excess_units", "inventory_value"]].copy()
    out["status"] = out["status"].map(lambda s: f"{ICONS[s]} {s}")
    if not source.has_cost:
        out = out.drop(columns=["turnover", "inventory_value", "reserved_stock", "category"])
    whole = {c: NUMBER(label, format="localized", step=1) for c, label in {
        "current_stock": "Current", "reserved_stock": "Reserved", "available_stock": "Available",
        "demand_30d": "30-day demand", "safety_stock": "Safety stock",
        "reorder_point": "Reorder point", "days_left": "Days left", "excess_units": "Excess units",
        "inventory_value": f"Value ({settings.currency_symbol})"}.items()}
    out[["demand_30d", "safety_stock", "reorder_point", "days_left", "excess_units"]] = out[
        ["demand_30d", "safety_stock", "reorder_point", "days_left", "excess_units"]].round(0)
    st.dataframe(out, hide_index=True, width="stretch", column_config={
        "product_name": "Product", "category": "Category", "status": "Status",
        "turnover": NUMBER("Turnover", format="%.1fx"), **whole})
    common.download(out, "inventory")

    with st.expander("How these numbers are calculated"):
        st.markdown(f"""
- **Expected demand** comes from the machine-learning forecast. Everything below is a fixed formula.
- **Safety stock** = z × daily forecast error × √lead time, where z matches the {level:.0%} service level.
- **Reorder point** = expected demand during the lead time + safety stock.
- **Reorder quantity** = demand over (lead time + {settings.order_cover_days} days) + safety stock − available
  stock, raised to the supplier's minimum order (bought products) or to full batches (made products).
- **Overstock** means more than {settings.overstock_days} days of stock, or twice the lead time if that is longer.
- Orders already on their way are not in the data, so subtract them before ordering.
""")
