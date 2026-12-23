"""Page 5: Production planning."""
from __future__ import annotations

import streamlit as st

from config.settings import money, settings
from config.sources import active
from dashboard import common, datasets
from src.eda import analysis, charts
from src.production.simulation import Assumptions

ICONS = {"Urgent": "🔴", "High": "🟠", "Normal": "🟢", "Hold": "⚪"}
NUMBER = st.column_config.NumberColumn


def render() -> None:
    d = common.require()
    common.header("Production planning", d)
    datasets.product_rule()
    source = active()
    simulated = not source.has_production
    if simulated:
        assumed = _assumptions(source)

    a, b = st.columns(2)
    horizon = a.segmented_control("Plan for the next (days)", list(settings.horizons),
                                  default=settings.main_horizon, key="prod_horizon") or settings.main_horizon
    categories = b.multiselect("Category", d.categories, placeholder="All categories", key="prod_cat")
    plan = common.simulation(assumed, horizon) if simulated else common.plans(horizon=horizon)[1]
    if categories:
        plan = plan[plan["category"].isin(categories)]
    if plan.empty:
        st.info("No manufactured products match. Products marked 'buy' are on the Inventory page.")
        return

    st.caption("All quantities are in units.")
    common.metric_row([
        ("Expected demand", f"{plan['demand'].sum():,.0f}"),
        ("Required production", f"{plan['required'].sum():,.0f}"),
        ("Capacity", f"{plan['capacity'].sum():,.0f}", None,
         "Assumed, as set above." if simulated else
         "Average capacity of the last 8 weeks, scaled to this period."),
        ("Recommended", f"{plan['recommended'].sum():,.0f}", None,
         "Simulated." if simulated else f"Production cost {money(plan['production_cost'].sum())}"),
        ("Production gap", f"{plan['capacity_gap'].sum():,.0f}", None,
         "Required units that capacity or batch sizes do not allow."),
    ])

    short = plan[plan["unmet_demand"] >= 1]
    if simulated and len(short):
        st.warning(f"With these assumptions, capacity is too low for {len(short)} of {len(plan)} products.")
    for r in short.iloc[0:0 if simulated else None].itertuples():
        st.error(f"**{r.product_name}**: capacity is {r.capacity:,.0f} units but {r.required:,.0f} are "
                 f"required. About {r.unmet_demand:,.0f} units of demand cannot be met.",
                 icon=":material/error:")

    dark = common.is_dark()
    needed = plan[plan["required"] > 0]
    active_rows = needed.head(20)
    if len(needed):
        common.chart("Required production and capacity", charts.grouped_bars(
            active_rows, "product_name",
            {"required": "Required", "capacity": "Capacity", "recommended": "Recommended"}, dark),
            needed[["product_name", "required", "capacity", "recommended"]].round(0), "production_chart",
            "" if len(needed) <= 20 else "The 20 most urgent products")

    st.subheader("Production priority list")
    out = plan[["priority", "product_name", "demand", "available_stock", "ending_stock_target",
                "required", "capacity", "recommended", "run_rate", "capacity_gap", "utilisation",
                "days_left", "batch_size"]].copy()
    if simulated:
        out = out.drop(columns="run_rate")
        numbers_hidden = {"run_rate"}
    else:
        numbers_hidden = set()
    out.insert(0, "rank", range(1, len(out) + 1))
    out["priority"] = out["priority"].map(lambda p: f"{ICONS[p]} {p}")
    out["utilisation"] = (out["utilisation"] * 100).round(0)
    numbers = {"demand": "Expected demand", "available_stock": "Available stock",
               "ending_stock_target": "Target ending stock", "required": "Required",
               "capacity": "Capacity", "recommended": "Recommended", "run_rate": "Recent pace",
               "capacity_gap": "Gap", "days_left": "Days of stock"}
    numbers = {c: label for c, label in numbers.items() if c not in numbers_hidden}
    out[list(numbers)] = out[list(numbers)].round(0)
    st.dataframe(out, hide_index=True, width="stretch", column_config={
        "rank": "#", "priority": "Priority", "product_name": "Product", "batch_size": "Batch",
        "utilisation": st.column_config.ProgressColumn("Capacity used", format="%d%%", min_value=0,
                                                       max_value=100),
        **{c: NUMBER(label, format="localized") for c, label in numbers.items()}})
    common.download(out, "production_plan")

    if len(d.production):
        months = analysis.production_vs_sales(d.sales, d.production).tail(18)
        common.chart("Units produced and sold", charts.lines(
            months, "month", {"Produced": "Produced", "Sold": "Sold"}, dark), months,
            "production_sales", "Manufactured products, by month. The final month may be incomplete.")

    with st.expander("How these numbers are calculated"):
        st.markdown(f"""
- **Required production** = forecast demand + target ending stock − available stock.
- **Target ending stock** = safety stock + {settings.ending_cover_days} days of the demand that follows.
- **Recommended** = required, rounded up to full batches, but never above capacity.
- **Priority**: *Urgent* means demand cannot be met or stock runs out within the lead time; *High* means
  production must go faster than the last 8 weeks; *Hold* means no production is needed.
""" + ("- Every product is treated as if it were made in-house.\n" if simulated else
         "- Only products marked `make` appear here.\n"))


def _assumptions(source) -> Assumptions:
    """Let the user set everything the dataset does not contain."""
    st.warning(f"**Simulation.** {source.label} has no production records. Except for forecast demand"
               f"{' and stock' if source.has_stock else ''}, every figure follows from these assumptions.",
               icon=":material/science:")
    defaults = Assumptions()
    for key, value in (("sim_capacity", defaults.capacity_pct), ("sim_batch", defaults.batch_size),
                       ("sim_opening", defaults.opening_days)):
        st.session_state.setdefault(key, value)
    a, b, c, e = st.columns(4)
    capacity = a.number_input("Capacity (% of recent sales)", 10, 500, step=10, key="sim_capacity",
                              persist_state="session",
                              help="Daily capacity compared with average daily sales in the last 90 days.")
    batch = b.number_input("Batch size (units)", 1, 10_000, key="sim_batch", persist_state="session")
    lead = common.lead_time_input(c)
    opening = defaults.opening_days
    if not source.has_stock:
        opening = e.number_input("Opening stock (days)", 0, 365, key="sim_opening",
                                 persist_state="session",
                                 help="Assumed stock, in days of average forecast demand.")
    return Assumptions(int(capacity), int(batch), int(lead), int(opening))

