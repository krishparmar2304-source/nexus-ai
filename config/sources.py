"""The datasets NEXUS AI can show, and which one is active.

The active source is stored per thread of execution, so two people using the dashboard
at once can look at different datasets. The default is the synthetic demo data.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass


@dataclass(frozen=True)
class Source:
    key: str
    label: str
    kind: str                       # how real the data is, in a few words
    description: str
    url: str = ""
    licence: str = ""
    currency_code: str | None = None    # None = use the NEXUS_CURRENCY_* settings
    currency_symbol: str | None = None
    horizons: tuple[int, int, int] = (7, 28, 90)
    country: str | None = None      # public holidays used by the models
    festival: str = ""              # the yearly event the models count down to
    group: str = "Region"           # what the sales "region" column holds
    has_cost: bool = False          # a cost per product
    has_profit: bool = False        # profit can be shown
    has_stock: bool = False
    has_production: bool = False
    has_channel: bool = False
    has_orders: bool = False        # one row per transaction (not per day)
    model_end: str | None = None    # later sales are stored but not shown or modelled
    files: tuple[str, ...] = ()
    kaggle: str = ""                # "owner/name", or the competition name
    competition: bool = False
    limitations: tuple[str, ...] = ()

    @property
    def synthetic(self) -> bool:
        return self.key == "synthetic"


_ALL = (
    Source(
        key="synthetic", label="Synthetic Demo Data", kind="Synthetic",
        description="A fictional Indian home-appliance company, created for this project.",
        licence="Part of this project", horizons=(7, 30, 90), country="IN", festival="Diwali",
        has_cost=True, has_profit=True, has_stock=True, has_production=True, has_channel=True,
        has_orders=True,
        limitations=("All figures are simulated and describe no real company.",)),
    Source(
        key="m5", label="M5 Walmart Dataset", kind="Real data",
        description="Daily unit sales at 10 Walmart stores in the United States.",
        url="https://www.kaggle.com/competitions/m5-forecasting-accuracy",
        licence="Kaggle competition rules: non-commercial use only, no redistribution",
        currency_code="USD", currency_symbol="$", country="US", festival="Christmas",
        group="Store",
        files=("sales_train_evaluation.csv", "calendar.csv", "sell_prices.csv"),
        kaggle="m5-forecasting-accuracy", competition=True,
        limitations=(
            "Product pages cover a sample of products; store and category forecasts use all of them.",
            "Products are anonymous codes.",
            "Revenue is worked out as units x weekly price.",
            "There is no cost, stock, supplier or production data, so none is shown.")),
    Source(
        key="retail", label="Retail Inventory Dataset", kind="Synthetic",
        description="Simulated daily sales and stock for 20 products in 5 stores.",
        url="https://www.kaggle.com/datasets/anirudhchauhan/retail-store-inventory-forecasting-dataset",
        licence="CC0 public domain",
        currency_code="", currency_symbol="", group="Store", has_stock=True,
        files=("retail_store_inventory.csv",),
        kaggle="anirudhchauhan/retail-store-inventory-forecasting-dataset",
        limitations=(
            "The author describes this dataset as synthetic. It is not real-world data.",
            "Sales follow no trend, season or weekly pattern, so no model can predict them well.",
            "Each day's stock is unrelated to the day before, so stock advice only shows the method.",
            "A product's category changes from row to row, so products are not grouped by category.",
            "There is no cost, lead time or production data. Lead times are assumptions.")),
    Source(
        key="dataco", label="DataCo Supply Chain Dataset", kind="Real or simulated: not stated",
        description="Orders and deliveries of a sports, clothing and electronics seller.",
        url="https://www.kaggle.com/datasets/shashwatwork/dataco-smart-supply-chain-for-big-data-analysis",
        licence="CC0 on Kaggle; CC BY 4.0 at the original source. Credit: Constante, Silva and "
                "Pereira, doi.org/10.17632/8gx2fvg2k6.5",
        currency_code="USD", currency_symbol="$", has_profit=True, has_orders=True,
        model_end="2017-09-30",
        files=("DataCoSupplyChainDataset.csv",),
        kaggle="shashwatwork/dataco-smart-supply-chain-for-big-data-analysis",
        limitations=(
            "Every regular product stops selling in early October 2017 and is replaced by items sold "
            "for only a few weeks. Pages and models therefore stop at 30 September 2017.",
            "Forecasts cover only products sold throughout, so they leave out discontinued ones.",
            "Cancelled and suspected-fraud orders are stored but not counted as demand.",
            "The currency is not stated; US dollars are assumed.",
            "Delivery times are to customers. They are not supplier lead times.",
            "There is no stock, supplier or production data, so none is shown.")),
)
SOURCES: dict[str, Source] = {s.key: s for s in _ALL}

_active: ContextVar[str] = ContextVar("nexus_source", default="synthetic")


def active() -> Source:
    return SOURCES[_active.get()]


def activate(key: str) -> Source:
    """Make a source active from here on (the dashboard calls this at the start of every run)."""
    if key not in SOURCES:
        raise KeyError(f"Unknown data source: {key}")
    _active.set(key)
    return SOURCES[key]


@contextmanager
def use(key: str):
    """Make a source active inside a ``with`` block."""
    previous = _active.get()
    activate(key)
    try:
        yield SOURCES[key]
    finally:
        _active.set(previous)
