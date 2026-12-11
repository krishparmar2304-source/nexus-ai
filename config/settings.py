"""Central configuration.

Every tunable value lives here. Values can be overridden with environment
variables or a local ``.env`` file (see ``.env.example``).
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

from config.sources import active

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

DATA_DIR = ROOT / "data"
SAMPLE_DIR = DATA_DIR / "sample"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = ROOT / "models"


def _database_url() -> str:
    """Use DATABASE_URL when it is set (PostgreSQL), otherwise local SQLite."""
    url = os.getenv("DATABASE_URL", "").strip()
    if not url:
        return f"sqlite:///{(DATA_DIR / 'nexus.db').as_posix()}"
    # Hosting providers hand out postgres:// URLs; SQLAlchemy needs the driver name.
    for prefix in ("postgres://", "postgresql://"):
        if url.startswith(prefix):
            return "postgresql+psycopg://" + url[len(prefix):]
    return url


def _flag(name: str, default: str) -> bool:
    return os.getenv(name, default).strip().lower() in {"1", "true", "yes"}


@dataclass(frozen=True)
class Settings:
    database_url: str = field(default_factory=_database_url)
    auto_seed: bool = _flag("NEXUS_AUTO_SEED", "true")

    # Presentation
    base_currency_code: str = os.getenv("NEXUS_CURRENCY_CODE", "INR")
    base_currency_symbol: str = os.getenv("NEXUS_CURRENCY_SYMBOL", "₹")

    # Forecasting
    max_horizon: int = 90
    min_history_days: int = 90      # below this a product gets a moving average only
    min_any_forecast_days: int = 14  # below this a product gets no forecast at all
    interval_coverage: float = 0.80
    random_seed: int = 42

    # Inventory policy
    service_level: float = float(os.getenv("NEXUS_SERVICE_LEVEL", "0.95"))
    order_cover_days: int = 30      # an order covers this many days after it arrives
    overstock_days: int = 90        # more cover than this is excess stock
    default_lead_time: int = 14

    # Production policy
    ending_cover_days: int = 14     # target stock at the end of the plan
    default_batch_size: int = 10

    # Recommendation thresholds
    demand_change_pct: float = 15.0
    low_margin_pct: float = 20.0

    # These depend on the active data source.
    @property
    def currency_code(self) -> str:
        code = active().currency_code
        return self.base_currency_code if code is None else code

    @property
    def currency_symbol(self) -> str:
        symbol = active().currency_symbol
        return self.base_currency_symbol if symbol is None else symbol

    @property
    def horizons(self) -> tuple[int, ...]:
        return active().horizons

    @property
    def main_horizon(self) -> int:
        """The middle horizon: 30 days for the demo data, 28 for the imported datasets."""
        return active().horizons[1]


settings = Settings()


def money(value: float, decimals: int = 2) -> str:
    """Format money. INR uses lakh (L) and crore (Cr); others use K / M."""
    if value is None or value != value:  # NaN check
        return "–"
    sign, v, s = ("-" if value < 0 else ""), abs(float(value)), settings.currency_symbol
    units = (
        [(1e7, "Cr"), (1e5, "L")] if settings.currency_code == "INR" else [(1e6, "M"), (1e3, "K")]
    )
    for size, suffix in units:
        if v >= size:
            return f"{sign}{s}{v / size:,.{decimals}f} {suffix}"
    return f"{sign}{s}{v:,.0f}"
