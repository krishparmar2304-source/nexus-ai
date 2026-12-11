"""What every dataset pipeline returns, and the checks they share."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from src.datasets.files import DatasetError

ASSUMED_LEAD_DAYS = 7  # shown as an assumption and adjustable in the dashboard


@dataclass
class Bundle:
    tables: dict[str, pd.DataFrame]     # database table -> rows
    rows_read: int
    log: list[dict] = field(default_factory=list)

    def note(self, column: str, rows, action: str, decision: str) -> None:
        if int(rows):
            self.log.append({"column": column, "rows": int(rows), "action": action,
                             "decision": decision})


def read_csv(path: Path, required: list[str], **kwargs) -> pd.DataFrame:
    """Read only the required columns, with a clear message when the file is wrong."""
    try:
        header = pd.read_csv(path, nrows=0, encoding=kwargs.get("encoding"))
        missing = [c for c in required if c not in header.columns]
        if missing:
            raise DatasetError(f"{path.name} lacks the column(s): {', '.join(missing)}.")
        df = pd.read_csv(path, usecols=required, **kwargs)
    except DatasetError:
        raise
    except Exception as exc:
        raise DatasetError(f"{path.name} is not a readable CSV file.") from exc
    if df.empty:
        raise DatasetError(f"{path.name} has no data rows.")
    return df


def dates(text: pd.Series, fmt: str) -> pd.Series:
    """Parse dates in exactly one format, so day and month can never be swapped."""
    return pd.to_datetime(text, format=fmt, errors="coerce").dt.normalize()


def numbers(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    return df.assign(**{c: pd.to_numeric(df[c], errors="coerce") for c in columns})


def product_rows(ids, names, categories, prices) -> pd.DataFrame:
    """Products of a dataset without costs. Nothing is invented: cost stays empty."""
    return pd.DataFrame({
        "product_id": ids, "product_name": names, "category": categories, "unit_price": prices,
        "unit_cost": None, "production_cost": None, "reorder_level": 0,
        "lead_time_days": ASSUMED_LEAD_DAYS, "sourcing": "buy", "min_batch_size": 1})


def require_rows(df: pd.DataFrame, name: str) -> None:
    if df.empty:
        raise DatasetError(f"No usable rows are left in {name} after cleaning.")
