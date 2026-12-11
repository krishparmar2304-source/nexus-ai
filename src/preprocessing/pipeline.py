"""The data pipeline: validate -> clean -> save to SQL -> write the quality report."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pandas as pd
from sqlalchemy import Engine

from config.settings import PROCESSED_DIR
from database import repository as repo
from src.ingestion.loader import read_file
from src.preprocessing import cleaning
from src.preprocessing.cleaning import CleaningResult
from src.preprocessing.validation import validate

# Products must come first: every other table refers to them.
LOAD_ORDER = ["products", "suppliers", "inventory", "sales", "production"]


class ValidationError(ValueError):
    """The file cannot be imported (for example, a required column is missing)."""


def clean_table(raw: pd.DataFrame, table: str, engine: Engine) -> CleaningResult:
    """Validate and clean a raw table. Raises ValidationError when it cannot be used."""
    errors = [i.message for i in validate(raw, table) if i.level == "error"]
    if errors:
        raise ValidationError(" ".join(errors))
    if table == "products":
        return cleaning.clean_products(raw)
    products = repo.load_products(engine)
    if products.empty:
        raise ValidationError("Load the product list first; the other files refer to it.")
    return getattr(cleaning, f"clean_{table}")(raw, products)


def save_result(result: CleaningResult, engine: Engine, mode: str = "append",
                source: str = "upload", write_files: bool = True) -> dict:
    """Save cleaned rows to SQL, log every decision, and keep the rejected rows."""
    if result.clean.empty:
        raise ValidationError("No valid rows are left after cleaning, so nothing was saved.")
    summary = repo.save_table(engine, result.table, result.clean, mode)
    actions = [{"column": "(all)", "rows": result.rows_in, "action": "info",
                "decision": f"{result.rows_in} rows read, {len(result.clean)} clean, "
                            f"{len(result.rejected)} rejected; mode: {mode}."}, *result.actions]
    repo.log_quality(engine, result.table, source, actions)
    if write_files:
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        result.clean.to_csv(PROCESSED_DIR / f"{result.table}_clean.csv", index=False)
        result.report.to_csv(PROCESSED_DIR / f"{result.table}_quality_{stamp}.csv", index=False)
        if len(result.rejected):
            result.rejected.to_csv(PROCESSED_DIR / f"{result.table}_rejected_{stamp}.csv",
                                   index=False)
    return summary


def load_folder(folder: Path, engine: Engine, write_files: bool = True) -> dict[str, CleaningResult]:
    """Replace the database contents with the CSV files in a folder."""
    results = {}
    for table in LOAD_ORDER:
        path = folder / f"{table}.csv"
        if not path.exists():
            continue
        result = clean_table(read_file(path), table, engine)
        save_result(result, engine, "replace", source=path.name, write_files=write_files)
        results[table] = result
    return results
