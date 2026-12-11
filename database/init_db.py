"""Create the tables and load the sample data.

    python -m database.init_db            create tables; load sample data if the database is empty
    python -m database.init_db --reset    delete everything and reload the sample data
"""
from __future__ import annotations

import argparse

from sqlalchemy import Engine

from config.settings import SAMPLE_DIR
from database import repository as repo
from database.connection import get_engine
from database.models import Base
from src.ingestion.sample_data import write_sample_files
from src.preprocessing.pipeline import load_folder


def initialise(engine: Engine, reset: bool = False, seed: bool = True) -> bool:
    """Prepare the database. Returns True when sample data was loaded."""
    if reset:
        Base.metadata.drop_all(engine)
    repo.create_tables(engine)
    if not seed or repo.table_counts(engine)["products"]:
        return False
    if not (SAMPLE_DIR / "sales.csv").exists():
        write_sample_files(SAMPLE_DIR)
    load_folder(SAMPLE_DIR, engine)
    repo.log_event(engine, "INFO", "database", "Sample data loaded.")
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reset", action="store_true", help="delete all data first")
    args = parser.parse_args()
    engine = get_engine()
    loaded = initialise(engine, reset=args.reset)
    print("Sample data loaded." if loaded else "Database already has data; nothing changed.")
    for name, count in repo.table_counts(engine).items():
        print(f"  {name:<12}{count:>8,} rows")


if __name__ == "__main__":
    main()
