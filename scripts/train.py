"""Train all models and store the forecasts.

    python -m scripts.train                     full training, Prophet included
    python -m scripts.train --no-prophet        faster
    python -m scripts.train --as-of 2026-09-30  pretend it is a past date
"""
from __future__ import annotations

import argparse

import pandas as pd

from database.connection import get_engine
from database.init_db import initialise
from src.forecasting.trainer import train_and_save


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-prophet", action="store_true")
    parser.add_argument("--as-of", type=pd.Timestamp, default=None)
    args = parser.parse_args()
    engine = get_engine()
    initialise(engine)
    result = train_and_save(engine, args.as_of, not args.no_prophet, log=print)

    print(f"\nChampion: {result.champion}")
    if len(result.metrics):
        table = result.metrics.query("level == 'product' and window_days in [1, 30]")
        print(table.pivot_table(index="model_name", columns=["split", "window_days"],
                                values="wape").round(1).to_string())
        print("80 % interval coverage on the test period:",
              result.details["interval_coverage_test"])
    for warning in result.details["warnings"]:
        print("Warning:", warning)


if __name__ == "__main__":
    main()
