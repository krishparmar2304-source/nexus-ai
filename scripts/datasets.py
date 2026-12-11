"""Download, import and train the Kaggle datasets from the command line.

    python -m scripts.datasets status
    python -m scripts.datasets download retail
    python -m scripts.datasets import retail
    python -m scripts.datasets train retail [--prophet]
"""
from __future__ import annotations

import argparse
import sys

from config.sources import SOURCES, use
from database.connection import get_engine
from src.datasets.files import DatasetError, available, download, manual_steps
from src.datasets.service import PIPELINES, dataset_info, import_source, train_source


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=["status", "download", "import", "train"])
    parser.add_argument("dataset", nargs="?", choices=list(PIPELINES))
    parser.add_argument("--prophet", action="store_true", help="include Prophet (slower)")
    args = parser.parse_args()
    if args.action == "status":
        for key in PIPELINES:
            info = dataset_info(get_engine(key))
            print(f"{key:<8} files: {'yes' if available(key) else 'no':<4} imported: "
                  + (f"{info['first_date']} to {info['last_date']}" if info else "no"))
        return 0
    if not args.dataset:
        parser.error("name a dataset")
    key = args.dataset
    try:
        if args.action == "download":
            print("Saved", download(key).name)
        elif args.action == "import":
            info = import_source(key, log=print)
            print(f"Imported {info['first_date']} to {info['last_date']}:", info["details"])
        else:
            result = train_source(key, use_prophet=args.prophet, log=print)
            print("\nBest model:", result.champion)
            if len(result.metrics):
                with use(key):
                    table = result.metrics.query("level == 'product'")
                    print(table.pivot_table(index="model_name", columns=["split", "window_days"],
                                            values="wape").round(1).to_string())
                print("80 % interval coverage on the test period:",
                      result.details["interval_coverage_test"])
            for warning in result.details["warnings"]:
                print("Warning:", warning)
    except DatasetError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        if args.action != "train":
            print(manual_steps(SOURCES[key]), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
