"""Read CSV and Excel files into a DataFrame of raw text.

Everything is read as text on purpose: the cleaning step decides how to convert
each value, so nothing is silently changed (for example "007" becoming 7).
"""
from __future__ import annotations

import io
from pathlib import Path

import pandas as pd


class FileLoadError(ValueError):
    """The file could not be read. The message is safe to show to the user."""


def read_file(source: str | Path | bytes, filename: str | None = None) -> pd.DataFrame:
    """Read a file from a path, or from uploaded bytes plus a file name."""
    name = (filename or str(source)).lower()
    data = source if isinstance(source, bytes) else Path(source).read_bytes()
    try:
        if name.endswith((".xlsx", ".xlsm")):
            df = pd.read_excel(io.BytesIO(data), dtype=str)
        elif name.endswith(".csv"):
            try:
                df = pd.read_csv(io.BytesIO(data), dtype=str, encoding="utf-8-sig")
            except UnicodeDecodeError:  # files saved by older versions of Excel
                df = pd.read_csv(io.BytesIO(data), dtype=str, encoding="cp1252")
        else:
            raise FileLoadError("Only .csv and .xlsx files are supported.")
    except FileLoadError:
        raise
    except Exception as exc:
        raise FileLoadError(f"The file could not be read: {exc}") from exc
    if df.empty:
        raise FileLoadError("The file has no data rows.")
    return df
