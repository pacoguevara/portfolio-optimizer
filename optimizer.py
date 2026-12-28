"""Parse daily-returns CSV files for portfolio optimization."""

from __future__ import annotations

import io
from typing import Iterable, Optional

import numpy as np
import pandas as pd

DATE_COLUMN_NAMES = {"date", "fecha", "time", "timestamp", "datetime", "dates"}
MIN_OBSERVATIONS = 2


class OptimizationError(ValueError):
    """Raised when inputs or constraints cannot produce a valid portfolio."""


def load_returns_csv(content: bytes) -> pd.DataFrame:
    """Parse a returns CSV into a date-by-ticker DataFrame of daily returns."""
    if not content or not content.strip():
        raise OptimizationError("CSV file is empty")

    df = _read_csv(content)
    df = _normalize_orientation(df)
    df = _coerce_returns(df)

    if df.shape[1] < 2:
        raise OptimizationError("CSV must contain at least 2 numeric return series (tickers)")
    if df.shape[0] < MIN_OBSERVATIONS:
        raise OptimizationError(
            f"CSV must contain at least {MIN_OBSERVATIONS} overlapping daily return rows"
        )
    if df.columns.duplicated().any():
        dupes = sorted({str(c) for c in df.columns[df.columns.duplicated()]})
        raise OptimizationError(f"CSV contains duplicate tickers: {', '.join(dupes)}")

    return df


def _read_csv(content: bytes) -> pd.DataFrame:
    last_error: Optional[Exception] = None
    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            text = content.decode(encoding)
        except UnicodeDecodeError as exc:
            last_error = exc
            continue
        for sep in (",", ";", "\t"):
            try:
                df = pd.read_csv(io.StringIO(text), sep=sep)
            except Exception as exc:  # noqa: BLE001 - pandas raises many parser errors
                last_error = exc
                continue
            if df.shape[1] >= 2:
                return df
    detail = f": {last_error}" if last_error else ""
    raise OptimizationError(f"Invalid CSV file{detail}")


def _normalize_orientation(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]

    if _is_index_column(df.columns[0], df.iloc[:, 0]):
        first_name = df.columns[0]
        first_values = df.iloc[:, 0]
        rest_headers_are_dates = _looks_like_dates(df.columns[1:])
        first_values_are_dates = _looks_like_dates(first_values)

        # Wide format: optional date column, tickers as headers.
        if first_values_are_dates or first_name.lower() in DATE_COLUMN_NAMES:
            df = df.iloc[:, 1:]
        # Long/transposed format: tickers in the first column, dates as headers.
        elif rest_headers_are_dates and not pd.api.types.is_numeric_dtype(first_values):
            tickers = first_values.astype(str).str.strip()
            df = df.iloc[:, 1:]
            df.index = tickers
            df = df.T
        else:
            df = df.iloc[:, 1:]

    df.columns = [str(c).strip() for c in df.columns]
    df = df.loc[:, [c for c in df.columns if c and not c.lower().startswith("unnamed")]]
    return df


def _coerce_returns(df: pd.DataFrame) -> pd.DataFrame:
    numeric = df.apply(pd.to_numeric, errors="coerce")
    numeric = numeric.dropna(axis=1, how="all").dropna(axis=0, how="all")
    # Keep only dates where every remaining asset has a return.
    numeric = numeric.dropna(axis=0, how="any")
    numeric = numeric.replace([np.inf, -np.inf], np.nan).dropna(axis=0, how="any")
    if numeric.empty:
        raise OptimizationError("CSV does not contain usable numeric daily returns")
    return numeric


def _is_index_column(name: str, series: pd.Series) -> bool:
    lowered = name.lower()
    if lowered in DATE_COLUMN_NAMES or lowered in {"ticker", "tickers", "asset", "symbol"}:
        return True
    if lowered.startswith("unnamed") or name == "":
        return True
    if not pd.api.types.is_numeric_dtype(series):
        return True
    return False


def _looks_like_dates(values: Iterable) -> bool:
    parsed = pd.to_datetime(pd.Index(list(values)), errors="coerce", utc=False, format="mixed")
    if len(parsed) == 0:
        return False
    return float(parsed.notna().mean()) >= 0.8
